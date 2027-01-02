"""Single-source-of-truth manifest, atomically updated.

Phase-2 minimal subset:
- load / save (with .prev backup + fallback)
- partition CRUD: add_partition / has_partition / list_partitions
- counters: version, current_seq, active_wal_number
- file lists: stored as {partition: {"data_files": [], "delta_files": []}}
  but Phase 2 adds no files — only Phase 3 flush will populate them.

Disk layout:
    data_dir/
      ├── manifest.json          # current
      └── manifest.json.prev     # previous version (single-step backup)

Atomic update protocol (save):
    1. dump payload to manifest.json.tmp
    2. fsync the tmp file
    3. if manifest.json exists, copy it → manifest.json.prev (overwriting)
    4. os.replace(manifest.json.tmp, manifest.json)
    5. fsync the parent directory

Load fallback:
    1. try manifest.json
    2. on JSONDecodeError or missing keys → try manifest.json.prev (with warning)
    3. if both fail → ManifestCorruptedError
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from milvus_lite.constants import DEFAULT_PARTITION
from milvus_lite.exceptions import (
    DefaultPartitionError,
    ManifestCorruptedError,
    PartitionAlreadyExistsError,
    PartitionNotFoundError,
)
from milvus_lite.storage.durability import fsync_directory
from milvus_lite.storage.paths import normalize_rel_path

if TYPE_CHECKING:
    from milvus_lite.index.spec import IndexSpec

logger = logging.getLogger(__name__)


MANIFEST_FILENAME = "manifest.json"
MANIFEST_PREV_FILENAME = "manifest.json.prev"
MANIFEST_TMP_FILENAME = "manifest.json.tmp"

MANIFEST_FORMAT_VERSION = 2


class Manifest:
    """Single-source-of-truth state snapshot for a Collection.

    Phase-2 holds only minimal state. Phase 3 will add data/delta file
    tracking when flush lands.
    """

    def __init__(self, data_dir: str) -> None:
        self._data_dir = data_dir
        self.needs_recovery = False
        # Persistent state.
        self._version: int = 0
        self._current_seq: int = 0
        self._schema_version: int = 1
        self._active_wal_number: Optional[int] = None
        self._partitions: Dict[str, Dict[str, List[str]]] = {
            DEFAULT_PARTITION: {"data_files": [], "delta_files": []},
        }
        # Phase 9.3 / Phase 18: per-field IndexSpec dict.
        # Keys are field_name strings, values are IndexSpec instances.
        # Empty dict = no indexes created yet.
        self._index_specs: Dict[str, "IndexSpec"] = {}

    # ── persistence ─────────────────────────────────────────────

    def check_writable(self) -> None:
        if self.needs_recovery:
            raise RuntimeError("Manifest requires recovery; reopen the database")

    def commit_flush(
        self, data_files: List[tuple[str, str]], delta_files: List[tuple[str, str]],
        max_seq: int, new_wal_number: int,
    ) -> None:
        """Append a checkpoint under the collection's maintenance lock."""
        version, seq, wal = self.version, self.current_seq, self.active_wal_number
        # Only the lists for affected partitions can grow during a flush.
        touched = {p for p, _ in data_files} | {p for p, _ in delta_files}
        lengths = [
            (refs, len(refs))
            for p in touched
            for refs in self._partitions.get(p, {}).values()
        ]
        try:
            for partition, rel in data_files:
                self.add_data_file(partition, rel)
            for partition, rel in delta_files:
                self.add_delta_file(partition, rel)
            if max_seq >= 0:
                self.current_seq = max_seq
            self.active_wal_number = new_wal_number
            self.save()
        finally:
            if self.version == version:
                self._current_seq, self._active_wal_number = seq, wal
                for refs, length in lengths:
                    del refs[length:]

    def save(self) -> None:
        """Atomically write manifest.json. Bumps version by 1.

        Steps:
            1. write manifest.json.tmp + fsync
            2. cp manifest.json → manifest.json.prev (if it exists)
            3. replace manifest.json.tmp → manifest.json  ← commit point
            4. bump in-memory version (only after replace succeeds)
            5. fsync parent dir so the replacement is durable

        Crash safety:
            - If any step before replace fails, .tmp is cleaned up and
              in-memory version is unchanged.
            - The .prev copy failing is non-fatal: we still proceed with
              the replace because the .tmp is already durable. Losing the
              backup is better than failing the entire save.
        """
        self.check_writable()
        os.makedirs(self._data_dir, exist_ok=True)

        new_version = self._version + 1
        # Build payload with new_version without mutating self._version yet.
        payload = self._to_payload()
        payload["version"] = new_version

        target_path = os.path.join(self._data_dir, MANIFEST_FILENAME)
        prev_path = os.path.join(self._data_dir, MANIFEST_PREV_FILENAME)
        tmp_path = os.path.join(self._data_dir, MANIFEST_TMP_FILENAME)

        replacing = False
        try:
            # 1. dump tmp + fsync
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())

            # 2. copy current → prev (best-effort; failure here is non-fatal
            #    because the .tmp is already durable and the replace can proceed)
            if os.path.exists(target_path):
                try:
                    shutil.copy2(target_path, prev_path)
                except OSError as e:
                    logger.warning("manifest: failed to create .prev backup: %s", e)

            # 3-4. Keep replacement and version publication in the same guard.
            replacing = True
            os.replace(tmp_path, target_path)
            self._version = new_version
        except BaseException:
            # If the temp file still exists, replacement did not happen.
            try:
                os.remove(tmp_path)
            except OSError:
                if replacing and self._version != new_version:
                    self._resolve_replace(target_path, payload)
            raise

        # 5. Do not allow callers to delete recovery files after an I/O
        # failure, even though the rename has already become visible.
        fsync_directory(self._data_dir)

    def _resolve_replace(self, path: str, payload: dict) -> None:
        """An interrupted rename may have committed. Never fall back to .prev."""
        self.needs_recovery = True
        try:
            with open(path, encoding="utf-8") as f:
                if json.load(f) == payload:
                    self._version = payload["version"]
                    self.needs_recovery = False
        except (OSError, ValueError):
            pass  # Keep writes disabled and propagate the original exception.

    @classmethod
    def load(cls, data_dir: str) -> "Manifest":
        """Load manifest from data_dir. If no manifest exists, return a fresh one.

        Fallback chain:
            1. manifest.json
            2. manifest.json.prev (with warning)
            3. raise ManifestCorruptedError
        """
        target_path = os.path.join(data_dir, MANIFEST_FILENAME)
        prev_path = os.path.join(data_dir, MANIFEST_PREV_FILENAME)

        if not os.path.exists(target_path) and not os.path.exists(prev_path):
            return cls(data_dir)

        # Try current.
        if os.path.exists(target_path):
            try:
                return cls._load_path(data_dir, target_path)
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                logger.warning(
                    "manifest.json failed to load (%s), falling back to manifest.json.prev",
                    e,
                )

        # Fallback to prev.
        if os.path.exists(prev_path):
            try:
                m = cls._load_path(data_dir, prev_path)
                logger.warning(
                    "loaded manifest from manifest.json.prev — last save likely corrupted"
                )
                return m
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                raise ManifestCorruptedError(
                    f"both manifest.json and manifest.json.prev failed to load in {data_dir!r}: {e}"
                ) from e

        raise ManifestCorruptedError(
            f"manifest.json failed to load and no manifest.json.prev exists in {data_dir!r}"
        )

    @classmethod
    def _load_path(cls, data_dir: str, path: str) -> "Manifest":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"manifest at {path!r} is not an object")

        m = cls(data_dir)
        m._version = int(payload.get("version", 0))
        m._current_seq = int(payload.get("current_seq", 0))
        m._schema_version = int(payload.get("schema_version", 1))
        wal_num = payload.get("active_wal_number")
        m._active_wal_number = int(wal_num) if wal_num is not None else None

        partitions = payload.get("partitions", {})
        if not isinstance(partitions, dict):
            raise ValueError(f"manifest at {path!r} has non-dict 'partitions'")
        m._partitions = {}
        for name, contents in partitions.items():
            if not isinstance(contents, dict):
                raise ValueError(
                    f"manifest at {path!r} partition {name!r} contents not a dict"
                )
            m._partitions[name] = {
                "data_files": [
                    normalize_rel_path(path)
                    for path in contents.get("data_files", [])
                ],
                "delta_files": [
                    normalize_rel_path(path)
                    for path in contents.get("delta_files", [])
                ],
            }
        if DEFAULT_PARTITION not in m._partitions:
            m._partitions[DEFAULT_PARTITION] = {"data_files": [], "delta_files": []}

        from milvus_lite.index.spec import IndexSpec
        specs_dict = payload.get("index_specs")
        if specs_dict and isinstance(specs_dict, dict):
            m._index_specs = {
                k: IndexSpec.from_dict(v) for k, v in specs_dict.items()
            }
        else:
            m._index_specs = {}

        return m

    def _to_payload(self) -> Dict[str, Any]:
        import copy
        return {
            "manifest_format_version": MANIFEST_FORMAT_VERSION,
            "version": self._version,
            "current_seq": self._current_seq,
            "schema_version": self._schema_version,
            "active_wal_number": self._active_wal_number,
            "partitions": copy.deepcopy(self._partitions),
            "index_specs": {
                k: v.to_dict() for k, v in self._index_specs.items()
            },
        }

    # ── partition CRUD ──────────────────────────────────────────

    def add_partition(self, name: str) -> None:
        if name in self._partitions:
            raise PartitionAlreadyExistsError(name)
        self._partitions[name] = {"data_files": [], "delta_files": []}

    def remove_partition(self, name: str) -> None:
        if name == DEFAULT_PARTITION:
            raise DefaultPartitionError(
                f"cannot remove default partition {DEFAULT_PARTITION!r}"
            )
        if name not in self._partitions:
            raise PartitionNotFoundError(name)
        del self._partitions[name]

    def commit_partition_drop(
        self, name: str, delta_file: Optional[str], seq: int,
    ) -> None:
        """Publish the drop and any replacement tombstones in one checkpoint."""
        version = self.version
        previous = self._partitions.get(name)
        self.remove_partition(name)
        try:
            deltas = [(DEFAULT_PARTITION, delta_file)] if delta_file else []
            self.commit_flush([], deltas, seq, self.active_wal_number)
        finally:
            # commit_flush rolls back the delta list and sequence on failure.
            if self.version == version and previous is not None:
                self._partitions[name] = previous

    def has_partition(self, name: str) -> bool:
        return name in self._partitions

    def list_partitions(self) -> List[str]:
        return sorted(self._partitions.keys())

    # ── data file CRUD ──────────────────────────────────────────

    def add_data_file(self, partition: str, filename: str) -> None:
        """Register a new data Parquet file for *partition*."""
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        self._partitions[partition]["data_files"].append(
            normalize_rel_path(filename)
        )

    def remove_data_files(self, partition: str, filenames: List[str]) -> None:
        """Unregister data files (used by compaction in Phase 6)."""
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        bucket = self._partitions[partition]["data_files"]
        for fn in filenames:
            try:
                bucket.remove(normalize_rel_path(fn))
            except ValueError:
                pass  # already absent — idempotent

    def get_data_files(self, partition: str) -> List[str]:
        """Relative paths of data files in *partition*."""
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        return list(self._partitions[partition]["data_files"])

    def get_all_data_files(self) -> Dict[str, List[str]]:
        """{partition: [data files]} for all partitions."""
        return {p: list(c["data_files"]) for p, c in self._partitions.items()}

    # ── delta file CRUD ─────────────────────────────────────────

    def add_delta_file(self, partition: str, filename: str) -> None:
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        self._partitions[partition]["delta_files"].append(
            normalize_rel_path(filename)
        )

    def remove_delta_files(self, partition: str, filenames: List[str]) -> None:
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        bucket = self._partitions[partition]["delta_files"]
        for fn in filenames:
            try:
                bucket.remove(normalize_rel_path(fn))
            except ValueError:
                pass

    def get_delta_files(self, partition: str) -> List[str]:
        if partition not in self._partitions:
            raise PartitionNotFoundError(partition)
        return list(self._partitions[partition]["delta_files"])

    def get_all_delta_files(self) -> Dict[str, List[str]]:
        return {p: list(c["delta_files"]) for p, c in self._partitions.items()}

    # ── counters / properties ───────────────────────────────────

    @property
    def version(self) -> int:
        return self._version

    @property
    def current_seq(self) -> int:
        return self._current_seq

    @current_seq.setter
    def current_seq(self, value: int) -> None:
        if value < self._current_seq:
            raise ValueError(
                f"current_seq is monotonic; tried to set {value} < {self._current_seq}"
            )
        self._current_seq = value

    @property
    def schema_version(self) -> int:
        return self._schema_version

    @schema_version.setter
    def schema_version(self, value: int) -> None:
        self._schema_version = value

    @property
    def active_wal_number(self) -> Optional[int]:
        return self._active_wal_number

    @active_wal_number.setter
    def active_wal_number(self, value: Optional[int]) -> None:
        self._active_wal_number = value

    @property
    def data_dir(self) -> str:
        return self._data_dir

    # ── index specs ─────────────────────────────────────────────

    @property
    def index_specs(self) -> Dict[str, "IndexSpec"]:
        """All persisted IndexSpecs, keyed by field_name (defensive copy)."""
        return dict(self._index_specs)

    def set_index_spec(self, spec: Optional["IndexSpec"]) -> None:
        """Set or clear an IndexSpec by field_name.
        Pass None to clear ALL specs. Caller must call save()."""
        if spec is None:
            self._index_specs = {}
        else:
            self._index_specs[spec.field_name] = spec

    def remove_index_spec(self, field_name: str) -> None:
        """Remove a single IndexSpec by field_name."""
        self._index_specs.pop(field_name, None)

    @property
    def format_version(self) -> int:
        """The on-disk manifest format version."""
        return MANIFEST_FORMAT_VERSION
