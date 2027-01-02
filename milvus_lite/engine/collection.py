"""Collection — engine entry point.

Phase 4 scope:
    - insert(records, partition_name="_default")
    - get(pks, partition_names=None) — reads MemTable + Segments
    - search(query_vectors, top_k, metric_type, partition_names=None)
    - Synchronous flush triggered by MemTable memory or uncheckpointed WAL bytes
    - Crash recovery on construction (replays WAL, rebuilds delta_index,
      loads all manifest segments)
    - WAL + MemTable + Manifest + DeltaIndex + Segment cache

NOT yet:
    - delete (Phase 5) — Collection.delete is not exposed, but the
      plumbing (DeleteOp dispatch in _apply, MemTable.apply_delete,
      delta_index, bitmap pipeline) is all in place. Phase 5 just adds
      the public method.
    - compaction (Phase 6)
    - partition CRUD (Phase 7)

Layering: Collection sits at the top of the engine layer. It is the
only place that knows about Operation dispatch — storage/wal.py and
storage/memtable.py both still take raw RecordBatches. This keeps the
storage layer free of engine-layer types.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)

from milvus_lite.constants import (
    ALL_PARTITIONS,
    DEFAULT_NUM_PARTITIONS,
    DEFAULT_PARTITION,
    FILTER_CACHE_SIZE,
    MEMTABLE_MEMORY_LIMIT,
    PARTITION_KEY_BUCKET_PREFIX,
    WAL_SIZE_LIMIT,
)
from milvus_lite.engine.compaction import CompactionManager
from milvus_lite.engine.flush import execute_flush
from milvus_lite.engine.operation import DeleteOp, InsertOp, Operation
from milvus_lite.engine.projection import build_projection_plan, project_record
from milvus_lite.engine.recovery import execute_recovery
from milvus_lite.exceptions import (
    CollectionNotLoadedError,
    IndexAlreadyExistsError,
    IndexNotFoundError,
    PartitionNotFoundError,
    SchemaValidationError,
)
from milvus_lite.index.brute_force import BruteForceIndex
from milvus_lite.index.factory import IMPLEMENTED_DENSE_INDEX_TYPES, KNOWN_VECTOR_INDEX_TYPES
from milvus_lite.index.files import index_sidecar_suffix, parse_index_sidecar_name
from milvus_lite.index.scalar import (
    IMPLEMENTED_SCALAR_INDEX_TYPES,
    KNOWN_SCALAR_INDEX_TYPES,
    SUPPORTED_DTYPES_BY_SCALAR_INDEX_TYPE,
    plan_indexed_filter,
)
from milvus_lite.index.spec import IndexSpec
from milvus_lite.schema.types import DataType, FunctionType
from milvus_lite.schema.arrow_builder import (
    build_delta_schema,
    build_wal_data_schema,
    build_wal_delta_schema,
    get_primary_field,
    get_vector_field,
)
from milvus_lite.schema.types import CollectionSchema
from milvus_lite.schema.validation import (
    separate_dynamic_fields,
    validate_record,
    validate_schema,
)
from milvus_lite.storage.paths import normalize_rel_path, persisted_rel_path
from milvus_lite.schema.timestamptz import validate_timezone_name
from milvus_lite.search.assembler import assemble_candidates, segment_pk_page
from milvus_lite.search.distance import SUPPORTED_METRICS
from milvus_lite.search.executor import execute_search
from milvus_lite.search.executor_indexed import execute_search_with_index
from milvus_lite.storage.delta_file import write_delta_file
from milvus_lite.storage.delta_index import DeltaIndex
from milvus_lite.storage.manifest import Manifest
from milvus_lite.storage.memtable import MemTable
from milvus_lite.storage.segment import Segment
from milvus_lite.storage.snapshots import snapshot_references
from milvus_lite.storage.wal import WAL

if False:  # TYPE_CHECKING
    from milvus_lite.search.filter.semantic import CompiledExpr  # noqa: F401


# Segment cache key: (partition, relative_path) — relative_path is what
# the manifest stores so two segments cannot collide on the same name.
_SegmentKey = Tuple[str, str]


def _validate_scalar_index_request(dtype: DataType, index_type: str, metric_type: str) -> None:
    if index_type not in KNOWN_SCALAR_INDEX_TYPES:
        raise SchemaValidationError(
            f"unknown scalar index_type {index_type!r}; supported scalar index_type: INVERTED"
        )
    if index_type not in IMPLEMENTED_SCALAR_INDEX_TYPES:
        raise SchemaValidationError(
            f"scalar index_type {index_type!r} is not implemented; supported: INVERTED"
        )
    if dtype not in SUPPORTED_DTYPES_BY_SCALAR_INDEX_TYPE[index_type]:
        raise SchemaValidationError(
            f"field type {dtype.name} does not support scalar index"
        )
    if metric_type != "NONE":
        raise SchemaValidationError(
            f"scalar index_type {index_type!r} requires metric_type 'NONE', got {metric_type!r}"
        )


def _is_scalar_index_spec(spec: Optional[IndexSpec]) -> bool:
    return spec is not None and spec.index_type in IMPLEMENTED_SCALAR_INDEX_TYPES


def _index_file_suffix(spec: IndexSpec) -> str:
    return index_sidecar_suffix(
        spec.field_name, spec.index_type, scalar=_is_scalar_index_spec(spec),
    )


def _schema_field(
    schema: CollectionSchema,
    field_name: str,
    *,
    error_message: Optional[str] = None,
):
    field = next((f for f in schema.fields if f.name == field_name), None)
    if field is None:
        raise SchemaValidationError(error_message or f"unknown field {field_name!r}")
    return field


def _field_dtype(schema: CollectionSchema, field_name: str) -> DataType:
    return _schema_field(schema, field_name).dtype


def _row_matches_filter(record: dict, compiled_filter) -> bool:
    """Evaluate a CompiledExpr against a single dict row.

    Used by Collection.get() after a successful pk lookup, when we need
    to filter the single hit row by the user's expression. Builds a
    1-row pa.Table on the fly so we can reuse the existing evaluator.
    For Phase F1 we always go through the python_backend (cheaper than
    constructing an Arrow table for one row).
    """
    from milvus_lite.search.filter.eval.python_backend import _eval_row
    result = _eval_row(compiled_filter.ast, record)
    return bool(result) if result is not None else False


def _strip_injected_output_fields(
    results: List[List[dict]],
    schema: CollectionSchema,
    output_fields: Optional[List[str]],
) -> List[List[dict]]:
    """Restore the user's projection after internal field injection."""
    if output_fields is None:
        return results

    projection_plan = build_projection_plan(
        output_fields, schema, api_kind="search"
    )
    stripped: List[List[dict]] = []
    for hits in results:
        out_hits = []
        for hit in hits:
            new_hit = dict(hit)
            entity = hit.get("entity") or {}
            new_hit["entity"] = project_record(
                entity, schema, projection_plan
            )
            out_hits.append(new_hit)
        stripped.append(out_hits)
    return stripped


def _serialized_write(method):
    """Keep a single writer from sequence allocation through any flush."""
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._write_lock:
            self._check_open()
            return method(self, *args, **kwargs)

    return locked


class Collection:
    """A single Collection — schema + WAL + MemTable + Manifest + DeltaIndex.

    Construction is non-destructive and crash-tolerant:
        1. Load Manifest (with .prev fallback if current is corrupted).
        2. Run recovery — replay any WAL files, rebuild DeltaIndex,
           clean orphan Parquet files.
        3. Allocate a fresh WAL number = max(found WALs + 1, manifest's
           active_wal_number).

    insert() validates fail-fast (no partial state on failure), allocates
    one _seq per row, writes to WAL then MemTable, and triggers a
    synchronous flush if the MemTable or WAL reaches its byte budget.
    """

    def __init__(
        self,
        name: str,
        data_dir: str,
        schema: CollectionSchema,
        database_properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._database_properties = (
            database_properties if database_properties is not None else {}
        )
        validate_schema(schema, default_properties=self._database_properties)

        self._name = name
        self._data_dir = data_dir
        self._schema = schema
        self._pk_name = get_primary_field(schema).name
        _vf = get_vector_field(schema)
        self._vector_name: Optional[str] = _vf.name if _vf is not None else None

        self._wal_data_schema = build_wal_data_schema(schema)
        self._wal_delta_schema = build_wal_delta_schema(schema)

        os.makedirs(data_dir, exist_ok=True)

        # ── 1. load manifest ────────────────────────────────────
        self._manifest = Manifest.load(data_dir)

        # ── 2. recovery ─────────────────────────────────────────
        self._memtable, self._delta_index, next_wal_number = execute_recovery(
            data_dir=data_dir,
            schema=schema,
            manifest=self._manifest,
        )

        # ── 3. fresh WAL ────────────────────────────────────────
        # next_seq must clear both manifest's recorded seq AND any seq
        # we just learned from WAL replay.
        self._next_seq = max(
            self._manifest.current_seq, self._memtable.max_seq
        ) + 1

        wal_dir = os.path.join(data_dir, "wal")
        # Count only WALs eligible for replay, even if checkpoint cleanup failed.
        self._recovered_wal_bytes = WAL.existing_size_bytes(
            wal_dir, min_number=self._manifest.active_wal_number,
        )
        self._wal = WAL(
            wal_dir=wal_dir,
            wal_data_schema=self._wal_data_schema,
            wal_delta_schema=self._wal_delta_schema,
            wal_number=next_wal_number,
        )

        # ── 4. segment cache ────────────────────────────────────
        # Loaded from every data file referenced by the manifest. The
        # cache is keyed by (partition, relative_path) and is refreshed
        # after each flush so the search path always sees the latest
        # set of immutable segments.
        self._segment_cache: Dict[_SegmentKey, Segment] = {}
        self._refresh_segment_cache()

        # ── 5. compaction manager ───────────────────────────────
        self._compaction_mgr = CompactionManager(data_dir, schema)

        # upsert calls insert, and close calls flush. Take this lock before
        # _maintenance_lock. Readers and background workers never acquire it.
        self._write_lock = threading.RLock()

        # Maintenance lock serializes mutations to manifest, segment
        # cache, and delta_index between the user thread (flush) and
        # the background worker (compaction + index build).
        self._maintenance_lock: threading.RLock = threading.RLock()
        # Serialize release with individual background index builds without
        # holding the maintenance lock during a slow build or waiting for one.
        self._bg_index_lock = threading.Lock()
        # Single-threaded executor for background compaction + index
        # build. Insert returns as soon as data is persisted; heavy
        # work happens off the user thread.
        self._bg_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"milvus_lite-{name}",
        )
        self._bg_closed: bool = False

        # ── 6. filter expression cache (Phase F2c) ──────────────
        # LRU on (expr_string → CompiledExpr) — schema is implicit since
        # the cache is per-Collection. Bounded by FILTER_CACHE_SIZE so
        # adversarial / heavy expression diversity can't OOM.
        from milvus_lite.search.filter.cache import LRUCache
        self._filter_cache: LRUCache = LRUCache(maxsize=FILTER_CACHE_SIZE)

        # ── 7. index state machine (Phase 9.3) ──────────────────
        # _index_specs mirrors manifest's per-field IndexSpec dict.
        # _load_state mirrors Milvus's loaded/released semantics:
        #   - Collections WITHOUT any IndexSpec auto-load on construction
        #   - Collections WITH IndexSpecs start as released; user must load()
        self._index_specs: Dict[str, IndexSpec] = dict(self._manifest.index_specs)
        self._load_state: str = "loaded" if not self._index_specs else "released"

        # ── 8. auto_id support (Phase 15) ──────────────────────────
        pk_field = get_primary_field(schema)
        self._auto_id: bool = pk_field.auto_id
        # _next_auto_id tracks the next ID to assign. We initialize it
        # from the manifest's current_seq to ensure monotonic growth
        # across restarts. This is safe because _seq is always >= any
        # previously assigned auto_id.
        self._next_auto_id: int = self._next_seq

        # ── 9. Function chain + search-time helpers ─────────────────
        from milvus_lite.function.builder import build_ingestion_chain

        field_by_name = {f.name: f for f in schema.fields}
        self._ingestion_chain = build_ingestion_chain(schema, field_by_name)

        # Search-time query helpers (not part of the chain — they transform
        # *queries* before vector search, not records or results).
        self._bm25_analyzers: Dict[str, Any] = {}
        self._embedding_providers: List[Tuple[str, str, Any]] = []
        if schema.functions:
            from milvus_lite.analyzer.factory import create_analyzer
            for func in schema.functions:
                if func.function_type == FunctionType.BM25:
                    in_name = func.input_field_names[0]
                    out_name = func.output_field_names[0]
                    in_field = field_by_name[in_name]
                    analyzer = create_analyzer(in_field.analyzer_params)
                    self._bm25_analyzers[out_name] = analyzer
                elif func.function_type == FunctionType.TEXT_EMBEDDING:
                    from milvus_lite.embedding.factory import create_embedding_provider
                    in_name = func.input_field_names[0]
                    out_name = func.output_field_names[0]
                    provider = create_embedding_provider(func.params)
                    self._embedding_providers.append((in_name, out_name, provider))

        # ── 10. partition key (auto-bucket partitions) ──────────────
        pk_key_field = next(
            (f for f in schema.fields if f.is_partition_key), None
        )
        self._partition_key_field: Optional[str] = (
            pk_key_field.name if pk_key_field else None
        )
        self._num_partition_buckets: int = DEFAULT_NUM_PARTITIONS
        if self._partition_key_field is not None:
            for i in range(self._num_partition_buckets):
                bucket = f"{PARTITION_KEY_BUCKET_PREFIX}{i}"
                if not self._manifest.has_partition(bucket):
                    self._manifest.add_partition(bucket)

        # Repair over-budget state recovered from older versions even if the
        # application only reads after reopening. All flush dependencies and
        # sequence allocators must be initialized before this check.
        if self._should_flush():
            self._trigger_flush()
        else:
            self._schedule_bg_maintenance()

    # ── public API ──────────────────────────────────────────────

    @_serialized_write
    def insert(
        self,
        records: List[dict],
        partition_name: str = DEFAULT_PARTITION,
    ) -> List[Any]:
        """Insert records into the collection. Returns the list of pks.

        Each record is validated up-front (fail fast — no partial state
        on validation error). After WAL+MemTable apply, if the MemTable
        or WAL has hit its byte budget, a synchronous flush runs before
        returning.

        When ``is_partition_key`` is set on a schema field, records are
        automatically routed to bucket partitions based on the hash of
        that field's value. The caller's ``partition_name`` is ignored.
        """
        if not isinstance(records, list):
            raise TypeError(f"records must be a list, got {type(records).__name__}")
        if not records:
            return []

        self._validate_bm25_input_ownership(records)
        # Ingestion and validation replace top-level fields. Copy each record
        # to isolate those writes while reusing read-only vectors/JSON/arrays.
        # Mutable schema defaults are still copied by validate_record().
        if self._bm25_analyzers:
            records = [dict(record) for record in records]

        # 1. auto-generate primary key IDs if auto_id is enabled
        if self._auto_id:
            id_start = self._next_auto_id
            self._next_auto_id += len(records)
            for i, r in enumerate(records):
                if self._pk_name not in r or r[self._pk_name] is None:
                    r[self._pk_name] = id_start + i

        # 2. auto-generate function output fields via ingestion chain
        if self._ingestion_chain:
            from milvus_lite.function.dataframe import DataFrame
            self._ingestion_chain.execute(DataFrame.from_records(records))

        # 3. validate every record up-front
        for r in records:
            validate_record(
                r,
                self._schema,
                default_properties=self._database_properties,
            )

        # 4. partition key routing
        if self._partition_key_field is not None:
            return self._insert_with_partition_key(records)

        if not self._manifest.has_partition(partition_name):
            raise PartitionNotFoundError(partition_name)

        # 5. allocate seqs
        seq_start = self._next_seq
        self._next_seq += len(records)
        seqs = list(range(seq_start, seq_start + len(records)))

        # 6. build wal_data RecordBatch
        batch = self._build_wal_data_batch(records, partition_name, seqs)

        # 7. construct Operation and dispatch
        op = InsertOp(partition=partition_name, batch=batch)
        self._apply(op)

        # 8. trigger flush if either byte budget is exhausted
        if self._should_flush():
            self._trigger_flush()

        return [r[self._pk_name] for r in records]

    def _insert_with_partition_key(self, records: List[dict]) -> List[Any]:
        """Route records to bucket partitions by hashing the partition key."""
        import hashlib
        field = self._partition_key_field
        n = self._num_partition_buckets

        # Group records by bucket, tracking original indices for ordered PK return
        buckets: Dict[str, List[tuple]] = {}  # bucket → [(orig_idx, record)]
        for orig_idx, r in enumerate(records):
            val = r.get(field)
            # Hash: consistent bucket assignment
            h = int(hashlib.md5(str(val).encode()).hexdigest(), 16) % n
            bucket_name = f"{PARTITION_KEY_BUCKET_PREFIX}{h}"
            buckets.setdefault(bucket_name, []).append((orig_idx, r))

        # Insert each bucket's records
        ordered_pks: List[tuple] = []  # [(orig_idx, pk)]
        for bucket_name, bucket_entries in buckets.items():
            bucket_records = [r for _, r in bucket_entries]
            seq_start = self._next_seq
            self._next_seq += len(bucket_records)
            seqs = list(range(seq_start, seq_start + len(bucket_records)))
            batch = self._build_wal_data_batch(bucket_records, bucket_name, seqs)
            op = InsertOp(partition=bucket_name, batch=batch)
            self._apply(op)
            for (orig_idx, r) in bucket_entries:
                ordered_pks.append((orig_idx, r[self._pk_name]))

        if self._should_flush():
            self._trigger_flush()

        # Return PKs in original input order
        ordered_pks.sort(key=lambda x: x[0])
        return [pk for _, pk in ordered_pks]

    @_serialized_write
    def upsert(
        self,
        records: List[dict],
        partition_name: str = DEFAULT_PARTITION,
    ) -> List[Any]:
        """Upsert with partial update support.

        For each record whose pk already exists, reads the old record
        and merges new fields onto it so callers don't need to provide
        every field.  Records with new pks are inserted as-is (all
        required fields must be present).

        Returns the list of pks, same as insert().
        """
        if not isinstance(records, list):
            raise TypeError(f"records must be a list, got {type(records).__name__}")
        if not records:
            return []

        self._validate_bm25_input_ownership(records)

        # Build merged records: for existing pks, fill missing fields
        # from the old record.
        merged: List[dict] = []
        for rec in records:
            pk = rec.get(self._pk_name)
            if pk is None:
                # No pk or auto_id — treat as a fresh insert
                merged.append(rec)
                continue

            old = self._get_raw(pk)
            if old is None:
                merged.append(rec)
                continue

            # Merge: old record is the base, new record overrides
            combined = dict(old)
            combined.update(rec)
            # Inherited generated values are internal, not caller input.
            for output_name in self._bm25_analyzers:
                combined.pop(output_name, None)
            from milvus_lite.analyzer.sparse import bytes_to_sparse
            for field in self._schema.fields:
                if (field.dtype == DataType.SPARSE_FLOAT_VECTOR
                        and field.name not in rec
                        and isinstance(combined.get(field.name), bytes)):
                    combined[field.name] = bytes_to_sparse(combined[field.name])
            merged.append(combined)

        return self.insert(merged, partition_name=partition_name)

    def _validate_bm25_input_ownership(self, records: List[dict]) -> None:
        for record in records:
            if not isinstance(record, dict):
                raise SchemaValidationError("each record must be a dict")
            for output_name in self._bm25_analyzers:
                if output_name in record:
                    raise SchemaValidationError(
                        f"BM25 output field {output_name!r} is generated; provide its source text instead"
                    )

    def _get_raw(self, pk: Any) -> Optional[dict]:
        """Internal point read for a single pk, bypassing load-state check.

        Returns the record dict with dynamic fields unpacked and
        internal columns (_seq, _partition, $meta) stripped, or None.
        Used by upsert() to read old records for merging.
        """
        # 1. MemTable
        rec = self._memtable.get(pk)
        if rec is not None:
            rec.pop("$meta", None)
            return rec
        if self._memtable.is_locally_deleted(pk):
            return None

        # 2. Segments
        seg_snap, delta_snap, _ = self._read_snapshot()
        best_seq = -1
        best_segment = None
        best_row_idx = -1
        for seg in seg_snap:
            row_idx = seg.find_row(pk)
            if row_idx is None:
                continue
            seq = int(seg.seqs[row_idx])
            if seq > best_seq:
                best_seq = seq
                best_segment = seg
                best_row_idx = row_idx

        if best_segment is not None:
            if not delta_snap.is_deleted(pk, best_seq):
                rec = best_segment.row_to_dict(best_row_idx)
                rec.pop("$meta", None)
                return rec

        return None

    @_serialized_write
    def delete(
        self,
        pks: List[Any],
        partition_name: Optional[str] = None,
    ) -> int:
        """Delete a batch of pks. Returns the number of pks scheduled.

        ``partition_name=None`` is a cross-partition delete: the
        tombstone applies to whichever partition the pk currently lives
        in, and at flush time it is replicated into the delta files of
        every existing partition.

        Phase-5 semantics:
            - The whole batch shares ONE _seq (architectural invariant:
              batch delete is one logical event).
            - Deleting a non-existent pk is NOT an error — it just
              writes a tombstone that will never match anything.
            - This method does not return whether each pk actually
              existed; it returns ``len(pks)`` so the caller can
              distinguish "called with N" from "called with 0".
        """
        if not isinstance(pks, list):
            raise TypeError(f"pks must be a list, got {type(pks).__name__}")
        if partition_name is not None and not self._manifest.has_partition(partition_name):
            raise PartitionNotFoundError(partition_name)
        if not pks:
            return 0

        target_partition = partition_name if partition_name is not None else ALL_PARTITIONS

        # Allocate ONE seq for the whole batch.
        seq = self._next_seq
        self._next_seq += 1

        batch = self._build_wal_delta_batch(pks, target_partition, seq)
        op = DeleteOp(partition=target_partition, batch=batch)
        self._apply(op)

        if self._should_flush():
            self._trigger_flush()

        return len(pks)

    @_serialized_write
    def delete_by_expr(
        self, expr: str, partition_name: Optional[str] = None,
    ) -> List[Any]:
        """Match and delete keys as one write, without changing load state.

        Keep the writer lock through delete() so an upsert cannot replace a
        matching row between the scan and the tombstone.
        """
        from milvus_lite.search.bitmap import build_valid_mask

        if not isinstance(expr, str) or not expr.strip():
            raise SchemaValidationError("delete requires a non-empty filter")
        if partition_name is not None and not self._manifest.has_partition(partition_name):
            raise PartitionNotFoundError(partition_name)
        compiled = self._compile_filter(expr)
        segments, delta, mt = self._read_snapshot()
        pks, seqs, _, sources, matches = assemble_candidates(
            segments=segments,
            memtable=mt,
            vector_field=None,
            filter_compiled=compiled,
            indexed_filter_plan=self._indexed_filter_plan(compiled),
            include_sources=partition_name is not None,
        )
        if not matches.any():
            return []
        mask = build_valid_mask(pks, seqs, delta, filter_mask=matches, memtable=mt)
        if partition_name is not None:
            # Resolve the latest version before restricting the write to a
            # partition. A stale match must not delete a newer upsert.
            mt_keys = set(mt.to_search_arrays(None, [partition_name])[0])
            for i in np.flatnonzero(mask):
                source, _ = sources[i]
                mask[i] = pks[i] in mt_keys if source is mt else source.partition == partition_name
        keys = [pks[i] for i in np.flatnonzero(mask)]
        self.delete(keys, partition_name=partition_name)
        return keys

    def get(
        self,
        pks: List[Any],
        partition_names: Optional[List[str]] = None,
        expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
        timezone: Optional[str] = None,
    ) -> List[dict]:
        """Point read across MemTable + segments.

        Lookup order per pk:
            1. MemTable._pk_index → live insert (newest possible state)
            2. A pending delete or a live row in another partition hides older rows.
            3. Resolve the largest seq across all segments before checking
               the requested partitions and on-disk tombstones.

        If ``expr`` is provided, hit records are additionally filtered
        by the compiled scalar expression.

        Returns records in input pk order; missing pks are skipped
        (NOT padded with None).
        """
        if not isinstance(pks, list):
            raise TypeError(f"pks must be a list, got {type(pks).__name__}")

        self._require_loaded()

        partition_filter = set(partition_names) if partition_names else None
        projection_plan = build_projection_plan(
            output_fields, self._schema, api_kind="get"
        )
        compiled_filter = self._compile_filter(expr, timezone=timezone) if expr else None
        # Snapshot tombstones so the bg worker's gc_below doesn't
        # invalidate entries we rely on during this read.
        seg_snap, delta_snap, mt = self._read_snapshot()

        out: List[dict] = []

        for pk in pks:
            rec: Optional[dict] = None

            # Step 1: live insert in MemTable.
            mt_rec = mt.get(pk, partition_filter=partition_filter)
            if mt_rec is not None:
                rec = mt_rec
            elif mt.shadows_segment(pk):
                # Step 2: no segment version can be visible.
                continue
            else:
                # Step 3: scan segments for the latest version of pk.
                best_seq = -1
                best_segment: Optional[Segment] = None
                best_row_idx: int = -1
                for segment in seg_snap:
                    row_idx = segment.find_row(pk)
                    if row_idx is None:
                        continue
                    seq = int(segment.seqs[row_idx])
                    if seq > best_seq:
                        best_seq = seq
                        best_segment = segment
                        best_row_idx = row_idx

                if best_segment is not None:
                    if partition_filter is not None and best_segment.partition not in partition_filter:
                        continue
                    if not delta_snap.is_deleted(pk, best_seq):
                        rec = best_segment.row_to_dict(best_row_idx)

            if rec is None:
                continue

            # Apply optional scalar filter to the single hit row.
            if compiled_filter is not None and not _row_matches_filter(rec, compiled_filter):
                continue

            out.append(project_record(rec, self._schema, projection_plan))

        return out

    def search(
        self,
        query_vectors: List[list],
        top_k: int = 10,
        metric_type: Optional[str] = None,
        partition_names: Optional[List[str]] = None,
        expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        group_by_field: Optional[str] = None,
        group_size: int = 1,
        strict_group_size: bool = False,
        radius: Optional[float] = None,
        range_filter: Optional[float] = None,
        offset: int = 0,
        ranker: Optional[dict] = None,
        timezone: Optional[str] = None,
        search_params: Optional[dict] = None,
    ) -> List[List[dict]]:
        """Vector top-k search.

        Args:
            query_vectors: list of dense vectors, ordinary sparse dictionaries,
                or raw text queries for a BM25 Function output field.
            top_k: requested k (number of groups when group_by_field is set).
            metric_type: "COSINE" / "L2" / "IP" / "BM25". None resolves the
                target field's index or its dense/sparse/Function default.
            partition_names: optional partition filter.
            expr: optional Milvus-style scalar filter expression.
            output_fields: optional whitelist of fields to include in entity.
            anns_field: name of the vector field to search on.
            group_by_field: optional scalar field to group results by.
            group_size: number of results per group (default 1).
            strict_group_size: if True, discard groups with fewer than
                group_size results.
            radius: optional distance lower bound (exclusive).
            range_filter: optional distance upper bound (inclusive).
            offset: number of results to skip before returning (default 0).
            ranker: optional request-level Boost Ranker spec.
            search_params: optional engine-side ANN tuning params (e.g.
                ``{"ef": 128}`` for HNSW, ``{"nprobe": 16}`` for IVF).

        Returns:
            List of length nq. Each inner list has dicts of shape
            ``{"id": pk, "distance": float, "entity": {field: value, ...}}``.
            When group_by_field is set, results are grouped and flattened
            (up to top_k * group_size total hits per query).
        """
        if not isinstance(query_vectors, list):
            raise TypeError(
                f"query_vectors must be a list, got {type(query_vectors).__name__}"
            )
        if not query_vectors:
            return []

        self._require_loaded()
        _user_output_fields = list(output_fields) if output_fields is not None else None

        # Validate group_by_field
        if group_by_field is not None:
            gf = _schema_field(
                self._schema,
                group_by_field,
                error_message=f"group_by_field {group_by_field!r} not found in schema",
            )
            _GROUP_BY_ALLOWED = (
                DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
                DataType.BOOL, DataType.VARCHAR,
            )
            if gf.dtype not in _GROUP_BY_ALLOWED:
                raise SchemaValidationError(
                    f"group_by_field {group_by_field!r} has type {gf.dtype.name} "
                    f"which is not supported for group_by"
                )

        # Over-fetch when group_by, range search, or offset is active
        effective_top_k = top_k + offset
        if group_by_field is not None:
            effective_top_k = max((top_k + offset) * group_size * 3, (top_k + offset) * 10)
        if radius is not None or range_filter is not None:
            effective_top_k = max(effective_top_k, (top_k + offset) * 5)
        if ranker is not None:
            effective_top_k = max(effective_top_k, (top_k + offset) * 10)

        # Resolve the target vector field
        vector_field = self._resolve_anns_field(anns_field)
        metric_type = self.resolve_search_metric(vector_field, metric_type)
        field_schema = next(f for f in self._schema.fields if f.name == vector_field)

        _boost_field_injected = False
        if ranker is not None and output_fields is not None:
            requested = set(output_fields)
            schema_output_fields = [
                f.name for f in self._schema.fields
                if f.name == self._pk_name or f.name in requested or not f.is_primary
            ]
            output_fields = list(dict.fromkeys(
                schema_output_fields + list(output_fields)
            ))
            _boost_field_injected = True

        # If grouping is active, ensure the group key is available for
        # post-processing even when the user did not request it.
        _group_by_field_injected = False
        if group_by_field is not None and output_fields is not None:
            if group_by_field not in output_fields:
                output_fields = list(output_fields) + [group_by_field]
                _group_by_field_injected = True

        search_projection_plan = build_projection_plan(
            output_fields, self._schema, api_kind="search"
        )

        if field_schema.dtype == DataType.SPARSE_FLOAT_VECTOR:
            self._validate_sparse_tuning(vector_field, metric_type, search_params or {})
            raw_results = self._search_sparse(
                query_vectors=query_vectors,
                vector_field=vector_field,
                top_k=effective_top_k,
                metric_type=metric_type,
                partition_names=partition_names,
                expr=expr,
                output_fields=output_fields,
                timezone=timezone,
            )
        else:
            # Dense float vector search — auto-embed text queries if needed
            query_vectors = self._maybe_embed_queries(query_vectors, vector_field)
            q_arr = np.asarray(query_vectors, dtype=np.float32)
            if q_arr.ndim != 2:
                raise ValueError(
                    f"query_vectors must be a 2-D list, got shape {q_arr.shape}"
                )
            compiled_filter = self._compile_filter(expr, timezone=timezone) if expr else None
            indexed_filter_plan = self._indexed_filter_plan(compiled_filter)
            seg_snap, delta_snap, mt = self._read_snapshot()
            raw_results = execute_search_with_index(
                query_vectors=q_arr,
                segments=seg_snap,
                memtable=mt,
                delta_index=delta_snap,
                top_k=effective_top_k,
                metric_type=metric_type,
                pk_field=self._pk_name,
                vector_field=vector_field,
                partition_names=partition_names,
                compiled_filter=compiled_filter,
                output_fields=output_fields,
                indexed_filter_plan=indexed_filter_plan,
                project_record_fn=lambda record: project_record(
                    record, self._schema, search_projection_plan
                ),
                search_params=search_params,
            )

        # Apply range filter (before group_by)
        if radius is not None or range_filter is not None:
            range_limit = effective_top_k if ranker is not None else top_k + offset
            raw_results = _apply_range_filter(
                raw_results, radius, range_filter, range_limit,
                metric_type=metric_type,
            )

        if ranker is not None:
            from milvus_lite.rerank.boost import apply_boost_ranker

            raw_results = apply_boost_ranker(
                raw_results,
                ranker,
                metric_type=metric_type,
                pk_name=self._pk_name,
                compile_filter=lambda s: self._compile_filter(s, timezone=timezone),
                row_matches_filter=_row_matches_filter,
            )

        if group_by_field is not None:
            raw_results = _apply_group_by(
                raw_results, group_by_field, top_k + offset,
                group_size, strict_group_size,
            )
        if offset > 0:
            raw_results = [hits[offset:offset + top_k] for hits in raw_results]
        elif ranker is not None:
            raw_results = [hits[:top_k] for hits in raw_results]
        _convert_hits_to_milvus_distances(raw_results, metric_type)

        if _boost_field_injected or _group_by_field_injected:
            raw_results = _strip_injected_output_fields(
                raw_results, self._schema, _user_output_fields
            )

        return raw_results

    def _resolve_anns_field(self, anns_field: Optional[str]) -> str:
        """Resolve the anns_field parameter to a concrete field name.

        Returns the first FLOAT_VECTOR field if anns_field is None.
        Validates that the field exists and is a vector type.
        """
        if anns_field is None:
            if self._vector_name is None:
                # Sparse-only collection — caller must specify anns_field
                # explicitly (e.g. the sparse vector field name).
                raise SchemaValidationError(
                    "collection has no FLOAT_VECTOR field; "
                    "specify anns_field explicitly for sparse search"
                )
            return self._vector_name

        field = _schema_field(
            self._schema,
            anns_field,
            error_message=f"anns_field {anns_field!r} not found in schema",
        )
        if field.dtype not in (DataType.FLOAT_VECTOR, DataType.SPARSE_FLOAT_VECTOR):
            raise SchemaValidationError(
                f"anns_field {anns_field!r} is not a vector field "
                f"(dtype={field.dtype.name})"
            )
        return anns_field

    def resolve_search_metric(
        self, anns_field: Optional[str] = None, metric_type: Optional[str] = None,
    ) -> str:
        """Resolve a request metric using its target field, never another index."""
        field_name = self._resolve_anns_field(anns_field)
        field = _schema_field(self._schema, field_name)
        if metric_type is not None:
            if not isinstance(metric_type, str):
                raise SchemaValidationError(f"field {field_name!r}: metric_type must be a string")
            metric_type = metric_type.upper()
        spec = self._index_specs.get(field_name)
        if field.dtype == DataType.SPARSE_FLOAT_VECTOR:
            expected = "BM25" if field_name in self._bm25_analyzers else "IP"
            if spec is not None:
                self._validate_sparse_index_config(
                    field_name, spec.index_type, spec.metric_type,
                    spec.build_params, spec.search_params,
                )
            if metric_type is not None and metric_type != expected:
                raise SchemaValidationError(
                    f"sparse field {field_name!r} requires metric {expected}, got {metric_type!r}"
                )
            return expected
        metric = metric_type or (spec.metric_type if spec is not None else "COSINE")
        if metric not in ("COSINE", "L2", "IP"):
            raise SchemaValidationError(f"field {field_name!r}: unsupported dense metric {metric!r}")
        return metric

    def _validate_sparse_index_config(self, field_name, index_type, metric_type, params, search_params):
        expected = "BM25" if field_name in self._bm25_analyzers else "IP"
        if index_type != "SPARSE_INVERTED_INDEX" or metric_type != expected:
            raise SchemaValidationError(
                f"sparse field {field_name!r} requires SPARSE_INVERTED_INDEX with metric {expected}; "
                f"got {index_type!r}/{metric_type!r}. For an existing index, release, drop, "
                "and recreate it with the allowed metric."
            )
        self._validate_sparse_tuning(field_name, metric_type, params)
        self._validate_sparse_tuning(field_name, metric_type, search_params)

    @staticmethod
    def _validate_sparse_tuning(field_name, metric_type, params):
        for name in ("bm25_k1", "bm25_b"):
            if name not in params:
                continue
            if metric_type != "BM25":
                raise SchemaValidationError(f"IP field {field_name!r} does not accept {name}")
            try:
                value = float(params[name])
                valid = math.isfinite(value) and not isinstance(params[name], bool)
                valid = valid and (value > 0 if name == "bm25_k1" else 0 <= value <= 1)
            except (ValueError, TypeError, OverflowError):
                valid = False
            if not valid:
                raise SchemaValidationError(f"field {field_name!r}: invalid {name}")
        for name in ("drop_ratio_build", "drop_ratio_search"):
            if name in params:
                try:
                    exact = float(params[name]) == 0
                except (ValueError, TypeError, OverflowError):
                    exact = False
                if not exact:
                    raise SchemaValidationError(f"field {field_name!r}: only {name}=0 is supported")
        algorithm = params.get("inverted_index_algo", "TAAT_NAIVE")
        if not isinstance(algorithm, str) or algorithm.upper() != "TAAT_NAIVE":
            raise SchemaValidationError(
                f"field {field_name!r}: unsupported sparse algorithm {algorithm!r}; use TAAT_NAIVE"
            )

    def _search_sparse(
        self,
        query_vectors: List,
        vector_field: str,
        top_k: int,
        metric_type: str,
        partition_names: Optional[List[str]],
        expr: Optional[str],
        output_fields: Optional[List[str]],
        timezone: Optional[str] = None,
    ) -> List[List[dict]]:
        """Sparse search using independent IP or BM25 per-segment indexes.

        Architecture (Perf-3):
        - Each immutable segment gets a cached sparse scorer
          (built once, reused across searches).
        - The mutable memtable's index is rebuilt each search (small).
        - Per-source top-k results are merged globally.

        TODO: BM25 IDF accuracy — each segment currently uses its own IDF
        statistics, so BM25 scores from different segments have different
        baselines. Fix: aggregate global statistics (doc_count/avgdl/df
        summed across segments) at search time and use global IDF for
        scoring. Similar to Elasticsearch's DFS_QUERY_THEN_FETCH strategy.
        """
        from milvus_lite.analyzer.sparse import bytes_to_sparse
        from milvus_lite.index.sparse_factory import (
            _search_prepared_sparse_index,
            create_sparse_index,
            sparse_index_matches,
        )

        partition_filter = set(partition_names) if partition_names else None
        projection_plan = build_projection_plan(
            output_fields, self._schema, api_kind="search"
        )

        sparse_spec = self._index_specs.get(vector_field)
        index_params = sparse_spec.build_params if sparse_spec else {}

        # Convert query vectors upfront
        query_sparse = self._prepare_sparse_queries(query_vectors, vector_field)
        nq = len(query_sparse)
        compiled_filter = self._compile_filter(expr, timezone=timezone) if expr else None
        indexed_filter_plan = self._indexed_filter_plan(compiled_filter)

        # Per-source candidates: (distance, global_pk, source_ref)
        Candidate = Tuple[float, Any, Any]  # (dist, pk, (tbl, row_idx))
        per_query_candidates: List[List[Candidate]] = [[] for _ in range(nq)]

        # Read snapshot — keeps segment cache and tombstones from crossing
        # compaction / tombstone-GC generations.
        seg_snapshot, delta_snap, mt = self._read_snapshot()
        mt_deletes = mt.delete_index_snapshot()

        # ── Build global pk→best_seq map for cross-segment dedup ──
        global_pk_seq: Dict[Any, int] = {}
        for seg in seg_snapshot:
            # Resolve collection-wide versions before partition pruning, just
            # as for MemTable rows. Moving a pk must not reveal its old version
            # in the source partition after the new version is flushed.
            for i, pk in enumerate(seg.pks):
                seq = int(seg.seqs[i])
                if pk not in global_pk_seq or seq > global_pk_seq[pk]:
                    global_pk_seq[pk] = seq
        # Resolve versions by sequence, not by physical source order.
        for pk, (_, _, seq) in mt.pk_index_snapshot():
            global_pk_seq[pk] = max(seq, global_pk_seq.get(pk, -1))

        # ── Per-segment search (cached indexes) ──────────────────
        for seg in seg_snapshot:
            if partition_filter is not None:
                if seg.partition not in partition_filter:
                    continue
            table = seg.table
            if table is None or len(table) == 0:
                continue

            # Build or reuse cached sparse index for this segment
            cached_idx = seg.sparse_indexes.get(vector_field)
            if not sparse_index_matches(cached_idx, metric_type, index_params):
                sparse_batch = table.column(vector_field).to_pylist()
                sparse_vecs = [
                    bytes_to_sparse(r) if isinstance(r, bytes) else (r or {})
                    for r in sparse_batch
                ]
                cached_idx = create_sparse_index(metric_type, index_params)
                cached_idx.build(sparse_vecs)  # no valid_mask — full segment
                seg.sparse_indexes[vector_field] = cached_idx

            # Build valid_mask for this segment (dedup + tombstone + filter)
            pks = seg.pks
            seqs = seg.seqs
            n = len(pks)
            valid_mask = np.ones(n, dtype=bool)
            for i in range(n):
                pk, seq = pks[i], int(seqs[i])
                pending_delete = mt_deletes.get(pk)
                if (delta_snap.is_deleted(pk, seq)
                        or (pending_delete is not None and pending_delete[0] > seq
                            and pending_delete[1] in (ALL_PARTITIONS, seg.partition))):
                    valid_mask[i] = False
                elif global_pk_seq.get(pk, -1) > seq:
                    # Stale version — a newer version exists in another segment or memtable
                    valid_mask[i] = False

            # Apply scalar filter
            if compiled_filter is not None:
                from milvus_lite.search.indexed_filter import evaluate_segment_filter
                valid_mask = valid_mask & evaluate_segment_filter(
                    seg, compiled_filter, indexed_filter_plan,
                )

            if not valid_mask.any():
                continue

            # Search this segment's cached index
            local_ids, dists = _search_prepared_sparse_index(
                cached_idx, query_sparse, top_k, valid_mask=valid_mask,
            )
            for qi in range(nq):
                for j in range(top_k):
                    lid = int(local_ids[qi, j])
                    if lid < 0:
                        break
                    per_query_candidates[qi].append(
                        (float(dists[qi, j]), pks[lid], (table, lid))
                    )

        # ── Memtable search (rebuilt each time — small + mutable) ─
        mt_pks: list = []
        mt_sparse: list = []
        mt_refs: list = []
        for pk, seq, record in mt.active_record_snapshots(
            partition_names=partition_names
        ):
            if delta_snap.is_deleted(pk, seq) or global_pk_seq.get(pk, -1) > seq:
                continue
            raw = record.get(vector_field)
            mt_pks.append(pk)
            mt_sparse.append(
                bytes_to_sparse(raw) if isinstance(raw, bytes) else (raw or {})
            )
            mt_refs.append((record, seq))

        if mt_pks:
            mt_valid = np.ones(len(mt_pks), dtype=bool)

            if compiled_filter is not None:
                from milvus_lite.search.filter.eval.python_backend import _eval_row
                for i in range(len(mt_pks)):
                    if mt_valid[i]:
                        record, _seq = mt_refs[i]
                        if not _eval_row(compiled_filter.ast, record):
                            mt_valid[i] = False

            mt_idx = create_sparse_index(metric_type, index_params)
            mt_idx.build(mt_sparse, valid_mask=mt_valid)
            local_ids, dists = _search_prepared_sparse_index(mt_idx, query_sparse, top_k)
            for qi in range(nq):
                for j in range(top_k):
                    lid = int(local_ids[qi, j])
                    if lid < 0:
                        break
                    per_query_candidates[qi].append(
                        (float(dists[qi, j]), mt_pks[lid], mt_refs[lid])
                    )

        # ── Global merge + dedup + materialize ────────────────────
        # Dedup: if same pk appears from segment + memtable, keep
        # the one with the highest seq (latest version).
        def _is_memtable_sparse_ref(source: Any) -> bool:
            return isinstance(source, tuple) and bool(source) and isinstance(source[0], dict)

        results: List[List[dict]] = []
        for qi in range(nq):
            candidates = per_query_candidates[qi]
            # First, deduplicate by pk keeping the latest version (highest seq).
            pk_best: dict = {}  # pk → (dist, pk, (tbl, row_i))
            for cand in candidates:
                dist, pk, source = cand
                if _is_memtable_sparse_ref(source):
                    _record, seq = source
                    seq = int(seq)
                else:
                    tbl, row_i = source
                    seq = int(tbl.column("_seq")[row_i].as_py())
                if pk not in pk_best or seq > pk_best[pk][0]:
                    pk_best[pk] = (seq, cand)
            deduped = [v[1] for v in pk_best.values()]
            # Sort by distance ascending (smaller = better)
            deduped.sort(key=lambda c: c[0])
            hits: list = []
            for dist, pk, source in deduped:
                # Deferred materialization
                entity = {}
                if _is_memtable_sparse_ref(source):
                    source, _seq = source
                    entity = project_record(
                        source, self._schema, projection_plan
                    )
                else:
                    tbl, row_i = source
                    record = {
                        name: tbl.column(name)[row_i].as_py()
                        for name in tbl.column_names
                        if name not in ("_seq", "_partition")
                    }
                    entity = project_record(
                        record, self._schema, projection_plan
                    )
                hits.append({"id": pk, "distance": dist, "entity": entity})
                if len(hits) >= top_k:
                    break
            results.append(hits)

        return results

    def _maybe_embed_queries(self, query_vectors: List, vector_field: str) -> List:
        """If query_vectors contains strings and this field has a TEXT_EMBEDDING
        function, auto-embed them. Otherwise return as-is."""
        if not query_vectors or not isinstance(query_vectors[0], str):
            return query_vectors

        # Find the embedding provider for this vector field
        provider = None
        for _in, out, prov in self._embedding_providers:
            if out == vector_field:
                provider = prov
                break

        if provider is None:
            raise SchemaValidationError(
                f"Text query on field {vector_field!r} requires a "
                f"TEXT_EMBEDDING function targeting that field"
            )

        embedded = []
        for qv in query_vectors:
            if isinstance(qv, str):
                embedded.append(provider.embed_query(qv))
            else:
                embedded.append(qv)
        return embedded

    def _prepare_sparse_queries(self, query_vectors: List, vector_field: str) -> List[Dict[int, float]]:
        """Validate the entire batch against the target field's producer."""
        from milvus_lite.schema.sparse import normalize_sparse_vector
        from milvus_lite.analyzer.sparse import compute_tf

        analyzer = self._bm25_analyzers.get(vector_field)
        query_sparse: List[Dict[int, float]] = []
        for qv in query_vectors:
            if analyzer is not None:
                if not isinstance(qv, str):
                    raise SchemaValidationError(
                        f"BM25 field {vector_field!r} requires a text query, not a sparse vector"
                    )
                query_sparse.append(compute_tf(analyzer.analyze(qv)))
            else:
                try:
                    query_sparse.append(normalize_sparse_vector(qv))
                except ValueError as exc:
                    raise SchemaValidationError(f"sparse query field {vector_field!r}: {exc}") from exc
        return query_sparse

    def query(
        self,
        expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
        partition_names: Optional[List[str]] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        timezone: Optional[str] = None,
        order_by_pk: bool = False,
    ) -> List[dict]:
        """Pure scalar query — no vector, no distance.

        Returns all records matching the filter expression. Used for
        Milvus-style query() workflows where you just want to find rows
        by their scalar attributes.

        Args:
            expr: Milvus-style filter expression. None or empty string
                means "return all records" (used by query_iterator).
            output_fields: subset of fields to include in returned dicts.
                None means all schema fields (with _seq / _partition stripped).
                The pk field is always included.
            partition_names: optional partition filter
            limit: max number of rows to return; None = unbounded
            offset: number of matching rows to skip
            timezone: optional timezone for TIMESTAMPTZ expressions
            order_by_pk: sort live rows by primary key before applying
                offset/limit. Used by cursor-based query iterators.

        Returns:
            List of dicts (each a record matching the filter). By default,
            order is "segments first, then MemTable" and follows each
            source's underlying iteration order. With order_by_pk, rows are
            returned in ascending primary-key order.
        """
        if expr is not None and not isinstance(expr, str):
            raise TypeError("query() expr must be a string or None")

        self._require_loaded()

        compiled_filter = self._compile_filter(expr, timezone=timezone) if expr else None
        projection_plan = build_projection_plan(
            output_fields, self._schema, api_kind="query"
        )
        indexed_filter_plan = self._indexed_filter_plan(compiled_filter)

        seg_snap, delta_snap, mt = self._read_snapshot()

        from milvus_lite.search.assembler import materialize_record

        # Only immutable segments can reuse their PK ordering between
        # requests. Pending writes (including deletes) need the full mask.
        if (
            order_by_pk and limit is not None and limit > 0
            and offset >= 0 and mt.size() == 0
        ):
            page = segment_pk_page(
                seg_snap, delta_snap, self._pk_name, compiled_filter,
                partition_names, offset, limit,
            )
            if page is not None:
                return [
                    project_record(
                        materialize_record(src), self._schema, projection_plan,
                    )
                    for src in page
                ]

        all_pks, all_seqs, _all_vectors, all_rec_sources, filter_mask = assemble_candidates(
            segments=seg_snap,
            memtable=mt,
            vector_field=self._vector_name,
            partition_names=partition_names,
            filter_compiled=compiled_filter,
            indexed_filter_plan=indexed_filter_plan,
        )

        if not all_pks:
            return []

        # Combine bitmap (dedup + tombstone) with filter_mask via build_valid_mask.
        from milvus_lite.search.bitmap import build_valid_mask
        # Use the DeltaIndex captured with seg_snap above; bg GC may
        # mutate the live DeltaIndex after candidate assembly starts.
        mask = build_valid_mask(
            all_pks, all_seqs, delta_snap,
            filter_mask=filter_mask, memtable=mt,
        )

        # Deferred materialization: only materialize records that pass the mask.
        effective_limit = (offset + limit) if limit is not None else None
        live_indices = np.flatnonzero(mask)
        if order_by_pk:
            live_indices = sorted(
                live_indices,
                key=lambda index: all_pks[int(index)],
            )
        out: List[dict] = []
        for i in live_indices:
            rec = materialize_record(all_rec_sources[int(i)])
            out.append(project_record(rec, self._schema, projection_plan))
            if effective_limit is not None and len(out) >= effective_limit:
                break
        return out[offset:]

    def _index_dir(self, partition: str) -> str:
        """Phase 9.4: canonical path for a partition's index sidecar dir.

        Layout: ``data_dir/partitions/<partition>/indexes/``

        The directory is created on demand by build_or_load_index when
        the first index sidecar is written.
        """
        return os.path.join(self._data_dir, "partitions", partition, "indexes")

    def _require_loaded(self) -> None:
        """Phase 9.3 guard: search/get/query require loaded state.

        Collections without an IndexSpec are auto-loaded on construction
        (see __init__), so this only fires after explicit create_index +
        no load(), or after explicit release().
        """
        if self._load_state != "loaded":
            raise CollectionNotLoadedError(
                f"Collection {self._name!r} is in state {self._load_state!r}; "
                f"call load() before search/get/query"
            )

    def _compile_filter(
        self,
        expr_str: str,
        timezone: Optional[str] = None,
    ) -> "CompiledExpr":
        """Parse + compile a filter expression, with LRU caching.

        The cache is keyed on the expression string plus the effective
        timezone, because naive TIMESTAMPTZ literals are normalized at
        parse time.
        """
        default_timezone = self._effective_timezone(timezone)
        cache_key = (expr_str, default_timezone)
        cached = self._filter_cache.get(cache_key)
        if cached is not None:
            return cached
        from milvus_lite.search.filter import compile_filter
        compiled = compile_filter(
            expr_str,
            self._schema,
            default_timezone=default_timezone,
        )
        self._filter_cache.put(cache_key, compiled)
        return compiled

    def _indexed_filter_plan(self, compiled_filter):
        if compiled_filter is None:
            return None
        indexed_fields = {
            field_name for field_name in compiled_filter.fields
            if _is_scalar_index_spec(self._index_specs.get(field_name))
        }
        if not indexed_fields:
            return None
        return plan_indexed_filter(compiled_filter, indexed_fields)

    def _build_or_load_segment_index(self, seg: Segment, spec: IndexSpec) -> None:
        if _field_dtype(self._schema, spec.field_name) == DataType.SPARSE_FLOAT_VECTOR:
            self._validate_sparse_index_config(
                spec.field_name, spec.index_type, spec.metric_type, spec.build_params, spec.search_params,
            )
            return  # Sparse indexes are built lazily by search, not as sidecars.
        index_dir = self._index_dir(seg.partition)
        if _is_scalar_index_spec(spec):
            seg.build_or_load_scalar_index(
                spec,
                index_dir,
                _field_dtype(self._schema, spec.field_name),
            )
        else:
            seg.build_or_load_index(spec, index_dir)

    def _effective_timezone(self, timezone: Optional[str] = None) -> Optional[str]:
        if timezone is not None and timezone != "":
            return validate_timezone_name(timezone)
        return (
            self._schema.properties.get("timezone")
            or self._database_properties.get("timezone")
        )

    @_serialized_write
    def flush(self) -> None:
        """Force a synchronous flush of the current MemTable.

        No-op if the MemTable is empty.
        """
        if self._memtable.size() == 0:
            return
        self._trigger_flush()

    # ── partition CRUD (Phase 9.1) ──────────────────────────────

    @_serialized_write
    def create_partition(self, partition_name: str) -> None:
        """Create a new partition.

        - Registers the partition on the manifest (raises
          PartitionAlreadyExistsError if already there).
        - Persists the manifest atomically.
        - Creates the on-disk partition directory so flush can write
          into it later. The dir is empty at this point.
        """
        if self._partition_key_field is not None:
            raise SchemaValidationError(
                "cannot create manual partitions when partition key is set "
                f"(partition_key field: {self._partition_key_field!r})"
            )
        with self._maintenance_lock:
            self._manifest.add_partition(partition_name)
            self._manifest.save()
        partition_dir = os.path.join(
            self._data_dir, "partitions", partition_name
        )
        os.makedirs(partition_dir, exist_ok=True)

    def _partition_drop_delta(self, partition_name: str) -> Optional[pa.Table]:
        """Find older rows that would otherwise become visible after a drop.

        Called with the writer and maintenance locks held after flushing.
        Only inspect primary keys, sequence numbers and delete files.
        """
        if partition_name == DEFAULT_PARTITION:
            return None  # The manifest rejects this drop.
        segments = self._segment_cache.values()
        if not any(seg.partition != partition_name for seg in segments):
            return None

        # A scoped delete may exist only in the partition being removed.
        paths = [
            os.path.join(self._data_dir, "partitions", partition_name, rel)
            for rel in self._manifest.get_delta_files(partition_name)
        ]
        removed = DeltaIndex.rebuild_from(self._pk_name, {partition_name: paths}).snapshot
        for seg in segments:
            if seg.partition == partition_name:
                for pk, seq in zip(seg.pks, seg.seqs):
                    removed[pk] = max(removed.get(pk, -1), int(seq))

        surviving: Dict[Any, int] = {}
        for seg in segments:
            if seg.partition != partition_name:
                for pk in removed.keys() & seg.pk_to_row.keys():
                    seq = int(seg.seqs[seg.pk_to_row[pk]])
                    surviving[pk] = max(surviving.get(pk, -1), seq)
        hidden = [pk for pk, seq in surviving.items() if seq < removed[pk]]
        if not hidden:
            return None
        return pa.Table.from_pydict(
            {self._pk_name: hidden, "_seq": [self._next_seq] * len(hidden)},
            schema=build_delta_schema(self._schema),
        )

    @_serialized_write
    def drop_partition(self, partition_name: str) -> None:
        """Drop a partition and remove all its on-disk files.

        - Forbidden for the default partition (raises
          DefaultPartitionError via manifest).
        - Raises PartitionNotFoundError if the partition doesn't exist.
        - Auto-flushes any pending MemTable rows first so we don't
          lose live writes that target this partition.
        - Removes the partition from the manifest, then deletes the
          on-disk partition directory (which contains data + delta +
          future indexes/).
        - Drops any cached Segments belonging to this partition.

        Keep older versions of a moved key hidden. Publish any required
        tombstones in the default partition together with the drop.
        """
        if self._partition_key_field is not None:
            raise SchemaValidationError(
                "cannot drop partitions when partition key is set "
                f"(partition_key field: {self._partition_key_field!r})"
            )
        # Validate first so we don't trigger an unnecessary flush.
        if not self._manifest.has_partition(partition_name):
            raise PartitionNotFoundError(partition_name)

        # Flush any pending writes so we don't drop in-flight rows
        # silently (the user's "insert then drop" should not lose
        # the inserts).  Flush is outside the lock — _trigger_flush
        # acquires _maintenance_lock internally (RLock, re-entrant).
        if self._memtable.size() > 0:
            self._trigger_flush()

        with self._maintenance_lock:
            delta = self._partition_drop_delta(partition_name)
            rel = None
            seq = self._manifest.current_seq
            if delta is not None:
                seq = self._next_seq
                target = os.path.join(self._data_dir, "partitions", DEFAULT_PARTITION)
                rel = write_delta_file(delta, target, seq, seq)

            # Directory sync may fail after the manifest was replaced. Match
            # the state visible on disk even when the caller gets an error.
            version = self._manifest.version
            try:
                self._manifest.commit_partition_drop(partition_name, rel, seq)
            finally:
                if self._manifest.version != version:
                    for key in list(self._segment_cache):
                        if key[0] == partition_name:
                            del self._segment_cache[key]
                    if delta is not None:
                        self._next_seq += 1
                        try:
                            self._delta_index.add_table(delta)
                        except BaseException:
                            self._manifest.needs_recovery = True
                            raise

        # Remove on-disk partition directory.  Safe outside the lock:
        # the partition is already gone from the manifest, so bg
        # compaction (which iterates manifest.list_partitions under
        # the lock) will never touch this directory.
        partition_dir = os.path.join(
            self._data_dir, "partitions", partition_name
        )
        if os.path.exists(partition_dir):
            snapshot_data_refs, snapshot_delta_refs, snapshot_index_refs = snapshot_references(
                self._data_dir
            )
            pinned = set()
            pinned.update(snapshot_data_refs.get(partition_name, set()))
            pinned.update(snapshot_delta_refs.get(partition_name, set()))
            pinned.update(snapshot_index_refs.get(partition_name, set()))

            for root, dirs, files in os.walk(partition_dir, topdown=False):
                for filename in files:
                    abs_path = os.path.join(root, filename)
                    rel = normalize_rel_path(
                        os.path.relpath(abs_path, partition_dir)
                    )
                    if rel in pinned:
                        continue
                    os.remove(abs_path)
                for dirname in dirs:
                    abs_dir = os.path.join(root, dirname)
                    if not os.listdir(abs_dir):
                        os.rmdir(abs_dir)
            if not os.listdir(partition_dir):
                os.rmdir(partition_dir)

    def list_partitions(self) -> List[str]:
        """Return all partition names, sorted."""
        return self._manifest.list_partitions()

    def has_partition(self, partition_name: str) -> bool:
        """Check whether a partition exists."""
        return self._manifest.has_partition(partition_name)

    # ── index lifecycle (Phase 9.3) ─────────────────────────────

    def create_index(
        self,
        field_name: str,
        index_params: dict,
    ) -> None:
        """Validate and persist an index without changing the load state.

        Vector fields require index_type and metric_type. Supported scalar
        fields default to INVERTED and accept only an omitted metric or NONE.
        When loaded, build indexes for existing segments immediately.

        Args:
            field_name: field declared in the schema.
            index_params: index configuration, e.g. for a dense vector::

                {
                    "index_type":  "HNSW" | "BRUTE_FORCE" | ...,
                    "metric_type": "COSINE" | "L2" | "IP",
                    "params":      {...},   # optional, build_params
                    "search_params": {...}, # optional, search defaults
                }

        Raises:
            IndexAlreadyExistsError: an index already exists
            SchemaValidationError: unknown field or incompatible index configuration
        """
        with self._maintenance_lock:
            self._check_open()
            if field_name in self._index_specs:
                raise IndexAlreadyExistsError(
                    f"index already exists for field {field_name!r}; "
                    f"call drop_index first"
                )

            target = _schema_field(
                self._schema,
                field_name,
                error_message=f"unknown field {field_name!r} for create_index",
            )

            if target.dtype in (DataType.FLOAT_VECTOR, DataType.SPARSE_FLOAT_VECTOR):
                for key in ("index_type", "metric_type"):
                    if index_params.get(key) is None:
                        raise SchemaValidationError(
                            f"create_index missing required {key!r} parameter"
                        )

            index_type = str(index_params.get("index_type", "INVERTED")).upper()
            build_params = dict(index_params.get("params") or {})
            metric_type = index_params.get("metric_type", "NONE")
            if not isinstance(metric_type, str):
                raise SchemaValidationError(f"field {field_name!r}: metric_type must be a string")
            metric_type = metric_type.upper()

            if target.dtype == DataType.FLOAT_VECTOR:
                if index_type not in IMPLEMENTED_DENSE_INDEX_TYPES:
                    raise SchemaValidationError(
                        f"field {field_name!r}: unsupported dense index_type {index_type!r}"
                    )
                if metric_type not in SUPPORTED_METRICS:
                    raise SchemaValidationError(
                        f"field {field_name!r}: unsupported dense metric_type {metric_type!r}"
                    )
            elif target.dtype == DataType.SPARSE_FLOAT_VECTOR:
                self._validate_sparse_index_config(
                    field_name, index_type, metric_type, build_params,
                    index_params.get("search_params") or {},
                )
            else:
                if index_type in KNOWN_VECTOR_INDEX_TYPES:
                    raise SchemaValidationError(
                        f"field {field_name!r} has type {target.dtype.name}; "
                        f"create_index with index_type {index_type!r} requires a vector field"
                    )
                _validate_scalar_index_request(target.dtype, index_type, metric_type)

            spec = IndexSpec(
                field_name=field_name,
                index_type=index_type,
                metric_type=metric_type,
                build_params=build_params,
                search_params=dict(index_params.get("search_params") or {}),
            )

            self._index_specs[field_name] = spec
            self._manifest.set_index_spec(spec)
            self._manifest.save()

            for seg in self._segment_cache.values():
                seg.sparse_indexes.pop(field_name, None)

            # Milvus semantics: create_index preserves load state. If
            # loaded, build indexes inline for existing segments so search
            # works immediately. If released, the build is lazy on load().
            if self._load_state == "loaded":
                for seg in self._segment_cache.values():
                    if seg.num_rows > 0:
                        self._build_or_load_segment_index(seg, spec)

    def _drop_targets(self, field_name: Optional[str]) -> Tuple[IndexSpec, ...]:
        """Capture the intended targets while holding the maintenance lock."""
        self._check_open()
        if not self._index_specs:
            raise IndexNotFoundError("no index to drop")
        if field_name is not None and field_name not in self._index_specs:
            raise IndexNotFoundError(f"no index on field {field_name!r}")
        if self._load_state == "loaded":
            raise SchemaValidationError(
                "index cannot be dropped on loaded collection; call release() first"
            )
        if field_name is None:
            return tuple(self._index_specs.values())
        return (self._index_specs[field_name],)

    def drop_index(self, field_name: Optional[str] = None) -> None:
        """Drop the specified field's index, or all indexes if omitted."""
        with self._maintenance_lock:
            drop_specs = self._drop_targets(field_name)

        # The worker needs the maintenance lock, so release it while waiting.
        self._wait_for_bg()

        with self._maintenance_lock:
            # Even an identically configured replacement is a different index.
            current = self._drop_targets(field_name)
            if len(current) != len(drop_specs) or any(
                old is not new for old, new in zip(drop_specs, current)
            ):
                raise IndexNotFoundError("index changed while waiting to drop it")

            # Release in-memory indexes for the affected fields.
            for spec in drop_specs:
                for seg in self._segment_cache.values():
                    seg.release_index(field_name=spec.field_name)

            # Delete on-disk sidecars matching the dropped (field, type)
            # pair, unless a snapshot still references them.
            _snapshot_data_refs, _snapshot_delta_refs, snapshot_index_refs = snapshot_references(
                self._data_dir
            )
            for spec in drop_specs:
                suffix = _index_file_suffix(spec)
                for partition in self._manifest.list_partitions():
                    index_dir = self._index_dir(partition)
                    if not os.path.exists(index_dir):
                        continue
                    pinned = snapshot_index_refs.get(partition, set())
                    for entry in os.listdir(index_dir):
                        rel = persisted_rel_path("indexes", entry)
                        if entry.endswith(suffix) and rel not in pinned:
                            try:
                                os.remove(os.path.join(index_dir, entry))
                            except OSError:
                                pass

            # Remove from specs
            for spec in drop_specs:
                del self._index_specs[spec.field_name]
                self._manifest.remove_index_spec(spec.field_name)
            self._manifest.save()

            # If no indexes remain, auto-load (backward compat).
            if not self._index_specs:
                self._load_state = "loaded"

    def index_specs_snapshot(self) -> Dict[str, IndexSpec]:
        """Pin the frozen specs without exposing the mutable field mapping."""
        with self._maintenance_lock:
            return self._index_specs.copy()

    def index_description_snapshot(self) -> Tuple[Dict[str, IndexSpec], int]:
        """Capture index metadata and the live row count at the same instant."""
        with self._maintenance_lock:
            specs = self._index_specs.copy()
            if not specs:
                return specs, 0
            segments, delta, mt = self._read_snapshot()
            # The active MemTable can still change while the segments are pinned.
            frozen_mt = mt.frozen_copy()

        # Keep the full scan outside the maintenance and MemTable locks.
        return specs, self._num_entities(
            partition_names=None, snapshot=(segments, delta, frozen_mt),
        )

    def has_index(self, field_name: Optional[str] = None) -> bool:
        """True iff create_index has been called (and not dropped).
        If field_name is given, checks that specific field."""
        if field_name is not None:
            return field_name in self._index_specs
        return bool(self._index_specs)

    def list_indexes(self) -> List[str]:
        """Return index names for this collection.

        pymilvus's search_iterator v1 matches ``index_name`` against
        ``anns_field``, so MilvusLite reports the field name as the
        public index name.
        """
        return sorted(self.index_specs_snapshot())

    def get_index_info(self, field_name: Optional[str] = None) -> Optional[dict]:
        """Return IndexSpec as dict. If field_name is None, returns first."""
        specs = self.index_specs_snapshot()
        spec = (specs.get(field_name) if field_name is not None
                else next(iter(specs.values()), None))
        return spec.to_dict() if spec else None

    def load(self) -> None:
        """Move to the loaded state. Build or load a VectorIndex per
        segment if an IndexSpec exists; idempotent if already loaded.

        Phase 9.4: indexes are persisted to disk. The first load() after
        a fresh create_index builds them and writes index sidecars; every
        subsequent load() (including after process restart) reads them
        back via Segment.build_or_load_index, so cold-start is fast.

        Phase 9.3-9.4 only routes to BruteForceIndex; Phase 9.5 will
        plug in the factory + FaissHnswIndex.

        Raises any exception encountered during build, with the state
        machine rolled back to released.
        """
        with self._maintenance_lock:
            self._check_open()
            if self._load_state == "loaded":
                return
            self._load_state = "loading"
            try:
                for spec in self._index_specs.values():
                    if _field_dtype(self._schema, spec.field_name) == DataType.SPARSE_FLOAT_VECTOR:
                        self._validate_sparse_index_config(
                            spec.field_name, spec.index_type, spec.metric_type,
                            spec.build_params, spec.search_params,
                        )
                    for seg in self._segment_cache.values():
                        if seg.num_rows == 0:
                            continue
                        self._build_or_load_segment_index(seg, spec)
                self._load_state = "loaded"
            except Exception:
                self._load_state = "released"
                raise

    def release(self) -> None:
        """Drop all in-memory segment indexes; subsequent search() raises
        ``CollectionNotLoadedError`` until load() is called again.

        No-op if there's no IndexSpec (such collections never enter
        the released state — see Collection.__init__ for the rationale).
        """
        with self._bg_index_lock, self._maintenance_lock:
            for seg in self._segment_cache.values():
                seg.release_index()
            if not self._index_specs:
                return
            self._load_state = "released"

    @property
    def load_state(self) -> str:
        """Current load state: 'released' | 'loading' | 'loaded'.

        Mirrors Milvus's GetLoadState response. The Phase 10 gRPC
        adapter maps this directly to milvus.LoadState enum.
        """
        return self._load_state

    # ── statistics & introspection (Phase 9.1) ──────────────────

    @property
    def name(self) -> str:
        """Collection name (read-only)."""
        return self._name

    @property
    def schema(self) -> CollectionSchema:
        """Collection schema (read-only)."""
        return self._schema

    def alter_properties(
        self,
        properties: Optional[Dict[str, Any]] = None,
        delete_keys: Optional[List[str]] = None,
    ) -> None:
        """Update mutable collection properties.

        The schema structure remains immutable; only schema-level
        properties such as TIMESTAMPTZ timezone are updated.
        """
        import copy

        next_schema = copy.deepcopy(self._schema)
        next_props = dict(next_schema.properties)
        for key in delete_keys or []:
            next_props.pop(str(key), None)
        for key, value in (properties or {}).items():
            next_props[str(key)] = value
        next_schema.properties = next_props
        validate_schema(next_schema, default_properties=self._database_properties)

        self._schema.properties = dict(next_schema.properties)
        self._filter_cache.clear()

    @property
    def num_entities(self) -> int:
        """Approximate live row count across MemTable + segments.

        Walks pks + seqs only (no record materialization), then runs
        the same bitmap pipeline as search to dedup upserts and apply
        tombstones. O(N) where N is the total candidate row count.

        This is the value pymilvus's get_collection_stats reports as
        ``row_count``.
        """
        return self._num_entities(partition_names=None)

    def partition_num_entities(self, partition_name: str) -> int:
        """Approximate live row count for one partition."""
        if not self._manifest.has_partition(partition_name):
            raise PartitionNotFoundError(partition_name)
        return self._num_entities(partition_names=[partition_name])

    def _num_entities(self, partition_names: Optional[List[str]], *, snapshot=None) -> int:
        from milvus_lite.search.bitmap import build_valid_mask

        segments, delta, mt = snapshot if snapshot is not None else self._read_snapshot()
        pks, seqs, _, _, mask = assemble_candidates(
            segments=segments, memtable=mt, vector_field=None,
            partition_names=partition_names, include_sources=False,
        )
        mask = build_valid_mask(pks, seqs, delta, filter_mask=mask, memtable=mt)
        return int(mask.sum())

    def describe(self) -> dict:
        """Return a dict summarizing the Collection.

        Used by pymilvus's describe_collection mapping in Phase 10.
        Mirrors the shape Milvus returns: collection name + schema +
        partition list + row count + index info + load state.

        """
        return {
            "name": self._name,
            "schema": {
                "fields": [
                    {
                        "name": f.name,
                        "dtype": f.dtype.name,
                        "is_primary": f.is_primary,
                        "nullable": f.nullable,
                        "dim": f.dim,
                        "max_length": f.max_length,
                    }
                    for f in self._schema.fields
                ],
                "enable_dynamic_field": self._schema.enable_dynamic_field,
                "properties": dict(self._schema.properties),
            },
            "partitions": self.list_partitions(),
            "num_entities": self.num_entities,
            "load_state": self._load_state,
            "index_specs": {
                k: v.to_dict() for k, v in self.index_specs_snapshot().items()
            },
        }

    # ── orchestration ───────────────────────────────────────────

    def _apply(self, op: Operation) -> None:
        """Single write entry point.

        Dispatches Operation to WAL and MemTable. Storage layer methods
        take raw batches (no Operation knowledge), so the dispatch is
        explicit here.
        """
        if isinstance(op, InsertOp):
            self._wal.write_insert(op.batch)
            self._memtable.apply_insert(op.batch)
        else:  # DeleteOp
            self._wal.write_delete(op.batch)
            self._memtable.apply_delete(op.batch)

    def _should_flush(self) -> bool:
        return (
            self._memtable.estimated_memory_bytes >= MEMTABLE_MEMORY_LIMIT
            or self._recovered_wal_bytes + self._wal.size_bytes >= WAL_SIZE_LIMIT
        )

    def _trigger_flush(self) -> None:
        """Flush pipeline — synchronous up to data persistence, then
        compaction + index build are offloaded to the background worker.

        Synchronous (user thread blocks):
            1. Freeze MemTable + WAL and prepare replacements
            2. Write data/delta parquet files
            3. Atomic manifest commit
            4. Publish the rotation and refresh the segment cache
            5. Build index for newly flushed segments (fast, small segments)

        Asynchronous (background thread):
            6. Run compaction (can merge up to 200K rows, minutes of IO)
            7. Build index on merged segments (can be slow for HNSW_SQ)

        Insert throughput is bounded by the sync path only. The bg queue
        is single-threaded so compaction tasks serialize naturally.
        """
        # ── Step 1: freeze ──────────────────────────────────────
        frozen_memtable = self._memtable
        frozen_wal = self._wal
        new_wal_number = frozen_wal.number + 1

        new_memtable = MemTable(self._schema)
        wal_dir = os.path.join(self._data_dir, "wal")
        new_wal = WAL(
            wal_dir=wal_dir,
            wal_data_schema=self._wal_data_schema,
            wal_delta_schema=self._wal_delta_schema,
            wal_number=new_wal_number,
        )

        # ── Steps 2-4: sync execute_flush under the maintenance lock.
        # Only data persistence + cache swap happen here. Index building
        # (even for small newly-flushed segments) is deferred to the bg
        # worker so insert latency is bounded by parquet/manifest IO only.
        with self._maintenance_lock:
            version = self._manifest.version
            try:
                execute_flush(
                    frozen_memtable=frozen_memtable,
                    frozen_wal=frozen_wal,
                    data_dir=self._data_dir,
                    schema=self._schema,
                    manifest=self._manifest,
                    delta_index=self._delta_index,
                    new_wal_number=new_wal_number,
                )
            finally:
                # Keep pending writes in the same WAL until manifest replacement.
                # A later cleanup failure must not roll back a committed flush.
                if self._manifest.version != version and not self._manifest.needs_recovery:
                    try:
                        frozen_wal.close()
                    except Exception:
                        logger.exception("Failed to close committed WAL for %r", self._name)
                    self._memtable, self._wal = new_memtable, new_wal
                    self._recovered_wal_bytes = 0
                    self._refresh_segment_cache()

        # ── Steps 5-7: async compaction + index build
        self._schedule_bg_maintenance()

    def _schedule_bg_maintenance(self) -> None:
        """Submit compaction + post-compaction index build to bg worker.

        Single-threaded executor serializes tasks so compaction steps
        across partitions run in order. Exceptions are logged but not
        propagated to the user thread.
        """
        if self._bg_closed:
            return
        self._bg_executor.submit(self._bg_compact_and_index)

    def _wait_for_bg(self, timeout: Optional[float] = None) -> None:
        """Block until all pending background tasks complete.

        Intended for tests and for explicit drain points (e.g. before
        a manifest snapshot). Does not prevent new tasks from being
        scheduled after it returns.
        """
        # Submitting a no-op future and waiting on it forces serial
        # draining through the single-threaded executor.
        with self._write_lock:
            if self._bg_closed:
                return
            fut = self._bg_executor.submit(lambda: None)
        fut.result(timeout=timeout)

    def _bg_compact_and_index(self) -> None:
        """Background worker body. Serialized by the single-worker pool.

        Lock scope is tight: compaction (manifest mutation + cache swap)
        holds the lock, then releases it during the slow index-build
        step. This keeps concurrent user-thread flushes short-blocked
        even when HNSW/HNSW_SQ builds take minutes.
        """
        try:
            # Phase A: compaction (manifest + cache mutation) — under lock.
            with self._maintenance_lock:
                if self._manifest.needs_recovery:
                    return
                for partition in self._manifest.list_partitions():
                    self._compaction_mgr.maybe_compact(
                        partition, self._manifest, self._delta_index
                    )
                self._refresh_segment_cache()
                self._cleanup_orphan_index_files()

            # Phase B: index build — outside the lock. build_or_load_index
            # operates on an immutable Segment and writes a dedicated sidecar
            # file, so concurrent user-thread flushes are safe.
            import time as _time
            t0 = _time.monotonic()
            built = self._ensure_loaded_segments_indexed()
            if built > 0:
                logger.info(
                    "bg: built %d segment indexes in %.2fs",
                    built, _time.monotonic() - t0,
                )
        except Exception:
            logger.exception(
                "background compaction/index build failed; will retry "
                "on next flush"
            )

    def _ensure_loaded_segments_indexed(self) -> int:
        """Phase 9.4: post-flush / post-compaction index hook.

        For every segment in the cache that lacks an attached index,
        build/load it. No-op when:
            - Collection has no IndexSpec (nothing to build)
            - Collection is not in 'loaded' state (the user explicitly
              released, so we don't bring it back)
        Already-attached segments are skipped by build_or_load_index.

        Returns number of indexes built/loaded.
        """
        # Pin the specs and segments together, then build outside the lock.
        with self._maintenance_lock:
            if self._load_state != "loaded" or not self._index_specs:
                return 0
            specs = tuple(self._index_specs.values())
            segs = self._segments_snapshot()
        built = 0
        for spec in specs:
            for seg in segs:
                if seg.num_rows == 0:
                    continue
                has_index = (
                    spec.field_name in seg.scalar_indexes
                    if _is_scalar_index_spec(spec)
                    else spec.field_name in seg.indexes
                )
                if not has_index:
                    with self._bg_index_lock:
                        # release() may have cleared the indexes since the snapshot.
                        if self._load_state != "loaded":
                            return built
                        self._build_or_load_segment_index(seg, spec)
                        built += 1
        return built

    def _cleanup_orphan_index_files(self) -> None:
        """Delete index sidecars whose source segment is gone.

        Called from _trigger_flush after _refresh_segment_cache (which
        evicts compaction-removed segments). The cleanup compares the
        on-disk indexes/ directories against the manifest's data file
        list and removes any sidecar whose stem doesn't match a current
        data file.

        This is the architectural safety net for invariant §11
        (index 1:1 bound to data; lifecycles strictly aligned).
        """
        if not self._index_specs:
            return

        # File format: <data_stem>.<field>.<index_type>.idx/.sidx
        # Build {field → index_type_lower} so we can validate both parts.
        expected: Dict[str, str] = {
            spec.field_name: spec.index_type.lower()
            for spec in self._index_specs.values()
        }
        _snapshot_data_refs, _snapshot_delta_refs, snapshot_index_refs = snapshot_references(
            self._data_dir
        )
        for partition, data_files in self._manifest.get_all_data_files().items():
            pinned_indexes = snapshot_index_refs.get(partition, set())
            index_dir = self._index_dir(partition)
            if not os.path.exists(index_dir):
                continue
            valid_stems = {
                os.path.splitext(os.path.basename(df))[0] for df in data_files
            }
            for entry in os.listdir(index_dir):
                sidecar = parse_index_sidecar_name(entry)
                if sidecar is None:
                    continue
                rel = persisted_rel_path("indexes", entry)
                if rel in pinned_indexes:
                    continue
                if (
                    sidecar.source_stem not in valid_stems
                    or expected.get(sidecar.field_name) != sidecar.index_type
                ):
                    try:
                        os.remove(os.path.join(index_dir, entry))
                    except OSError:
                        pass

    def _segments_snapshot(self) -> Tuple["Segment", ...]:
        """Thread-safe snapshot of the segment cache values.

        ``dict.values()`` is a live view — iterating it while the bg
        worker mutates ``_segment_cache`` raises RuntimeError. Readers
        (search/query/get/num_entities) take a snapshot once so they
        aren't perturbed by concurrent compaction.

        Segment objects themselves are immutable w.r.t. their data
        (pks/seqs/vectors/table are frozen after load), so operating on
        an evicted Segment is still correct — just a slightly stale
        view of the dataset.
        """
        with self._maintenance_lock:
            return tuple(self._segment_cache.values())

    def _read_snapshot(self) -> Tuple[Tuple["Segment", ...], Any, MemTable]:
        """Pin the MemTable with its matching segments and tombstones.

        Compaction can replace segment files and then GC tombstones that
        are no longer needed by the new segment generation. Readers must
        not combine an old segment snapshot with a post-GC DeltaIndex,
        or deleted rows in the old segments can become visible again.
        """
        with self._maintenance_lock:
            return (
                tuple(self._segment_cache.values()),
                self._delta_index.frozen_copy(),
                self._memtable,
            )

    def _refresh_segment_cache(self) -> None:
        """Reconcile self._segment_cache with the manifest's data files.

        - Adds segments for any newly-written files.
        - Drops segments for files no longer referenced (e.g. after
          compaction in Phase 6).
        - Existing segments stay loaded (the underlying Parquet is
          immutable, so no need to reload).
        """
        current_keys: set = set()
        for partition, rels in self._manifest.get_all_data_files().items():
            for rel in rels:
                key = (partition, rel)
                current_keys.add(key)
                if key in self._segment_cache:
                    continue
                abs_path = os.path.join(
                    self._data_dir, "partitions", partition, rel
                )
                if not os.path.exists(abs_path):
                    # Should have been caught by recovery, but be defensive.
                    continue
                self._segment_cache[key] = Segment.load(
                    file_path=abs_path,
                    partition=partition,
                    pk_field=self._pk_name,
                    vector_field=self._vector_name,
                )

        # Evict segments for files that are no longer in the manifest.
        for key in list(self._segment_cache.keys()):
            if key not in current_keys:
                del self._segment_cache[key]

    # ── batch builders ──────────────────────────────────────────

    def _build_wal_data_batch(
        self,
        records: List[dict],
        partition_name: str,
        seqs: List[int],
    ) -> pa.RecordBatch:
        """Build a RecordBatch matching wal_data_schema.

        Splits dynamic fields into $meta if enable_dynamic_field is set.
        """
        n = len(records)
        cols: dict[str, list] = {
            "_seq": seqs,
            "_partition": [partition_name] * n,
        }

        for f in self._schema.fields:
            cols[f.name] = []

        meta_col: Optional[List[Optional[str]]] = None
        if self._schema.enable_dynamic_field:
            meta_col = []

        for r in records:
            schema_part, meta_json = separate_dynamic_fields(r, self._schema)
            for f in self._schema.fields:
                cols[f.name].append(schema_part.get(f.name))
            if meta_col is not None:
                meta_col.append(meta_json)

        if meta_col is not None:
            cols["$meta"] = meta_col

        # Serialize SPARSE_FLOAT_VECTOR columns: dict → packed bytes
        for f in self._schema.fields:
            if f.dtype == DataType.SPARSE_FLOAT_VECTOR:
                from milvus_lite.analyzer.sparse import sparse_to_bytes
                cols[f.name] = [
                    sparse_to_bytes(v) if isinstance(v, dict) else v
                    for v in cols[f.name]
                ]

        # Serialize JSON columns: dict/list → JSON string
        import json as _json
        for f in self._schema.fields:
            if f.dtype == DataType.JSON:
                cols[f.name] = [
                    _json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (dict, list)) else v
                    for v in cols[f.name]
                ]

        # Replace None with zero vectors for nullable FLOAT_VECTOR fields.
        # Arrow Parquet doesn't support null in FixedSizeList, so we store
        # zeros and rely on the null info being tracked at read time by
        # checking if the vector is all-zeros (or via valid_data on gRPC).
        for f in self._schema.fields:
            if f.dtype == DataType.FLOAT_VECTOR and f.nullable and f.dim:
                zero = [0.0] * f.dim
                cols[f.name] = [
                    v if v is not None else zero
                    for v in cols[f.name]
                ]

        return pa.RecordBatch.from_pydict(cols, schema=self._wal_data_schema)

    def _build_wal_delta_batch(
        self,
        pks: List[Any],
        partition_name: str,
        seq: int,
    ) -> pa.RecordBatch:
        """Build a wal_delta RecordBatch for a delete operation.

        All rows share the same _seq and _partition (architectural
        invariant: batch delete is one logical event).
        """
        return pa.RecordBatch.from_pydict(
            {
                self._pk_name: pks,
                "_seq": [seq] * len(pks),
                "_partition": [partition_name] * len(pks),
            },
            schema=self._wal_delta_schema,
        )

    # ── lifecycle ───────────────────────────────────────────────

    def _check_open(self) -> None:
        if self._bg_closed:
            raise RuntimeError(f"Collection {self._name!r} is closed")
        self._manifest.check_writable()

    def close(self) -> None:
        """Flush any pending state and shut down the WAL.

        Runs a final flush if the MemTable has data, waits for any
        in-flight background compaction/index tasks, then shuts down
        the background executor.
        """
        # Invalidate this writer even on flush failure, and join the worker
        # outside the write lock without shutting it down if interrupted first.
        should_shutdown = False
        try:
            with self._write_lock:
                if self._bg_closed:
                    should_shutdown = True
                    return
                # Flush can replace the active WAL before the manifest commits.
                pending_wal = self._wal
                try:
                    if self._manifest.needs_recovery:
                        pending_wal.close()
                        return
                    self.flush()
                    self._wal.close_and_delete()
                except BaseException:
                    try:
                        pending_wal.close()
                    except Exception:
                        logger.exception("Failed to close pending WAL for %r", self._name)
                    raise
                finally:
                    # Synchronize invalidation with in-flight manifest updates.
                    with self._maintenance_lock:
                        self._bg_closed = True
                    should_shutdown = True
        finally:
            if should_shutdown:
                self._bg_executor.shutdown(wait=True)

    # ── introspection ───────────────────────────────────────────

    @property
    def data_dir(self) -> str:
        return self._data_dir

    @property
    def pk_field(self) -> str:
        return self._pk_name

    def count(self) -> int:
        """Number of live records in the MemTable.

        NOTE: this is the in-memory count only. Phase 4 will add a
        full collection count that includes flushed Parquet files.
        """
        return self._memtable.size()


# ── Module-level helpers ──────────────────────────────────────────────

def _apply_group_by(
    results: List[List[dict]],
    group_by_field: str,
    limit: int,
    group_size: int,
    strict_group_size: bool,
) -> List[List[dict]]:
    """Post-process search results to group by a scalar field.

    For each query:
    1. Iterate hits in distance order (already sorted).
    2. Group by group_by_field value.
    3. Each group keeps up to group_size hits.
    4. If strict_group_size, discard groups with < group_size hits.
    5. Take the first `limit` groups.
    6. Flatten groups back into a single list (groups ordered by their
       best hit's distance).

    Returns results in the same format as input but filtered/reordered.
    Each hit gets an extra key ``_group_by_value`` for the gRPC layer
    to build the group_by_field_value FieldData.
    """
    out: List[List[dict]] = []

    for query_hits in results:
        # group_key → list of hits (in distance order)
        groups: dict = {}
        group_order: list = []  # track first-seen order (= best distance)

        for hit in query_hits:
            gval = hit.get("entity", {}).get(group_by_field)
            if gval is None:
                # Try top-level (some code paths put fields at top level)
                gval = hit.get(group_by_field)

            if gval not in groups:
                groups[gval] = []
                group_order.append(gval)

            if len(groups[gval]) < group_size:
                # Attach group value to hit for gRPC layer
                hit_copy = dict(hit)
                hit_copy["_group_by_value"] = gval
                groups[gval].append(hit_copy)

        # Filter by strict_group_size
        if strict_group_size:
            group_order = [g for g in group_order if len(groups[g]) == group_size]

        # Take first `limit` groups, flatten
        selected_groups = group_order[:limit]
        flattened: list = []
        for gval in selected_groups:
            flattened.extend(groups[gval])

        out.append(flattened)

    return out


def _apply_range_filter(
    results: List[List[dict]],
    radius: Optional[float],
    range_filter: Optional[float],
    limit: int,
    metric_type: str = "COSINE",
) -> List[List[dict]]:
    """Filter search results by distance range.

    Milvus range search semantics:
        L2: range_filter <= distance < radius
        IP/COSINE: radius < score <= range_filter

    Either bound can be None (no bound on that side).
    After filtering, truncates to *limit* hits per query.
    """
    metric = metric_type.upper()
    out: List[List[dict]] = []
    for query_hits in results:
        filtered = []
        for hit in query_hits:
            d = _internal_distance_to_milvus_distance(hit["distance"], metric)
            if metric in {"IP", "COSINE"}:
                if radius is not None and not (d > radius):
                    continue
                if range_filter is not None and not (d <= range_filter):
                    continue
            else:
                if radius is not None and not (d < radius):
                    continue
                if range_filter is not None and not (d >= range_filter):
                    continue
            filtered.append(hit)
        out.append(filtered[:limit])
    return out


def _convert_hits_to_milvus_distances(
    results: List[List[dict]],
    metric_type: str,
) -> None:
    """Convert internal search distances to Milvus public score semantics."""
    metric = metric_type.upper()

    for hits in results:
        for hit in hits:
            hit["distance"] = _internal_distance_to_milvus_distance(
                hit["distance"], metric,
            )


def _internal_distance_to_milvus_distance(distance: float, metric_type: str) -> float:
    """Map the engine's smaller-is-better distance to Milvus public semantics."""
    if metric_type == "COSINE":
        return 1.0 - distance
    if metric_type == "IP":
        return -distance
    if metric_type == "L2":
        return distance * distance
    return distance
