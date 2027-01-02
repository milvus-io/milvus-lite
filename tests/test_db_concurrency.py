"""DB registry serialization and durable metadata failure regression tests."""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from milvus_lite.db import MilvusLite, Collection
from milvus_lite.exceptions import CollectionAlreadyExistsError, CollectionNotFoundError
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema


@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=4),
    ])


def race(action, count=8):
    barrier = threading.Barrier(count)
    def run(i):
        barrier.wait(timeout=10)
        return action(i)
    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(run, range(count)))


def test_cold_open(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
    with MilvusLite(str(tmp_path)) as db:
        original = Collection.__init__
        calls = []
        def init(self, *args, **kwargs):
            calls.append(1)
            original(self, *args, **kwargs)
        with patch.object(Collection, "__init__", init):
            results = race(lambda _: db.get_collection("docs"))
        assert len({id(c) for c in results}) == 1
        assert len(calls) == 1


def test_duplicate_create(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        def create(_):
            try:
                return db.create_collection("dup", schema)
            except CollectionAlreadyExistsError:
                return None
        assert sum(c is not None for c in race(create)) == 1


def test_database_isolation(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        def work(i):
            name = ["default", "tenant_a", "tenant_b"][i]
            if i:
                db.create_database(name)
            db.create_collection("docs", schema, database_name=name)
            assert db.list_collections(name) == ["docs"]
            db.get_collection("docs", database_name=name)
            db.drop_collection("docs", database_name=name)
            if i:
                db.drop_database(name)
        race(work, 3)
        assert db.list_databases() == ["default"]


def test_lifecycle(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        def work(i):
            for _ in range(4):
                try:
                    [lambda: db.create_collection("docs", schema),
                     lambda: db.get_collection("docs"),
                     lambda: db.rename_collection("docs", "renamed"),
                     lambda: db.rename_collection("renamed", "docs"),
                     lambda: db.truncate_collection("docs"),
                     lambda: db.drop_collection("docs")][i % 6]()
                except (CollectionAlreadyExistsError, CollectionNotFoundError):
                    pass
        race(work, 12)
        db.drop_collection("docs")
        db.drop_collection("renamed")
    with MilvusLite(str(tmp_path)) as db:
        assert db.list_collections() == []


def test_alias_updates(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
        db.create_collection("other", schema)
        def work(i):
            alias = f"a{i}"
            db.create_alias("docs", alias)
            db.alter_alias("other", alias)
            assert db.get_collection(alias) is db.get_collection("other")
            db.resolve_collection_name(alias)
            db.list_aliases()
            db.alter_database_properties(properties={alias: i})
            db.drop_alias(alias)
        race(work)
        assert db.list_aliases() == []
        assert len(db.describe_database()["properties"]) == 8
        assert json.loads((tmp_path / "aliases.json").read_text()) == {}


@pytest.mark.parametrize(("operation", "args"), [
    ("create_alias", ("docs", "new")),
    ("alter_alias", ("other", "alias")),
    ("drop_alias", ("alias",)),
    ("rename_collection", ("docs", "renamed")),
    ("drop_collection", ("docs",)),
])
def test_alias_failure(tmp_path, schema, operation, args):
    replace = os.replace

    def fail_alias_write(src, dst):
        if os.path.basename(dst) == "aliases.json":
            raise OSError("injected")
        return replace(src, dst)

    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
        db.create_collection("other", schema)
        db.create_alias("docs", "alias")
        before = (tmp_path / "aliases.json").read_text()
        with patch("milvus_lite.db.os.replace", fail_alias_write):
            with pytest.raises(OSError, match="injected"):
                getattr(db, operation)(*args)
        assert db.list_collections() == ["docs", "other"]
        schema_file = tmp_path / "collections" / "docs" / "schema.json"
        assert json.loads(schema_file.read_text())["collection_name"] == "docs"
        assert db.list_aliases() == ["alias"]
        assert db.resolve_collection_name("alias") == "docs"
        assert (tmp_path / "aliases.json").read_text() == before
        assert not (tmp_path / "aliases.json.tmp").exists()
    with MilvusLite(str(tmp_path)) as db:
        assert db.get_collection("alias") is db.get_collection("docs")


def test_interrupted_rollback_cannot_rebind_alias(tmp_path, schema):
    (tmp_path / "aliases.json").write_text('{"current": "docs"}')
    with MilvusLite(str(tmp_path)) as db:
        with pytest.raises(CollectionAlreadyExistsError):
            db.create_collection("docs", schema)
        db.drop_alias("current")
        db.create_collection("docs", schema)


@pytest.mark.parametrize(("operation", "args"), [
    ("rename_collection", ("docs", "renamed")),
    ("drop_collection", ("docs",)),
    ("truncate_collection", ("docs",)),
])
def test_failed_close_retires_old_writer_before_reopen(tmp_path, schema, operation, args):
    with MilvusLite(str(tmp_path)) as db:
        old = db.create_collection("docs", schema)
        old.insert([{"id": 0, "vec": [0, 1, 0, 0]}])
        old.flush()
        old.create_index("vec", {"index_type": "FLAT", "metric_type": "L2"})
        old.release()
        with patch.object(old._wal, "close_and_delete", side_effect=OSError("WAL")):
            with pytest.raises(OSError, match="WAL"):
                getattr(db, operation)(*args)
        with pytest.raises(RuntimeError, match="shutdown"):
            old._bg_executor.submit(lambda: None)
        current = db.get_collection("docs")
        current.drop_index("vec")
        # A delayed load must not recreate the discarded index file.
        with pytest.raises(RuntimeError, match="closed"):
            old.load()
        assert not list(tmp_path.rglob("*.vec.flat.idx"))
        current.insert([{"id": 1, "vec": [1, 0, 0, 0]}])
        current.flush()
        # A request holding the old handle must not overwrite the new manifest.
        with pytest.raises(RuntimeError, match="closed"):
            old.create_index("vec", {"index_type": "FLAT", "metric_type": "L2"})
        with pytest.raises(RuntimeError, match="closed"):
            old.drop_index("vec")
    with MilvusLite(str(tmp_path)) as db:
        assert db.get_collection("docs").get([1])[0]["id"] == 1


@pytest.mark.parametrize("failure", ["rotation", "manifest", "unlink"])
def test_failed_close_recovers_wal_once(tmp_path, schema, failure):
    with MilvusLite(str(tmp_path)) as db:
        old = db.create_collection("docs", schema)
        old.insert([{"id": 0, "vec": [1, 0, 0, 0]}])
        old.flush()
        old._wait_for_bg()
        old.insert([{"id": 1, "vec": [0, 1, 0, 0]}])
        old.delete(pks=[0])
        sinks = old._wal._data_sink, old._wal._delta_sink

        error = OSError("injected")
        if failure == "rotation":
            fault = patch("milvus_lite.engine.collection.WAL", side_effect=error)
        elif failure == "manifest":
            fault = patch.object(old._manifest, "save", side_effect=error)
        else:
            fault = patch("os.remove", side_effect=error)
        with fault, pytest.raises(OSError, match="injected"):
            db.rename_collection("docs", "renamed")

        assert all(sink.closed for sink in sinks)
        files = list(tmp_path.rglob("wal_*.arrow"))
        assert len(files) == 2
        expected_bytes = 0 if failure == "unlink" else sum(f.stat().st_size for f in files)
        current = db.get_collection("docs")
        assert current.num_entities == 1
        assert current._recovered_wal_bytes == expected_bytes
        current.insert([{"id": 2, "vec": [0, 0, 1, 0]}])
        current.flush()

    with MilvusLite(str(tmp_path)) as db:
        col = db.get_collection("docs")
        assert sorted(r["id"] for r in col.query("id >= 0")) == [1, 2]
        hits = col.search([[1, 0, 0, 0]], top_k=10, metric_type="L2")
        assert sorted(hit["id"] for hit in hits[0]) == [1, 2]


@pytest.mark.parametrize("operation", ["insert", "delete", "manifest"])
def test_failed_flush_is_included_in_next_checkpoint(tmp_path, schema, operation):
    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.insert([{"id": 1, "vec": [1, 0, 0, 0]}])
        if operation == "delete":
            col.flush()
            col.delete(pks=[1])
        col._wait_for_bg()

        target = {
            "insert": "milvus_lite.engine.flush.write_data_file",
            "delete": "milvus_lite.engine.flush.write_delta_file",
            "manifest": "milvus_lite.storage.manifest.Manifest.save",
        }[operation]
        with patch(target, side_effect=OSError("write failed")):
            with pytest.raises(OSError, match="write failed"):
                col.flush()

        col.insert([{"id": 2, "vec": [0, 1, 0, 0]}])
        # Leave the WAL on disk after the retry commits its manifest.
        with patch("os.remove", side_effect=PermissionError("unlink failed")):
            with pytest.raises(PermissionError, match="unlink failed"):
                db.rename_collection("docs", "renamed")

    with MilvusLite(str(tmp_path)) as db:
        col = db.get_collection("docs")
        expected = [2] if operation == "delete" else [1, 2]
        assert sorted(r["id"] for r in col.query("id >= 0")) == expected


@pytest.mark.parametrize("fault", ["append", "save", "replaced", "unknown", "delta"])
def test_flush_interruption_preserves_checkpoint(tmp_path, schema, fault):
    def row(pk):
        return {"id": pk, "vec": [1, 0, 0, 0]}

    def interrupt_after(fn):
        def interrupted(*args):
            fn(*args)
            raise KeyboardInterrupt()

        return interrupted

    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.insert([row(0), row(1)])
        col.flush()
        col.delete(pks=[0])
        col.flush()
        col._wait_for_bg()
        col.insert([row(2)])
        col.delete(pks=[1])

        manifest = col._manifest
        if fault == "append":
            failure = patch.object(manifest, "add_data_file", interrupt_after(manifest.add_data_file))
        elif fault == "save":
            failure = patch.object(manifest, "save", side_effect=KeyboardInterrupt)
        elif fault == "delta":
            failure = patch.object(col._delta_index, "add_table", side_effect=KeyboardInterrupt)
        else:
            failure = patch("os.replace", interrupt_after(os.replace))

        # Rollback must work even if historical files cannot be read.
        with (
            patch.object(type(manifest), "load", side_effect=AssertionError("reloaded manifest")),
            patch("milvus_lite.storage.delta_index.read_delta_file", side_effect=AssertionError("reread delta")),
            failure,
            pytest.raises(KeyboardInterrupt),
        ):
            if fault == "unknown":
                with patch("json.load", side_effect=OSError("unavailable")):
                    col.flush()
            else:
                col.flush()

        assert col.num_entities == 1
        if fault in ("unknown", "delta"):
            with pytest.raises(RuntimeError, match="reopen"):
                col.insert([row(3)])
            expected = [2]
        else:
            col.insert([row(3)])
            col.flush()
            expected = [2, 3]

    with MilvusLite(str(tmp_path)) as db:
        col = db.get_collection("docs")
        assert sorted(r["id"] for r in col.query("id >= 0")) == expected


def test_fsync_dir_failure_closes_committed_wal(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.insert([{"id": 1, "vec": [1, 0, 0, 0]}])
        frozen_wal = col._wal
        with patch("milvus_lite.storage.manifest.fsync_directory", side_effect=OSError("fsync failed")):
            with pytest.raises(OSError, match="fsync failed"):
                col.flush()
        assert col._wal is not frozen_wal
        assert frozen_wal._data_sink is None and frozen_wal._delta_sink is None
        col.insert([{"id": 2, "vec": [1, 0, 0, 0]}])
        col.flush()
    with MilvusLite(str(tmp_path)) as db:
        col = db.get_collection("docs")
        assert sorted(r["id"] for r in col.query("id >= 0")) == [1, 2]


def test_interrupted_close_before_write_lock_preserves_cached_collection(tmp_path, schema):
    class InterruptingLock:
        def __enter__(self):
            raise KeyboardInterrupt()

        def __exit__(self, *args):
            return False

    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.insert([{"id": 1, "vec": [1, 0, 0, 0]}])
        col.flush()
        real_lock = col._write_lock
        col._write_lock = InterruptingLock()
        try:
            with pytest.raises(KeyboardInterrupt):
                db.rename_collection("docs", "docs2")
        finally:
            col._write_lock = real_lock
        assert db.get_collection("docs") is col
        col.insert([{"id": 2, "vec": [1, 0, 0, 0]}])
        col.flush()
    with MilvusLite(str(tmp_path)) as db:
        col = db.get_collection("docs")
        assert sorted(r["id"] for r in col.query("id >= 0")) == [1, 2]


def test_committed_drop_retries_cleanup_on_reopen(tmp_path, schema):
    staging = tmp_path / ".database-staging"
    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
        db.create_alias("docs", "current")
        with patch("shutil.rmtree", side_effect=PermissionError("busy")):
            db.drop_collection("docs")
        assert not db.has_collection("docs") and not db.list_aliases()
        assert any(staging.iterdir())
    with MilvusLite(str(tmp_path)) as db:
        assert not any(staging.iterdir())
        assert not db.list_collections() and not db.list_aliases()


def test_snapshot_does_not_block_catalog_reads(tmp_path, schema):
    waiting, resume = threading.Event(), threading.Event()

    def pause():
        waiting.set()
        assert resume.wait(timeout=10)

    with MilvusLite(str(tmp_path)) as db, ThreadPoolExecutor(2) as pool:
        docs = db.create_collection("docs", schema)
        other = db.create_collection("other", schema)
        with patch.object(docs, "_wait_for_bg", pause):
            snapshot = pool.submit(db.create_snapshot, "docs", "s")
            try:
                assert waiting.wait(timeout=5)
                assert pool.submit(db.get_collection, "other").result(timeout=5) is other
                assert pool.submit(db.list_collections).result(timeout=5) == ["docs", "other"]
                assert pool.submit(db.get_collection, "docs").result(timeout=5) is docs
                assert pool.submit(db.has_collection, "docs").result(timeout=5)
            finally:
                resume.set()
            snapshot.result(timeout=5)


def test_alias_write_does_not_block_unrelated_reads(tmp_path, schema):
    writing, resume = threading.Event(), threading.Event()
    replace = os.replace

    def pause(src, dst):
        if os.path.basename(dst) == "aliases.json":
            writing.set()
            assert resume.wait(timeout=10)
        return replace(src, dst)

    with MilvusLite(str(tmp_path)) as db, ThreadPoolExecutor(2) as pool:
        db.create_collection("docs", schema)
        db.create_collection("unrelated", schema)
        db.create_database("other")
        other = db.create_collection("docs", schema, database_name="other")
        with patch("os.replace", pause):
            update = pool.submit(db.create_alias, "docs", "current")
            try:
                assert writing.wait(timeout=5)
                assert pool.submit(db.get_collection, "docs", "other").result(timeout=5) is other
                assert pool.submit(db.has_collection, "unrelated").result(timeout=5)
            finally:
                resume.set()
            update.result(timeout=5)


def test_close_race(tmp_path, schema):
    db = MilvusLite(str(tmp_path))
    db.create_collection("docs", schema)
    def work(i):
        try:
            if i == 0:
                db.close()
            elif i % 3 == 0:
                db.create_collection(f"new{i}", schema)
            elif i % 3 == 1:
                db.get_collection("docs")
            else:
                db.list_collections()
        except RuntimeError as error:
            assert str(error) == "MilvusLite is closed"
    race(work)
    assert db.closed
    for action in [lambda: db.get_collection("docs"), db.list_collections,
                   lambda: db.create_collection("new", schema)]:
        with pytest.raises(RuntimeError, match="MilvusLite is closed"):
            action()
    with MilvusLite(str(tmp_path)):
        pass


def test_close_error(tmp_path, schema):
    db = MilvusLite(str(tmp_path))
    first = db.create_collection("first", schema)
    other = db.create_collection("other", schema)
    original = first.close
    def fail():
        original()
        raise KeyboardInterrupt("injected")
    with patch.object(first, "close", fail), patch.object(other, "close", wraps=other.close) as close:
        with pytest.raises(KeyboardInterrupt, match="injected"):
            db.close()
        close.assert_called_once()
    assert db.closed
    assert not db._collections
    db.close()
    with MilvusLite(str(tmp_path)):
        pass


def test_snapshots(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
        def work(i):
            if i == 0:
                db.drop_collection("docs")
                return
            try:
                db.get_collection("docs")
                db.create_snapshot("docs", f"s{i}")
                db.list_snapshots("docs")
                db.restore_snapshot("docs", f"s{i}", f"copy{i}")
                db.drop_snapshot("docs", f"s{i}")
            except CollectionNotFoundError:
                pass
        race(work)
    with MilvusLite(str(tmp_path)) as db:
        for name in db.list_collections():
            db.get_collection(name)


def test_schema_save_failure_cleanup(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        with patch("milvus_lite.db.save_schema", side_effect=OSError("injected")):
            with pytest.raises(OSError):
                db.create_collection("docs", schema, properties={"x": 1})
        assert not (tmp_path / "collections" / "docs").exists()
        assert schema.properties == {}


@pytest.mark.parametrize("failure", ["schema", "manifest", "install"])
def test_failed_truncate_preserves_rows_and_snapshot(tmp_path, schema, failure):
    rename = os.rename
    live = tmp_path / "collections" / "docs"

    def fail_install(src, dst):
        if os.fspath(dst) == str(live) and os.path.basename(src) == "new":
            raise OSError("injected")
        rename(src, dst)

    failures = {
        "schema": patch("milvus_lite.db.save_schema", side_effect=OSError("injected")),
        "manifest": patch("milvus_lite.db.Manifest.save", side_effect=OSError("injected")),
        "install": patch("os.rename", fail_install),
    }
    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.insert([{"id": 1, "vec": [1, 0, 0, 0]}])
        db.create_snapshot("docs", "before")
        db.create_alias("docs", "current")
        with failures[failure], pytest.raises(OSError, match="injected"):
            db.truncate_collection("current")
        assert db.get_collection("current").num_entities == 1

    with MilvusLite(str(tmp_path)) as db:
        assert db.get_collection("current").query(None, output_fields=["id"]) == [{"id": 1}]
        db.restore_snapshot("docs", "before", "copy")
        assert db.get_collection("copy").num_entities == 1
        db.truncate_collection("current")
        assert db.get_collection("docs").num_entities == 0
        assert not db.list_snapshots("docs")
        assert not any((tmp_path / ".database-staging").iterdir())


def test_reopen_recovers_interrupted_truncate(tmp_path, schema):
    with MilvusLite(str(tmp_path)) as db:
        db.create_database("tenant")
        col = db.create_collection("docs", schema, database_name="tenant")
        col.insert([{"id": 1, "vec": [1, 0, 0, 0]}])

    # The process stopped between moving the original and installing the replacement.
    live = tmp_path / "databases" / "tenant" / "collections" / "docs"
    stage = tmp_path / ".database-staging" / "truncate-interrupted"
    (stage / "new").mkdir(parents=True)
    backup = stage / "old" / "tenant" / "docs"
    backup.parent.mkdir(parents=True)
    live.rename(backup)
    with patch("os.rename", side_effect=OSError("busy")):
        with pytest.raises(OSError, match="busy"):
            MilvusLite(str(tmp_path))
    assert backup.is_dir()
    with MilvusLite(str(tmp_path)) as db:
        assert db.get_collection("docs", database_name="tenant").num_entities == 1
        assert not stage.exists()


def test_truncate_preserves_index_specs(tmp_path, schema):
    expected_index = {
        "field_name": "vec",
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "build_params": {"M": 8, "efConstruction": 64},
        "search_params": {"ef": 32},
    }
    with MilvusLite(str(tmp_path)) as db:
        col = db.create_collection("docs", schema)
        col.create_index(
            "vec",
            {
                "index_type": "HNSW",
                "metric_type": "COSINE",
                "params": {"M": 8, "efConstruction": 64},
                "search_params": {"ef": 32},
            },
        )
        col.load()
        col.insert([{"id": 1, "vec": [1.0, 0.0, 0.0, 0.0]}])

        db.truncate_collection("docs")

        assert db.get_collection_stats("docs")["row_count"] == 0
        fresh = db.get_collection("docs")
        assert fresh.load_state == "loaded"
        assert fresh.get_index_info("vec") == expected_index

    with MilvusLite(str(tmp_path)) as db:
        reopened = db.get_collection("docs")
        assert reopened.get_index_info("vec") == expected_index
        assert db.get_collection_stats("docs")["row_count"] == 0
