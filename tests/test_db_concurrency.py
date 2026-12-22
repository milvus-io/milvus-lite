"""DB registry serialization and durable metadata failure regression tests."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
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


@pytest.mark.parametrize("operation", ["create", "alter", "drop"])
def test_alias_failure(tmp_path, schema, operation):
    with MilvusLite(str(tmp_path)) as db:
        db.create_collection("docs", schema)
        db.create_collection("other", schema)
        db.create_alias("docs", "alias")
        before = (tmp_path / "aliases.json").read_text()
        with patch("milvus_lite.db.os.replace", side_effect=OSError("injected")):
            with pytest.raises(OSError, match="injected"):
                if operation == "create":
                    db.create_alias("docs", "new")
                elif operation == "alter":
                    db.alter_alias("other", "alias")
                else:
                    db.drop_alias("alias")
        assert db.list_aliases() == ["alias"]
        assert db.resolve_collection_name("alias") == "docs"
        assert (tmp_path / "aliases.json").read_text() == before
        assert not (tmp_path / "aliases.json.tmp").exists()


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
