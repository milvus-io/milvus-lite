"""Phase 9.1.1 — Collection partition CRUD tests.

Validates Collection.create_partition / drop_partition / list_partitions /
has_partition. Manifest already implements the partition CRUD primitives;
this layer wraps them with on-disk directory management and pre-flush
behavior.
"""

import os

import pytest

from milvus_lite.engine.collection import Collection
from milvus_lite.exceptions import (
    DefaultPartitionError,
    PartitionAlreadyExistsError,
    PartitionNotFoundError,
)
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema


@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=4),
        FieldSchema(name="score", dtype=DataType.FLOAT),
    ])


@pytest.fixture
def col(tmp_path, schema):
    c = Collection("test", str(tmp_path / "data"), schema)
    yield c
    c.close()


# ---------------------------------------------------------------------------
# list / has — fresh state
# ---------------------------------------------------------------------------

def test_fresh_collection_has_only_default(col):
    assert col.list_partitions() == ["_default"]
    assert col.has_partition("_default") is True
    assert col.has_partition("nope") is False


# ---------------------------------------------------------------------------
# create_partition
# ---------------------------------------------------------------------------

def test_create_partition_basic(col):
    col.create_partition("p1")
    assert col.has_partition("p1") is True
    assert "p1" in col.list_partitions()
    # list_partitions returns sorted, so the new one should be in there.
    assert col.list_partitions() == sorted(["_default", "p1"])


def test_create_partition_creates_dir_on_disk(tmp_path, schema):
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("zone_a")
    expected = tmp_path / "data" / "partitions" / "zone_a"
    assert expected.exists() and expected.is_dir()
    c.close()


def test_create_partition_persists_across_restart(tmp_path, schema):
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    c.create_partition("p2")
    c.close()

    c2 = Collection("test", str(tmp_path / "data"), schema)
    try:
        assert sorted(c2.list_partitions()) == ["_default", "p1", "p2"]
    finally:
        c2.close()


def test_create_partition_duplicate_raises(col):
    col.create_partition("p1")
    with pytest.raises(PartitionAlreadyExistsError):
        col.create_partition("p1")


def test_create_partition_duplicate_default_raises(col):
    with pytest.raises(PartitionAlreadyExistsError):
        col.create_partition("_default")


# ---------------------------------------------------------------------------
# drop_partition
# ---------------------------------------------------------------------------

def test_drop_partition_basic(col):
    col.create_partition("p1")
    col.drop_partition("p1")
    assert col.has_partition("p1") is False
    assert "p1" not in col.list_partitions()


def test_drop_partition_removes_dir_on_disk(tmp_path, schema):
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    partition_dir = tmp_path / "data" / "partitions" / "p1"
    assert partition_dir.exists()
    c.drop_partition("p1")
    assert not partition_dir.exists()
    c.close()


def test_drop_default_partition_raises(col):
    with pytest.raises(DefaultPartitionError):
        col.drop_partition("_default")


def test_drop_nonexistent_partition_raises(col):
    with pytest.raises(PartitionNotFoundError):
        col.drop_partition("ghost")


def test_drop_partition_persists_across_restart(tmp_path, schema):
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    c.create_partition("p2")
    c.drop_partition("p1")
    c.close()

    c2 = Collection("test", str(tmp_path / "data"), schema)
    try:
        assert sorted(c2.list_partitions()) == ["_default", "p2"]
    finally:
        c2.close()


def test_drop_partition_with_data(tmp_path, schema):
    """Drop a partition that has flushed data files. The data files +
    partition dir should disappear; segment cache should drop them."""
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    c.insert(
        [{"id": f"x{i}", "vec": [0.1, 0.2, 0.3, 0.4], "score": 0.5}
         for i in range(5)],
        partition_name="p1",
    )
    c.flush()

    # Sanity: there is at least one segment in p1.
    p1_segments = [k for k in c._segment_cache if k[0] == "p1"]
    assert len(p1_segments) >= 1

    c.drop_partition("p1")

    # Segments for p1 should be evicted from the cache.
    p1_segments_after = [k for k in c._segment_cache if k[0] == "p1"]
    assert p1_segments_after == []

    partition_dir = tmp_path / "data" / "partitions" / "p1"
    assert not partition_dir.exists()

    c.close()


@pytest.mark.parametrize("delete_latest", [False, True])
def test_drop_partition_versions_stay_hidden_after_reopen(tmp_path, schema, delete_latest):
    path = str(tmp_path / "data")
    c = Collection("test", path, schema)
    try:
        c.create_partition("p1")
        old = {"id": "moved", "vec": [1, 0, 0, 0], "score": 1.0}
        c.insert([old, dict(old, id="unchanged")])
        c.flush()
        c.upsert([dict(old, score=2.0)], partition_name="p1")
        if delete_latest:
            c.flush()
            c.delete(["moved"], partition_name="p1")
        c.drop_partition("p1")
        assert c.get(["moved"]) == []
        assert c.num_entities == 1
    finally:
        c.close()

    c = Collection("test", path, schema)
    try:
        assert c.get(["moved"]) == []
        assert [r["id"] for r in c.query(None)] == ["unchanged"]
        c.insert([dict(old, score=3.0)])
        assert c.get(["moved"])[0]["score"] == 3.0
    finally:
        c.close()


def test_drop_partition_versions_keep_newer_survivor(col):
    col.create_partition("p1")
    old = {"id": "moved", "vec": [1, 0, 0, 0], "score": 1.0}
    col.insert([old], partition_name="p1")
    col.flush()
    col.upsert([dict(old, score=2.0)])
    col.drop_partition("p1")
    assert col.get(["moved"])[0]["score"] == 2.0
    assert col._manifest.get_delta_files("_default") == []


@pytest.mark.parametrize("published", [False, True])
def test_drop_partition_versions_save_error(col, monkeypatch, published):
    col.create_partition("p1")
    old = {"id": "moved", "vec": [1, 0, 0, 0], "score": 1.0}
    col.insert([old])
    col.flush()
    col.upsert([dict(old, score=2.0)], partition_name="p1")
    col.flush()
    seq = col._manifest.current_seq
    save = col._manifest.save

    def fail():
        if published:
            save()
        raise OSError("save failed")

    with monkeypatch.context() as m:
        m.setattr(col._manifest, "save", fail)
        with pytest.raises(OSError, match="save failed"):
            col.drop_partition("p1")
    if published:
        assert not col.has_partition("p1")
        assert col.get(["moved"]) == []
        return
    assert col.has_partition("p1")
    assert col._manifest.current_seq == seq
    assert col._manifest.get_delta_files("_default") == []
    assert col.get(["moved"])[0]["score"] == 2.0
    col.drop_partition("p1")
    assert col.get(["moved"]) == []


def test_drop_partition_with_pending_memtable_flushes_first(tmp_path, schema):
    """If the memtable has rows targeting an OTHER partition when we
    drop p1, we should not lose them. The drop should auto-flush first."""
    c = Collection("test", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    c.create_partition("p2")
    c.insert(
        [{"id": "a", "vec": [1.0, 2.0, 3.0, 4.0], "score": 1.0}],
        partition_name="p2",
    )
    # No flush — there is a pending row in the memtable for p2.
    assert c._memtable.size() > 0

    c.drop_partition("p1")
    # Memtable should be empty (auto-flushed).
    assert c._memtable.size() == 0
    # The p2 row should still be retrievable after the flush.
    rec = c.get(["a"])
    assert len(rec) == 1
    assert rec[0]["id"] == "a"
    c.close()


@pytest.mark.parametrize("flushed", [False, True])
def test_moved_key_is_hidden_from_previous_partition(col, flushed):
    col.create_partition("east")
    col.insert([
        {"id": "a", "vec": [1, 0, 0, 0], "score": 1},
        {"id": "b", "vec": [0, 1, 0, 0], "score": 2},
    ])
    col.flush()
    col.upsert([{"id": "a", "score": 3}], partition_name="east")
    if flushed:
        col.flush()

    original = ["_default"]
    assert col.get(["a"], partition_names=["east"])[0]["score"] == 3
    # The old version matches the predicate. Exclude it before pagination.
    result = {
        "get": col.get(["a", "b"], partition_names=original),
        "query": col.query("score < 3", partition_names=original),
        "ordered": col.query(None, partition_names=original, limit=1, order_by_pk=True),
    }
    assert {k: [r["id"] for r in rows] for k, rows in result.items()} == {
        "get": ["b"], "query": ["b"], "ordered": ["b"],
    }
    assert col.partition_num_entities("_default") == 1

    col.upsert([{"id": "a", "score": 4}])
    assert col.get(["a"], partition_names=original)[0]["score"] == 4
    assert col.query(None, partition_names=["east"]) == []


def test_moved_key_check_uses_one_memtable_snapshot(col, monkeypatch):
    col.create_partition("east")
    col.insert([{"id": "a", "vec": [1, 0, 0, 0], "score": 1}], partition_name="east")
    snapshot = col._memtable.to_search_snapshot

    def replace_after_read(*args, **kwargs):
        captured = snapshot(*args, **kwargs)
        col.upsert([{"id": "a", "score": 2}], partition_name="east")
        return captured

    monkeypatch.setattr(col._memtable, "to_search_snapshot", replace_after_read)
    # A second read of PK versions would discard the row just captured.
    rows = col.query(None, partition_names=["east"])
    assert [(row["id"], row["score"]) for row in rows] == [("a", 1)]
