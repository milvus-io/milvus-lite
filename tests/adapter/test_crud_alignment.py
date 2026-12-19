"""CRUD alignment tests — gaps fixed between MilvusLite and pymilvus.

1. delete(filter=...) without load
2. query(output_fields=["count(*)"])
3. get(ids, output_fields=["field"])
4. search(round_decimal=N)
5. query(output_fields=["*"]) wildcard expansion
"""

import pytest

from pymilvus import DataType, MilvusClient, MilvusException


def _setup(client, name, n=10):
    schema = MilvusClient.create_schema()
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
    schema.add_field("tag", DataType.VARCHAR, max_length=64)
    schema.add_field("score", DataType.INT64)
    client.create_collection(name, schema=schema)
    client.insert(name, [
        {"id": i, "vec": [float(i), 0, 0, 0], "tag": f"t{i % 3}", "score": i * 10}
        for i in range(n)
    ])
    return name


def _load(client, name):
    idx = client.prepare_index_params()
    idx.add_index(field_name="vec", index_type="BRUTE_FORCE",
                  metric_type="COSINE", params={})
    client.create_index(name, idx)
    client.load_collection(name)


# ---------------------------------------------------------------------------
# 1. Delete by filter without load
# ---------------------------------------------------------------------------

def test_delete_by_filter_without_load(milvus_client):
    """delete(filter=...) should work without explicit load_collection."""
    _setup(milvus_client, "del_nol")
    # Do NOT call load_collection
    milvus_client.delete("del_nol", filter="score >= 50")

    # Now load and verify
    _load(milvus_client, "del_nol")
    rows = milvus_client.query("del_nol", filter="id >= 0",
                               output_fields=["id"], limit=100)
    ids = {r["id"] for r in rows}
    # ids 5-9 had score 50-90, should be deleted
    for i in range(5, 10):
        assert i not in ids
    # ids 0-4 should remain
    for i in range(5):
        assert i in ids
    milvus_client.drop_collection("del_nol")


@pytest.mark.parametrize("flushed", [False, True])
def test_delete_by_filter_respects_partition_name(milvus_client, flushed):
    """delete(filter=..., partition_name=...) only deletes matching rows in that partition."""
    name = f"del_part_flt_{int(flushed)}"
    _setup(milvus_client, name, n=0)
    milvus_client.create_partition(name, "p1")
    milvus_client.create_partition(name, "p2")
    milvus_client.insert(
        name,
        [
            {"id": 1, "vec": [1.0, 0, 0, 0], "tag": "dup", "score": 10},
            {"id": 2, "vec": [0, 1.0, 0, 0], "tag": "keep", "score": 20},
        ],
        partition_name="p1",
    )
    milvus_client.insert(
        name,
        [
            {"id": 3, "vec": [0, 0, 1.0, 0], "tag": "dup", "score": 30},
            {"id": 4, "vec": [0, 0, 0, 1.0], "tag": "dup", "score": 40},
        ],
        partition_name="p2",
    )
    if flushed:
        milvus_client.flush(name)

    res = milvus_client.delete(name, filter='tag == "dup"', partition_name="p1")
    deleted_count = res["delete_count"] if isinstance(res, dict) else len(res)
    assert deleted_count == 1

    _load(milvus_client, name)
    p1_ids = {
        r["id"]
        for r in milvus_client.query(
            name, filter="id >= 0", partition_names=["p1"], output_fields=["id"]
        )
    }
    p2_ids = {
        r["id"]
        for r in milvus_client.query(
            name, filter="id >= 0", partition_names=["p2"], output_fields=["id"]
        )
    }
    assert p1_ids == {2}
    assert p2_ids == {3, 4}
    milvus_client.drop_collection(name)


@pytest.mark.parametrize("flushed", [False, True])
def test_delete_by_ids_respects_partition_name(milvus_client, flushed):
    """delete(ids=..., partition_name=...) does not delete rows belonging to other partitions."""
    name = f"del_part_ids_{int(flushed)}"
    _setup(milvus_client, name, n=0)
    milvus_client.create_partition(name, "p1")
    milvus_client.create_partition(name, "p2")
    milvus_client.insert(
        name,
        [{"id": 1, "vec": [1.0, 0, 0, 0], "tag": "a", "score": 10}],
        partition_name="p1",
    )
    milvus_client.insert(
        name,
        [
            {"id": 2, "vec": [0, 1.0, 0, 0], "tag": "a", "score": 20},
            {"id": 3, "vec": [0, 0, 1.0, 0], "tag": "b", "score": 30},
        ],
        partition_name="p2",
    )
    if flushed:
        milvus_client.flush(name)

    res = milvus_client.delete(name, ids=[1, 2], partition_name="p1")
    deleted_count = res["delete_count"] if isinstance(res, dict) else len(res)
    assert deleted_count == 1

    _load(milvus_client, name)
    p1_ids = {
        r["id"]
        for r in milvus_client.query(
            name, filter="id >= 0", partition_names=["p1"], output_fields=["id"]
        )
    }
    p2_ids = {
        r["id"]
        for r in milvus_client.query(
            name, filter="id >= 0", partition_names=["p2"], output_fields=["id"]
        )
    }
    assert p1_ids == set()
    assert p2_ids == {2, 3}
    milvus_client.drop_collection(name)


def test_delete_unknown_partition_raises(milvus_client):
    """delete(..., partition_name=...) raises when the target partition does not exist."""
    _setup(milvus_client, "del_part_missing", n=2)
    with pytest.raises(MilvusException):
        milvus_client.delete(
            "del_part_missing", filter='tag == "nonexistent"', partition_name="ghost"
        )
    with pytest.raises(MilvusException):
        milvus_client.delete("del_part_missing", ids=[0], partition_name="ghost")
    milvus_client.drop_collection("del_part_missing")


# ---------------------------------------------------------------------------
# 2. count(*) aggregation
# ---------------------------------------------------------------------------

def test_query_count_star(milvus_client):
    """query(output_fields=['count(*)']) returns row count."""
    _setup(milvus_client, "cnt1")
    _load(milvus_client, "cnt1")
    result = milvus_client.query("cnt1", filter="id >= 0",
                                 output_fields=["count(*)"])
    assert len(result) == 1
    assert result[0]["count(*)"] == 10
    milvus_client.drop_collection("cnt1")


def test_query_count_star_with_filter(milvus_client):
    """count(*) respects filter expression."""
    _setup(milvus_client, "cnt2")
    _load(milvus_client, "cnt2")
    result = milvus_client.query("cnt2", filter="score >= 50",
                                 output_fields=["count(*)"])
    assert result[0]["count(*)"] == 5  # ids 5-9
    milvus_client.drop_collection("cnt2")


def test_query_count_star_no_filter(milvus_client):
    """count(*) with empty filter returns total count."""
    _setup(milvus_client, "cnt3")
    _load(milvus_client, "cnt3")
    result = milvus_client.query("cnt3", filter="",
                                 output_fields=["count(*)"])
    assert result[0]["count(*)"] == 10
    milvus_client.drop_collection("cnt3")


def test_query_count_star_no_filter_with_partition_names(milvus_client):
    """count(*) with empty filter counts only the requested partitions."""
    _setup(milvus_client, "cnt4")
    milvus_client.create_partition("cnt4", "p1")
    milvus_client.insert("cnt4", [
        {"id": 100 + i, "vec": [1.0, 0, 0, 0], "tag": "p", "score": 0}
        for i in range(3)
    ], partition_name="p1")
    _load(milvus_client, "cnt4")
    result = milvus_client.query("cnt4", filter="",
                                 output_fields=["count(*)"],
                                 partition_names=["p1"])
    assert result[0]["count(*)"] == 3
    result = milvus_client.query("cnt4", filter="",
                                 output_fields=["count(*)"],
                                 partition_names=["_default", "p1"])
    assert result[0]["count(*)"] == 13
    milvus_client.drop_collection("cnt4")


# ---------------------------------------------------------------------------
# 3. get() with output_fields
# ---------------------------------------------------------------------------

def test_get_with_output_fields(milvus_client):
    """get(ids, output_fields=[...]) returns only requested fields."""
    _setup(milvus_client, "getof")
    _load(milvus_client, "getof")
    rows = milvus_client.get("getof", ids=[0, 1],
                             output_fields=["tag"])
    assert len(rows) == 2
    for r in rows:
        assert "tag" in r
        assert "id" in r  # pk always included
        # score should NOT be in the result
        assert "score" not in r
    milvus_client.drop_collection("getof")


# ---------------------------------------------------------------------------
# 4. search round_decimal
# ---------------------------------------------------------------------------

def test_search_round_decimal(milvus_client):
    """search(round_decimal=2) rounds distance values."""
    _setup(milvus_client, "rd1")
    _load(milvus_client, "rd1")
    results = milvus_client.search(
        "rd1", data=[[1.0, 0.0, 0.0, 0.0]], limit=5,
        search_params={"metric_type": "COSINE"},
        round_decimal=2,
    )
    for hit in results[0]:
        d = hit["distance"]
        # Check that distance is rounded to 2 decimal places
        assert d == round(d, 2)
    milvus_client.drop_collection("rd1")


# ---------------------------------------------------------------------------
# 5. output_fields=["*"] wildcard
# ---------------------------------------------------------------------------

def test_query_wildcard_output_fields(milvus_client):
    """query(output_fields=['*']) returns all schema fields."""
    _setup(milvus_client, "wc1")
    _load(milvus_client, "wc1")
    rows = milvus_client.query("wc1", filter="id == 0",
                               output_fields=["*"])
    assert len(rows) == 1
    r = rows[0]
    assert "id" in r
    assert "tag" in r
    assert "score" in r
    assert "vec" in r
    milvus_client.drop_collection("wc1")
