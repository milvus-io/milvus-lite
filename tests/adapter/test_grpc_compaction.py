"""gRPC coverage for the manual-compaction compatibility shim."""

from pymilvus import DataType, MilvusClient


def _create(client, name):
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
    schema.add_field("value", DataType.INT64)
    client.create_collection(name, schema=schema)


def test_compact_empty_collection_reports_completed(milvus_client):
    _create(milvus_client, "compact_empty")

    job_id = milvus_client.compact("compact_empty")

    assert isinstance(job_id, int)
    assert milvus_client.get_compaction_state(job_id).lower() == "completed"


def test_compact_preserves_logical_rows_and_search(milvus_client):
    _create(milvus_client, "compact_data")
    milvus_client.insert(
        "compact_data",
        [
            {"id": 1, "vec": [1.0, 0.0, 0.0, 0.0], "value": 10},
            {"id": 2, "vec": [0.0, 1.0, 0.0, 0.0], "value": 20},
        ],
    )
    milvus_client.upsert(
        "compact_data",
        [
            {"id": 2, "vec": [0.0, 0.0, 1.0, 0.0], "value": 200},
            {"id": 3, "vec": [0.0, 0.0, 0.0, 1.0], "value": 30},
        ],
    )
    milvus_client.delete("compact_data", ids=[1])
    milvus_client.flush("compact_data")
    before = milvus_client.query(
        "compact_data",
        filter="id >= 0",
        output_fields=["id", "value"],
        limit=10,
    )

    job_id = milvus_client.compact("compact_data")

    assert milvus_client.get_compaction_state(job_id).lower() == "completed"
    after = milvus_client.query(
        "compact_data",
        filter="id >= 0",
        output_fields=["id", "value"],
        limit=10,
    )
    assert sorted(before, key=lambda row: row["id"]) == sorted(
        after, key=lambda row: row["id"]
    )
    hits = milvus_client.search(
        "compact_data",
        data=[[0.0, 0.0, 1.0, 0.0]],
        limit=1,
        output_fields=["value"],
    )
    assert hits[0][0]["id"] == 2
    assert hits[0][0]["entity"]["value"] == 200


def test_grpc_compact_reclaims_deleted_rows_on_disk(milvus_client, grpc_server):
    import os
    import pyarrow.parquet as pq
    from milvus_lite.constants import DEFAULT_PARTITION

    _, db = grpc_server
    _create(milvus_client, "compact_reclaim")
    milvus_client.insert(
        "compact_reclaim",
        [
            {"id": i, "vec": [float(i), 1.0, 0.0, 0.0], "value": i * 10}
            for i in range(10)
        ],
    )
    milvus_client.flush("compact_reclaim")

    # Flushed sub-threshold delete (< 25%) remains in the Parquet file until compact().
    milvus_client.delete("compact_reclaim", ids=[0])
    milvus_client.flush("compact_reclaim")

    col = db.get_collection("compact_reclaim")
    col._wait_for_bg()
    part_dir = os.path.join(col.data_dir, "partitions", DEFAULT_PARTITION)
    files_before = col._manifest.get_data_files(DEFAULT_PARTITION)
    assert len(files_before) == 1
    assert pq.ParquetFile(os.path.join(part_dir, files_before[0])).metadata.num_rows == 10

    job_id = milvus_client.compact("compact_reclaim")
    assert milvus_client.get_compaction_state(job_id).lower() == "completed"

    files_after = col._manifest.get_data_files(DEFAULT_PARTITION)
    assert len(files_after) == 1
    assert pq.ParquetFile(os.path.join(part_dir, files_after[0])).metadata.num_rows == 9
    assert col._segment_cache[(DEFAULT_PARTITION, files_after[0])].num_rows == 9

    # Un-flushed delete is also flushed and reclaimed by compact().
    milvus_client.delete("compact_reclaim", ids=[1])
    job_id2 = milvus_client.compact("compact_reclaim")
    assert milvus_client.get_compaction_state(job_id2).lower() == "completed"
    files_final = col._manifest.get_data_files(DEFAULT_PARTITION)
    assert len(files_final) == 1
    assert pq.ParquetFile(os.path.join(part_dir, files_final[0])).metadata.num_rows == 8
    assert col._segment_cache[(DEFAULT_PARTITION, files_final[0])].num_rows == 8

    rows = milvus_client.query(
        "compact_reclaim",
        filter="id >= 0",
        output_fields=["id", "value"],
        limit=20,
    )
    assert sorted(r["id"] for r in rows) == list(range(2, 10))
    hits = milvus_client.search(
        "compact_reclaim",
        data=[[2.0, 1.0, 0.0, 0.0]],
        limit=1,
        output_fields=["value"],
    )
    assert hits[0][0]["id"] == 2
    assert hits[0][0]["entity"]["value"] == 20
