"""Concurrent gRPC operations and process recovery for issue #395."""

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from threading import Barrier, Event

import grpc
import pytest
from pymilvus import DataType, MilvusClient
from pymilvus.grpc_gen import milvus_pb2, milvus_pb2_grpc

from milvus_lite.adapter.grpc.server import start_server_in_thread
from milvus_lite.exceptions import CollectionNotLoadedError


@pytest.fixture
def stub(grpc_server):
    port, _ = grpc_server
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield milvus_pb2_grpc.MilvusServiceStub(channel)


def test_delete_rejects_missing_partition_before_matching(milvus_client, stub):
    milvus_client.create_collection("items", dimension=2)
    milvus_client.insert("items", [{"id": 1, "vector": [1, 0]}])

    for expr in ("id == 1", "id == 2", "id in [1]", "id in []"):
        request = milvus_pb2.DeleteRequest(
            collection_name="items", partition_name="typo", expr=expr,
        )
        result = stub.Delete(request, timeout=5)
        assert result.status.code == 200, expr
        assert result.delete_cnt == 0
    assert [r["id"] for r in milvus_client.get("items", ids=[1])] == [1]


def test_filtered_delete_does_not_publish_or_restore_load_state(
    milvus_client, grpc_server, stub, monkeypatch,
):
    _, db = grpc_server
    milvus_client.create_collection("items", dimension=2)
    milvus_client.insert("items", [{"id": 1, "vector": [1, 0]}])
    milvus_client.release_collection("items")
    col = db.get_collection("items")
    matching, resume = Event(), Event()
    compile_filter = col._compile_filter

    def pause_filter(*args, **kwargs):
        matching.set()
        assert resume.wait(10)
        return compile_filter(*args, **kwargs)

    monkeypatch.setattr(col, "_compile_filter", pause_filter)
    request = milvus_pb2.DeleteRequest(collection_name="items", expr="id == 1")
    deletion = stub.Delete.future(request, timeout=15)
    try:
        assert matching.wait(5)
        assert col.load_state == "released"
        with pytest.raises(CollectionNotLoadedError):
            col.get([1])
        col.load()
    finally:
        resume.set()
    result = deletion.result(timeout=5)
    assert result.status.code == 0
    assert result.delete_cnt == 1
    assert list(result.IDs.int_id.data) == [1]
    assert col.load_state == "loaded"
    assert col.get([1]) == []


def test_drop_index_revalidates_after_draining_worker(
    milvus_client, grpc_server, stub, monkeypatch,
):
    _, db = grpc_server
    schema = milvus_client.create_schema()
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vec", DataType.FLOAT_VECTOR, dim=2)
    schema.add_field("tag", DataType.VARCHAR, max_length=16)
    milvus_client.create_collection("items", schema=schema)
    col = db.get_collection("items")
    col.create_index("vec", {"index_type": "FLAT", "metric_type": "COSINE"})
    col.create_index("tag", {"index_type": "INVERTED"})
    col.release()
    waiting, resume = Event(), Event()
    drain = col._wait_for_bg

    def pause_first():
        if not waiting.is_set():
            waiting.set()
            assert resume.wait(10)
        drain()

    monkeypatch.setattr(col, "_wait_for_bg", pause_first)
    request = milvus_pb2.DropIndexRequest(collection_name="items", index_name="tag")
    delayed = stub.DropIndex.future(request, timeout=15)
    try:
        assert waiting.wait(5)
        col.drop_index("tag")
        col.create_index("tag", {"index_type": "INVERTED"})
    finally:
        resume.set()
    assert delayed.result(timeout=5).code == 700
    assert col.list_indexes() == ["tag", "vec"]


def test_describe_index_pins_specs_and_row_count_across_drop(
    milvus_client, grpc_server, stub, monkeypatch,
):
    _, db = grpc_server
    milvus_client.create_collection("items", dimension=2)
    col = db.get_collection("items")
    col.insert([{"id": i, "vector": [1, 0]} for i in (1, 2)])
    col.flush()
    col.insert([{"id": 2, "vector": [0, 1]}])  # supersedes the flushed row
    col.delete([1])
    col.release()
    count = col._num_entities
    captured, resume = Event(), Event()

    def pause_count(*args, **kwargs):
        captured.set()
        assert resume.wait(10)
        return count(*args, **kwargs)

    monkeypatch.setattr(col, "_num_entities", pause_count)
    request = milvus_pb2.DescribeIndexRequest(collection_name="items", index_name="vector")
    description = stub.DescribeIndex.future(request, timeout=15)
    try:
        assert captured.wait(5)
        col.drop_index("vector")
        # Reinsertion changes both the live keys and the pending tombstones.
        col.insert([{"id": 1, "vector": [0, 1]}])
    finally:
        resume.set()
    result = description.result(timeout=5)
    assert result.status.code == 0
    [desc] = result.index_descriptions
    assert desc.field_name == "vector"
    assert desc.indexed_rows == desc.total_rows == 1
    assert col.num_entities == 2
    assert milvus_client.describe_index("items", "vector") is None


def _write_concurrently(data_dir, mode):
    from milvus_lite.engine import collection

    # Scale down the 128 MiB threshold so the same race runs in regular CI.
    collection.MEMTABLE_MEMORY_LIMIT = 24 * 1024
    server, db, port = start_server_in_thread(data_dir)
    client = MilvusClient(uri=f"http://127.0.0.1:{port}")
    schema = client.create_schema(auto_id=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("vec", DataType.FLOAT_VECTOR, dim=64)
    indexes = client.prepare_index_params()
    indexes.add_index("vec", index_type="HNSW", metric_type="COSINE")
    client.create_collection("items", schema=schema, index_params=indexes)
    col = db.get_collection("items")
    start = Barrier(6)

    def insert(first, size, barrier=None):
        rows = [{"id": str(i), "vec": [0.1] * 64} for i in range(first, first + size)]
        if barrier is not None:
            barrier.wait(timeout=10)
        result = client.insert("items", rows)
        assert result["insert_count"] == size

    insert(0, 64)
    assert col.count() == 64
    with ThreadPoolExecutor(6) as pool:
        futures = [pool.submit(insert, 64 + i * 16, 16, start) for i in range(6)]
        for future in futures:
            future.result()
    # Require both a checkpoint and a pending WAL at process exit.
    assert col.num_entities == 160
    assert 0 < col.count() < 160
    if mode == "crash":
        os._exit(0)
    client.close()
    server.stop(grace=2).wait()
    db.close()


@pytest.mark.parametrize("mode", ["close", "crash"])
def test_concurrent_inserts_survive_restart(tmp_path, mode):
    result = subprocess.run(
        [sys.executable, "-m", __name__, str(tmp_path), mode],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    server, db, port = start_server_in_thread(str(tmp_path))
    try:
        client = MilvusClient(uri=f"http://127.0.0.1:{port}")
        client.load_collection("items")
        assert (db.get_collection("items").count() > 0) == (mode == "crash")
        rows = client.query("items", filter="", output_fields=["id"], limit=200)
        assert sorted(int(row["id"]) for row in rows) == list(range(160))
        client.close()
    finally:
        server.stop(grace=2).wait()
        db.close()


if __name__ == "__main__":
    _write_concurrently(*sys.argv[1:])
