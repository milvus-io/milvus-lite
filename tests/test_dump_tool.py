"""Tests for the milvus-lite dump command."""

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace

import pytest

from milvus_lite import cmdline


class _FakeIterator:
    def __init__(self, batches):
        self._batches = list(batches)
        self.closed = False

    def next(self):
        if self._batches:
            return self._batches.pop(0)
        return []

    def close(self):
        self.closed = True


class _FakeCollectionSchema:
    @classmethod
    def construct_from_dict(cls, raw):
        return SimpleNamespace(
            auto_id=raw.get("auto_id", False),
            primary_field=SimpleNamespace(
                name="id", auto_id=raw.get("auto_id", False)
            ),
            fields=[
                SimpleNamespace(name="id", dtype="INT64"),
                SimpleNamespace(name="vec", dtype="FLOAT_VECTOR"),
                SimpleNamespace(name="text", dtype="VARCHAR"),
                SimpleNamespace(name="weights", dtype="SPARSE_FLOAT_VECTOR"),
                SimpleNamespace(
                    name="sparse", dtype="SPARSE_FLOAT_VECTOR", is_function_output=True
                ),
            ],
        )


class _FakeMilvusClient:
    instances = []

    def __init__(self, uri=None, *, existing_collections=("docs",)):
        self.uri = uri
        self.existing_collections = set(existing_collections)
        self.loaded_collections = []
        self.closed = False
        self.iterator = _FakeIterator([
            [
                {"id": 10, "vec": [1.0, 0.0], "text": "a", "sparse": {1: 0.5}},
                {"id": 11, "vec": [0.0, 1.0], "text": "b", "weights": {2: 0.3}},
            ],
            [
                {"id": 12, "vec": [0.5, 0.5], "text": "c"},
            ],
        ])
        _FakeMilvusClient.instances.append(self)

    def has_collection(self, name):
        return name in self.existing_collections

    def load_collection(self, name):
        self.loaded_collections.append(name)

    def describe_collection(self, name):
        return {"collection_name": name, "auto_id": True}

    def query(self, collection_name, filter="", output_fields=None):
        assert collection_name == "docs"
        assert filter == ""
        assert output_fields == ["count(*)"]
        return [{"count(*)": 3}]

    def query_iterator(self, collection_name, batch_size=None, output_fields=None):
        assert collection_name == "docs"
        assert batch_size == 2
        assert output_fields == ["*"]
        return self.iterator

    def close(self):
        self.closed = True


class _FakeDataType:
    BFLOAT16_VECTOR = "BFLOAT16_VECTOR"
    BINARY_VECTOR = "BINARY_VECTOR"


class _FakeBulkFileType:
    JSON = "json"


class _FakeWriter:
    instances = []

    def __init__(self, schema, local_path, chunk_size, file_type):
        self.schema = schema
        self.local_path = local_path
        self.chunk_size = chunk_size
        self.file_type = file_type
        self.rows = []
        self.committed = False
        _FakeWriter.instances.append(self)

    def append_row(self, row):
        self.rows.append(row)

    def commit(self):
        self.committed = True


@pytest.fixture
def fake_dump_deps(monkeypatch):
    _FakeMilvusClient.instances = []
    _FakeWriter.instances = []
    api = SimpleNamespace(
        CollectionSchema=_FakeCollectionSchema,
        DataType=_FakeDataType,
        MilvusClient=_FakeMilvusClient,
    )
    monkeypatch.setattr(cmdline, "_load_pymilvus_api", lambda: api)
    monkeypatch.setattr(
        cmdline,
        "_load_bulk_writer",
        lambda: (_FakeWriter, _FakeBulkFileType),
    )
    return _FakeMilvusClient.instances


def test_dump_collection_omits_auto_id_and_function_outputs(tmp_path, fake_dump_deps):
    db_path = tmp_path / "demo.db"
    db_path.mkdir()
    out_path = tmp_path / "dump"

    summary = cmdline.dump_collection(
        str(db_path),
        "docs",
        str(out_path),
        batch_size=2,
        chunk_size=1024,
    )

    assert summary == {
        "collection": "docs",
        "path": str(out_path),
        "row_count": 3,
    }
    assert len(fake_dump_deps) == 1
    client = fake_dump_deps[0]
    assert client.uri == str(db_path)
    assert client.loaded_collections == ["docs"]
    assert client.iterator.closed is True
    assert client.closed is True

    writer = _FakeWriter.instances[0]
    assert writer.local_path == str(out_path)
    assert writer.chunk_size == 1024
    assert writer.file_type == _FakeBulkFileType.JSON
    assert writer.committed is True
    assert writer.rows == [
        {"vec": [1.0, 0.0], "text": "a"},
        {"vec": [0.0, 1.0], "text": "b", "weights": {2: 0.3}},
        {"vec": [0.5, 0.5], "text": "c"},
    ]


def test_dump_collection_accepts_uri_without_local_path(tmp_path, fake_dump_deps):
    out_path = tmp_path / "dump"

    summary = cmdline.dump_collection(
        None,
        "docs",
        str(out_path),
        uri="http://127.0.0.1:19530",
        batch_size=2,
    )

    assert summary["row_count"] == 3
    assert len(fake_dump_deps) == 1
    assert fake_dump_deps[0].uri == "http://127.0.0.1:19530"
    assert fake_dump_deps[0].closed is True


def test_dump_collection_rejects_missing_db_file(tmp_path):
    with pytest.raises(RuntimeError, match="not exists"):
        cmdline.dump_collection(
            str(tmp_path / "missing.db"),
            "docs",
            str(tmp_path / "dump"),
        )


def test_dump_collection_rejects_unknown_collection(tmp_path, monkeypatch):
    db_path = tmp_path / "demo.db"
    db_path.mkdir()
    _FakeMilvusClient.instances = []
    api = SimpleNamespace(
        CollectionSchema=_FakeCollectionSchema,
        DataType=_FakeDataType,
        MilvusClient=lambda uri=None: _FakeMilvusClient(
            uri=uri, existing_collections=()
        ),
    )
    monkeypatch.setattr(cmdline, "_load_pymilvus_api", lambda: api)
    monkeypatch.setattr(
        cmdline,
        "_load_bulk_writer",
        lambda: (_FakeWriter, _FakeBulkFileType),
    )

    with pytest.raises(RuntimeError, match="Collection: docs not exists"):
        cmdline.dump_collection(str(db_path), "docs", str(tmp_path / "dump"))

    assert len(_FakeMilvusClient.instances) == 1
    assert _FakeMilvusClient.instances[0].closed is True


def test_dump_collection_end_to_end_with_real_milvus_client(tmp_path, monkeypatch):
    """Exercise real MilvusClient + CollectionSchema without ORM deprecation warnings."""
    pymilvus = pytest.importorskip("pymilvus")
    from pymilvus import MilvusClient

    db_path = tmp_path / "e2e.db"
    out_path = tmp_path / "dump"

    client = MilvusClient(str(db_path))
    try:
        client.create_collection("docs", dimension=2, auto_id=True)
        client.insert(
            "docs",
            [
                {"vector": [1.0, 0.0], "text": "hello"},
                {"vector": [0.0, 1.0], "text": "world"},
            ],
        )
    finally:
        client.close()

    _FakeWriter.instances = []
    monkeypatch.setattr(
        cmdline,
        "_load_bulk_writer",
        lambda: (_FakeWriter, _FakeBulkFileType),
    )

    summary = cmdline.dump_collection(
        str(db_path), "docs", str(out_path), batch_size=1
    )

    assert summary == {
        "collection": "docs",
        "path": str(out_path),
        "row_count": 2,
    }
    writer = _FakeWriter.instances[0]
    assert isinstance(writer.schema, pymilvus.CollectionSchema)
    assert writer.committed is True
    assert len(writer.rows) == 2
    assert all("id" not in row for row in writer.rows)
    assert {row["text"] for row in writer.rows} == {"hello", "world"}


def test_main_dispatches_dump(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_dump_collection(db_file, collection_name, path, **kwargs):
        calls.append((db_file, collection_name, path, kwargs))
        return {"collection": collection_name, "path": path, "row_count": 7}

    monkeypatch.setattr(cmdline, "dump_collection", fake_dump_collection)

    rc = cmdline.main([
        "dump",
        "-d", str(tmp_path / "demo.db"),
        "-c", "docs",
        "-p", str(tmp_path / "dump"),
        "--batch-size", "9",
        "--chunk-size", "123",
    ])

    assert rc == 0
    assert calls == [(
        str(tmp_path / "demo.db"),
        "docs",
        str(tmp_path / "dump"),
        {"uri": None, "batch_size": 9, "chunk_size": 123},
    )]
    assert "Dump collection docs success: 7 rows" in capsys.readouterr().out


def test_main_dispatches_server(monkeypatch, tmp_path):
    calls = []

    def fake_run_server(data_dir, host, port, max_workers):
        calls.append({
            "data_dir": data_dir,
            "host": host,
            "port": port,
            "max_workers": max_workers,
        })

    monkeypatch.setattr(cmdline, "run_server", fake_run_server)

    rc = cmdline.main([
        "server",
        "--data-dir", str(tmp_path / "data"),
        "--host", "127.0.0.1",
        "--port", "19531",
        "--max-workers", "3",
    ])

    assert rc == 0
    assert calls == [{
        "data_dir": str(tmp_path / "data"),
        "host": "127.0.0.1",
        "port": 19531,
        "max_workers": 3,
    }]


def test_package_module_main_delegates_to_cmdline(monkeypatch):
    calls = []

    def fake_main():
        calls.append(True)
        return 23

    monkeypatch.setattr(cmdline, "main", fake_main)
    monkeypatch.setitem(sys.modules, "milvus_lite.cmdline", cmdline)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("milvus_lite.__main__", run_name="__main__")

    assert exc_info.value.code == 23
    assert calls == [True]
