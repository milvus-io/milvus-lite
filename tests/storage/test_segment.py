"""Tests for storage/segment.py"""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from milvus_lite.schema.arrow_builder import build_data_schema
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema
from milvus_lite.storage.data_file import write_data_file
from milvus_lite.storage.segment import Segment


@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=3),
        FieldSchema(name="title", dtype=DataType.VARCHAR, nullable=True),
    ])


@pytest.fixture
def parquet_file(tmp_path, schema):
    table = pa.Table.from_pydict(
        {
            "_seq": [1, 2, 3, 4],
            "id": ["a", "b", "c", "d"],
            "vec": [
                [0.5, 0.25, 0.125],
                [0.75, 0.0, 0.5],
                [1.0, 1.0, 0.0],
                [0.0625, 1.5, 0.5],
            ],
            "title": ["t1", "t2", None, "t4"],
        },
        schema=build_data_schema(schema),
    )
    partition_dir = tmp_path / "partitions" / "_default"
    partition_dir.mkdir(parents=True)
    rel = write_data_file(table, str(partition_dir), seq_min=1, seq_max=4)
    return str(partition_dir / rel)


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------

def test_load_basic(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.num_rows == 4
    assert seg.partition == "_default"
    assert seg.file_path == parquet_file
    assert seg.vector_dim == 3


def test_load_pks_preserved(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.pks == ["a", "b", "c", "d"]


def test_load_seqs_numpy_uint64(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert isinstance(seg.seqs, np.ndarray)
    assert seg.seqs.dtype == np.uint64
    assert list(seg.seqs) == [1, 2, 3, 4]


def test_load_vectors_shape_and_dtype(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.vectors.shape == (4, 3)
    assert seg.vectors.dtype == np.float32
    assert np.shares_memory(seg.vectors, seg.table.column("vec").chunk(0).values.to_numpy())


def test_load_vectors_values(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    np.testing.assert_array_equal(
        seg.vectors,
        np.array([
            [0.5, 0.25, 0.125],
            [0.75, 0.0, 0.5],
            [1.0, 1.0, 0.0],
            [0.0625, 1.5, 0.5],
        ], dtype=np.float32),
    )


def test_multichunk_vectors_share_storage_on_demand(tmp_path):
    table = pa.table({
        "_seq": np.arange(6, dtype=np.uint64),
        "id": list(range(6)),
        "vec": pa.array([[i, i + 1] for i in range(6)], type=pa.list_(pa.float32(), 2)),
        "left": pa.array([[i] for i in range(6)], type=pa.list_(pa.float32(), 1)),
        "right": pa.array([[i, -i] for i in range(6)], type=pa.list_(pa.float32(), 2)),
        "title": ["one", None, "three", None, "five", "six"],
    })
    field = table.schema.field("vec").with_metadata({"metric": "L2"})
    table = table.set_column(2, field, table.column("vec"))
    path = str(tmp_path / "multi.parquet")
    pq.write_table(table, path, row_group_size=2)

    seg = Segment.load(path, "_default", "id", "vec")
    assert seg.table.column("vec").num_chunks == 1
    assert seg.table.column("left").num_chunks > 1
    assert seg.table.column("right").num_chunks > 1
    titles = seg.table.column("title")
    assert titles.num_chunks > 1

    # Concurrent first accesses must not overwrite another field's coalesced column.
    barrier = Barrier(4)

    def read_field(name):
        barrier.wait(timeout=10)
        return seg.vector_data(name)[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        left, right, left_again, right_again = pool.map(
            read_field, ["left", "right", "left", "right"]
        )
    assert left is left_again
    assert right is right_again
    for name, array in [("vec", seg.vectors), ("left", left), ("right", right)]:
        column = seg.table.column(name)
        assert column.num_chunks == 1
        assert np.shares_memory(array, column.chunk(0).values.to_numpy())
        np.testing.assert_array_equal(array, table.column(name).to_pylist())

    assert seg.table.equals(pq.read_table(path), check_metadata=True)
    assert seg.table.column("title").num_chunks == titles.num_chunks
    assert seg.row_to_dict(3) == {
        "id": 3, "vec": [3, 4], "left": [3], "right": [3, -3], "title": None,
    }


@pytest.mark.parametrize("offset", [0, 1])
def test_nullable_vector_column_preserves_arrow_data(monkeypatch, offset):
    values = np.arange(8, dtype=np.float32)
    original = values.copy()
    column = pa.FixedSizeListArray.from_arrays(
        pa.array(values), 2, mask=pa.array([False, True, False, False])
    )
    table = pa.table({"_seq": [1, 2, 3, 4], "id": [0, 1, 2, 3], "vec": column})
    monkeypatch.setattr(
        "milvus_lite.storage.segment.read_data_file", lambda _: table.slice(offset)
    )
    seg = Segment.load("in-memory", "_default", "id", "vec")
    expected = original.reshape(4, 2).copy()
    expected[1] = 0
    np.testing.assert_array_equal(seg.vectors, expected[offset:])
    np.testing.assert_array_equal(seg.vector_null_mask, [True, False, True, True][offset:])
    np.testing.assert_array_equal(values, original)
    assert seg.row_to_dict(1 - offset)["vec"] is None


def test_vector_data_caches_non_default_field(tmp_path):
    pks = ["a", "b"]
    seqs = np.array([1, 2], dtype=np.uint64)
    first_vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    table = pa.table({
        "id": pks,
        "_seq": seqs,
        "first": pa.array(first_vectors.tolist(), type=pa.list_(pa.float32(), 2)),
        "second": pa.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            type=pa.list_(pa.float32(), 3),
        ),
    })
    segment = Segment(
        file_path=str(tmp_path / "fake.parquet"),
        partition="_default",
        pk_field="id",
        vector_field="first",
        pks=pks,
        seqs=seqs,
        vectors=first_vectors,
        table=table,
    )

    vectors, null_mask = segment.vector_data("second")
    cached_vectors, cached_null_mask = segment.vector_data("second")

    assert vectors is cached_vectors
    assert null_mask is cached_null_mask
    np.testing.assert_array_equal(
        vectors,
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# pk_to_row + find_row
# ---------------------------------------------------------------------------

def test_pk_to_row_index(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.pk_to_row == {"a": 0, "b": 1, "c": 2, "d": 3}


def test_find_row_hit(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.find_row("c") == 2


def test_find_row_miss(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    assert seg.find_row("ghost") is None


# ---------------------------------------------------------------------------
# row_to_dict
# ---------------------------------------------------------------------------

def test_row_to_dict_strips_seq(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    rec = seg.row_to_dict(0)
    assert "_seq" not in rec
    assert rec["id"] == "a"
    assert rec["title"] == "t1"
    assert rec["vec"] == [0.5, 0.25, 0.125]


def test_row_to_dict_handles_null_field(parquet_file):
    seg = Segment.load(parquet_file, "_default", "id", "vec")
    rec = seg.row_to_dict(2)
    assert rec["id"] == "c"
    assert rec["title"] is None


# ---------------------------------------------------------------------------
# Empty file
# ---------------------------------------------------------------------------

def test_load_empty_file(tmp_path, schema):
    table = pa.Table.from_pydict(
        {"_seq": [], "id": [], "vec": [], "title": []},
        schema=build_data_schema(schema),
    )
    partition_dir = tmp_path / "partitions" / "_default"
    partition_dir.mkdir(parents=True)
    rel = write_data_file(table, str(partition_dir), seq_min=0, seq_max=0)
    seg = Segment.load(str(partition_dir / rel), "_default", "id", "vec")
    assert seg.num_rows == 0
    assert seg.pks == []
    assert seg.seqs.shape == (0,)
