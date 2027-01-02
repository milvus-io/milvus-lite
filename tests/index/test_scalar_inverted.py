import numpy as np
import pyarrow as pa
import pytest

from milvus_lite.index.scalar import ScalarInvertedIndex, ScalarPredicate, plan_indexed_filter
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema
from milvus_lite.search.filter import compile_filter


def _table():
    return pa.Table.from_pydict({
        "age": [18, 25, 30, 25, None],
        "category": ["tech", "news", "tech", None, "blog"],
        "active": [True, False, True, None, False],
    })


def test_int_equality_and_range():
    idx = ScalarInvertedIndex.build(_table(), "age", DataType.INT64)

    assert np.flatnonzero(idx.match(ScalarPredicate("==", "age", value=25))).tolist() == [1, 3]
    assert np.flatnonzero(idx.match(ScalarPredicate(">", "age", value=24))).tolist() == [1, 2, 3]
    assert np.flatnonzero(idx.match(ScalarPredicate("<=", "age", value=25))).tolist() == [0, 1, 3]


def test_in_and_null_semantics():
    idx = ScalarInvertedIndex.build(_table(), "category", DataType.VARCHAR)

    mask = idx.match(ScalarPredicate("in", "category", values=("tech", "blog")))
    assert np.flatnonzero(mask).tolist() == [0, 2, 4]

    mask = idx.match(ScalarPredicate("!=", "category", value="tech"))
    assert np.flatnonzero(mask).tolist() == [1, 4]

    mask = idx.match(ScalarPredicate("not in", "category", values=("tech",)))
    assert np.flatnonzero(mask).tolist() == [1, 4]

    mask = idx.match(ScalarPredicate("not in", "category", values=()))
    assert np.flatnonzero(mask).tolist() == [0, 1, 2, 4]

    mask = idx.match(ScalarPredicate("is null", "category"))
    assert np.flatnonzero(mask).tolist() == [3]


def test_save_load_round_trip(tmp_path):
    idx = ScalarInvertedIndex.build(_table(), "age", DataType.INT64)
    path = tmp_path / "age.sidx"
    idx.save(str(path))

    loaded = ScalarInvertedIndex.load(str(path))
    mask = loaded.match(ScalarPredicate("in", "age", values=(18, 30)))
    assert np.flatnonzero(mask).tolist() == [0, 2]


def test_load_rejects_corrupt_file(tmp_path):
    path = tmp_path / "age.sidx"
    path.write_bytes(b"not an arrow ipc file")

    with pytest.raises(Exception):
        ScalarInvertedIndex.load(str(path))


def test_load_rejects_unsupported_version(tmp_path):
    idx = ScalarInvertedIndex.build(_table(), "age", DataType.INT64)
    path = tmp_path / "age.sidx"
    idx.save(str(path))

    with pa.OSFile(str(path), "rb") as source:
        table = pa.ipc.RecordBatchFileReader(source).read_all()
    metadata = dict(table.schema.metadata or {})
    metadata[b"milvus_lite.scalar_index.version"] = b"999"
    table = table.replace_schema_metadata(metadata)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.RecordBatchFileWriter(sink, table.schema) as writer:
            writer.write_table(table)

    with pytest.raises(ValueError, match="unsupported scalar index file version"):
        ScalarInvertedIndex.load(str(path))


def test_planner_does_not_plan_generic_not():
    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="age", dtype=DataType.INT64, nullable=True),
    ])
    compiled = compile_filter("not (age == 25)", schema)

    assert plan_indexed_filter(compiled, {"age"}) is None


def test_planner_falls_back_for_dynamic_field_in_and_null():
    schema = CollectionSchema(
        fields=[
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="age", dtype=DataType.INT64, nullable=True),
        ],
        enable_dynamic_field=True,
    )

    assert plan_indexed_filter(compile_filter("color in ['red']", schema), {"age"}) is None
    assert plan_indexed_filter(compile_filter("color is null", schema), {"age"}) is None


@pytest.fixture
def partial_schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="tenant", dtype=DataType.VARCHAR, max_length=64, nullable=True),
        FieldSchema(name="metadata", dtype=DataType.JSON),
        FieldSchema(name="tags", dtype=DataType.ARRAY, element_type=DataType.VARCHAR,
                    max_capacity=8, max_length=64),
    ], enable_dynamic_field=True)


@pytest.mark.parametrize("expr", [
    "tenant == 'a' and metadata['file_id'] == 'x'",
    "'x' == metadata['nested']['file_id'] and 'a' == tenant",
])
def test_partial_planner_varchar_and_json(partial_schema, expr):
    from milvus_lite.index.scalar import PartialIndexedFilterPlan

    compiled = compile_filter(expr, partial_schema)
    assert plan_indexed_filter(compiled, set()) is None
    plan = plan_indexed_filter(compiled, {"tenant"})
    assert isinstance(plan, PartialIndexedFilterPlan)
    assert plan.required_fields == {"tenant"}
    assert plan.residual.backend == "python"
    assert set(plan.residual.fields) == {"metadata"}
    assert plan.residual.referenced_columns == {"metadata"}


@pytest.mark.parametrize("expr", [
    "id == 1 and metadata['file_id'] == 'x'",
    "tenant in ['a'] and metadata['file_id'] == 'x'",
    "tenant != 'a' and metadata['file_id'] == 'x'",
    "tenant == 'a' and metadata['file_id'] == 1",
    "tenant == 'a' and metadata['file_id'] is null",
    "tenant == 'a' and tags[0] == 'x'",
    "tenant == 'a' and dynamic_doc['file_id'] == 'x'",
    "tenant == 'a' and tag == 'x'",
    "tenant == 'a' and tag is not null",
    "id in [1, 2, 3] and tag == 1",
    "tenant == 'a' and tenant like 'a%'",
    "tenant == 'a' and true",
    "tenant == 'a' or metadata['file_id'] == 'x'",
    "not (tenant == 'a' and metadata['file_id'] == 'x')",
    "tenant == 'a' and metadata['file_id'] == 'x' and id > 0",
    "tenant == 'a' and (metadata['file_id'] == 'x' and id > 0)",
])
def test_partial_planner_falls_back_outside_whitelist(partial_schema, expr):
    compiled = compile_filter(expr, partial_schema)
    assert plan_indexed_filter(compiled, {"tenant", "id"}) is None


def test_fully_indexed_filter_keeps_original_plan(partial_schema):
    from milvus_lite.index.scalar import IndexedFilterPlan

    compiled = compile_filter("tenant == 'a' and (id > 1 or id == 0)", partial_schema)
    plan = plan_indexed_filter(compiled, {"tenant", "id"})
    assert isinstance(plan, IndexedFilterPlan)
    assert plan.required_fields == {"tenant", "id"}


@pytest.mark.parametrize("condition", ["age < 1.5", "age in [1.5]"])
def test_partial_filter_preserves_arrow_integer_cast_checks(condition):
    from types import SimpleNamespace

    from milvus_lite.search.filter import evaluate_mask
    from milvus_lite.search.indexed_filter import evaluate_segment_filter

    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="age", dtype=DataType.INT64),
    ])
    table = pa.table({"id": [1, 2], "age": [1, 2**63 - 1]})
    index = ScalarInvertedIndex.build(table, "id", DataType.INT64)
    seg = SimpleNamespace(table=table, scalar_indexes={"id": index})
    compiled = compile_filter(f"id == 1 and {condition}", schema)
    plan = plan_indexed_filter(compiled, {"id"})
    with pytest.raises(pa.ArrowInvalid):
        evaluate_mask(compiled, table)
    with pytest.raises(pa.ArrowInvalid):
        evaluate_segment_filter(seg, compiled, plan)


@pytest.mark.parametrize("tenants,expected", [
    (["a", "a"], [True, False]),
    (["b", "a"], [False, False]),
])
def test_partial_filter_segment_projection(partial_schema, monkeypatch, tenants, expected):
    from types import SimpleNamespace

    import milvus_lite.search.filter as filters
    from milvus_lite.search.indexed_filter import evaluate_segment_filter

    table = pa.table({
        "tenant": tenants,
        "metadata": ['{"file_id":"x"}', '{"file_id":null}'],
    })
    compiled = compile_filter("tenant == 'a' and metadata['file_id'] == 'x'", partial_schema)
    plan = plan_indexed_filter(compiled, {"tenant"})
    seg = SimpleNamespace(table=table, scalar_indexes={})
    # A segment without the index must evaluate both predicates.
    assert evaluate_segment_filter(seg, compiled, plan).tolist() == expected

    class ProjectionSpy:
        column_names = table.column_names

        def select(self, columns):
            assert columns == ["metadata"]
            return table.select(columns)

    seg.table = ProjectionSpy()
    seg.scalar_indexes["tenant"] = ScalarInvertedIndex.build(table, "tenant", DataType.VARCHAR)
    original = filters.evaluate_mask

    def check_projection(residual, projected):
        assert projected.column_names == ["metadata"]
        if projected.num_rows == table.num_rows:
            assert (projected["metadata"].buffers()[-1].address
                    == table["metadata"].chunk(0).buffers()[-1].address)
        return original(residual, projected)

    monkeypatch.setattr(filters, "evaluate_mask", check_projection)
    assert evaluate_segment_filter(seg, compiled, plan).tolist() == expected


@pytest.mark.parametrize("batch_rows,expected_sizes", [
    (3, [2, 2, 1]),
    (2, [1, 1, 2, 1]),
])
def test_partial_filter_batches_chunked_json(partial_schema, monkeypatch, batch_rows, expected_sizes):
    from types import SimpleNamespace

    import milvus_lite.search.filter as filters
    import milvus_lite.search.indexed_filter as indexed_filter

    monkeypatch.setattr(indexed_filter, "_RESIDUAL_BATCH_ROWS", batch_rows)
    hit = '{"file_id":"x"}'
    miss = '{"file_id":"y"}'
    table = pa.table({
        "tenant": ["a", "b", "a", "b", None, "a", "a", "b", "a"],
        "metadata": pa.chunked_array([[hit, hit, miss], [hit, hit], [miss, hit], [miss, hit]]),
    })
    index = ScalarInvertedIndex.build(table, "tenant", DataType.VARCHAR)
    seg = SimpleNamespace(table=table, scalar_indexes={"tenant": index})
    compiled = compile_filter("tenant == 'a' and metadata['file_id'] == 'x'", partial_schema)
    plan = plan_indexed_filter(compiled, {"tenant"})
    original = filters.evaluate_mask
    expected = original(compiled, table)
    batches = []

    def check_batch(residual, data):
        assert data.column_names == ["metadata"]
        batches.append(data.num_rows)
        return original(residual, data)

    monkeypatch.setattr(filters, "evaluate_mask", check_batch)
    actual = indexed_filter.evaluate_segment_filter(seg, compiled, plan)
    np.testing.assert_array_equal(actual, expected)
    # Skip the empty selection and split large chunks without coalescing them.
    assert batches == expected_sizes


def test_python_projects_before_materialization():
    from milvus_lite.search.filter.eval.python_backend import evaluate_python

    class TableSpy:
        num_rows = 2
        column_names = ['age', 'vec', 'large_text']

        def select(self, columns):
            assert columns == ['age']
            return pa.table({'age': [None, 1]})

        def to_pylist(self):
            pytest.fail('unprojected table materialized')

    table = TableSpy()
    schema = CollectionSchema(fields=[
        FieldSchema(name="age", dtype=DataType.INT64, is_primary=True),
    ])
    compiled = compile_filter("age is null", schema)
    assert evaluate_python(compiled, table).to_pylist() == [True, False]
    compiled = compile_filter("true", schema)
    assert evaluate_python(compiled, table).to_pylist() == [True, True]
    table.num_rows = 0
    assert evaluate_python(compiled, table).to_pylist() == []


@pytest.mark.parametrize("dtype", [DataType.FLOAT, DataType.DOUBLE])
def test_nan_does_not_match_or_disrupt_ranges(tmp_path, dtype):
    table = pa.table({"score": [3.0, float("nan"), 1.0, 2.0, None]})
    index = ScalarInvertedIndex.build(table, "score", dtype)
    path = str(tmp_path / "score.sidx")
    index.save(path)

    for idx in (index, ScalarInvertedIndex.load(path)):
        for op, expected in [
            ("<", [2]), ("<=", [2, 3]), (">", [0]), (">=", [0, 3]),
            ("is null", [4]), ("!=", [0, 1, 2]),
        ]:
            mask = idx.match(ScalarPredicate(op, "score", value=2.0))
            assert np.flatnonzero(mask).tolist() == expected, op
