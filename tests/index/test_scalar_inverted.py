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
    assert np.flatnonzero(mask).tolist() == [1, 3, 4]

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


@pytest.mark.parametrize('expr,kind', [
    ('age > 20 and (category like "t%" and age < 40)', 'partial'),
    ('age > 20 and age < 40', 'full'),
    ('category like "t%" and category != "news"', 'none'),
    ('age > 20 or category like "t%"', 'none'),
    ('not (age > 20 and category like "t%")', 'none'),
])
def test_partial_planner(expr, kind):
    from milvus_lite.index.scalar import PartialIndexedFilterPlan
    schema = CollectionSchema(fields=[
        FieldSchema(name='id', dtype=DataType.INT64, is_primary=True),
        FieldSchema(name='age', dtype=DataType.INT64, nullable=True),
        FieldSchema(name='category', dtype=DataType.VARCHAR, max_length=64),
    ])
    plan = plan_indexed_filter(compile_filter(expr, schema), {'age'})
    if kind == 'none':
        assert plan is None
    elif kind == 'partial':
        assert isinstance(plan, PartialIndexedFilterPlan)
        assert plan.residual.backend == 'arrow'
        assert plan.residual.referenced_columns == {'category'}
    else:
        assert plan is not None and not isinstance(plan, PartialIndexedFilterPlan)


def test_partial_planner_keeps_unsafe_comparisons_in_residual():
    from milvus_lite.index.scalar import PartialIndexedFilterPlan

    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="age", dtype=DataType.INT64, nullable=True),
        FieldSchema(name="score", dtype=DataType.FLOAT),
        FieldSchema(name="metadata", dtype=DataType.JSON),
    ])
    compiled = compile_filter(
        "id == 1 and age < 1.5 and age not in [2] and (score > 0 or score == 1) "
        "and metadata['ok'] == true", schema,
    )
    plan = plan_indexed_filter(compiled, {"id", "age", "score"})
    assert isinstance(plan, PartialIndexedFilterPlan)
    assert plan.required_fields == {"id"}
    assert plan.residual.referenced_columns == {"age", "score", "metadata"}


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


@pytest.mark.parametrize("age", [0, 18])
def test_partial_filter_dense_candidates_reuse_projected_columns(monkeypatch, age):
    from types import SimpleNamespace

    import milvus_lite.search.filter as filters
    from milvus_lite.search.indexed_filter import evaluate_segment_filter

    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="age", dtype=DataType.INT64),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64, nullable=True),
    ])
    table = _table().slice(0, 4)
    index = ScalarInvertedIndex.build(table, "age", DataType.INT64)
    seg = SimpleNamespace(table=table, scalar_indexes={"age": index})
    compiled = compile_filter(f"age > {age} and category like 't%'", schema)
    plan = plan_indexed_filter(compiled, {"age"})
    original = filters.evaluate_mask

    def check_projection(residual, projected):
        assert projected.column_names == ["category"]
        assert (projected["category"].chunk(0).buffers()[-1].address
                == table["category"].chunk(0).buffers()[-1].address)
        return original(residual, projected)

    monkeypatch.setattr(filters, "evaluate_mask", check_projection)
    mask = evaluate_segment_filter(seg, compiled, plan)
    assert mask.tolist() == [age == 0, False, True, False]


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
