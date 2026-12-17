from contextlib import closing

import pytest

from milvus_lite import Collection, CollectionSchema, DataType, FieldSchema


@pytest.mark.parametrize("layout", ["live", "flushed", "mixed"])
@pytest.mark.parametrize(
    "metric, query, excluded, wanted, radius, range_filter, expected",
    [
        ("L2", [0.0, 0.0], [0.1, 0.0], [2.0, 0.0], 9.0, 1.0, 4.0),
        ("IP", [1.0, 0.0], [2.0, 0.0], [0.5, 0.0], 0.2, 0.6, 0.5),
        ("COSINE", [1.0, 0.0], [1.0, 0.0], [0.5, 0.8660254], 0.2, 0.6, 0.5),
    ],
)
def test_range_search_filters_before_exact_top_k(
    tmp_path, layout, metric, query, excluded, wanted, radius, range_filter, expected
):
    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=2),
    ])
    with closing(Collection("range_search", str(tmp_path / "data"), schema)) as col:
        col.insert([{"id": i, "vec": excluded} for i in range(1, 6)])
        if layout == "mixed":
            col.flush()
        col.insert([{"id": 6, "vec": wanted}])
        if layout == "flushed":
            col.flush()

        [ordinary] = col.search([query], top_k=1, metric_type=metric)
        assert ordinary[0]["id"] < 6

        [hits] = col.search(
            [query], top_k=1, metric_type=metric, radius=radius, range_filter=range_filter
        )
        assert [hit["id"] for hit in hits] == [6]
        assert hits[0]["distance"] == pytest.approx(expected)
