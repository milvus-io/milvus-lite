"""Phase 9.2.5 — Differential test: execute_search_with_index ≡ execute_search.

Both paths must produce equivalent top-k for any combination of:
    - segments + memtable layout (memtable-only, segment-only, mixed)
    - upserts (same pk in multiple sources)
    - tombstones (delete + re-insert)
    - partition filters
    - scalar filter expressions
    - all three metrics
    - output_fields projection (None / [] / list)

The new path uses BruteForceIndex per source + global merge; the old
path concatenates everything and runs one big numpy distance call.
Result equivalence is validated by exact id-set match (vectors are
chosen so there are no distance ties).
"""

from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

from milvus_lite.engine.collection import Collection
from milvus_lite.index.brute_force import BruteForceIndex
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema
from milvus_lite.search.assembler import assemble_candidates
from milvus_lite.search.executor import execute_search
from milvus_lite.search.executor_indexed import execute_search_with_index


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=8),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=64, nullable=True),
        FieldSchema(name="score", dtype=DataType.FLOAT),
        FieldSchema(name="active", dtype=DataType.BOOL),
    ])


def _vec(seed: int) -> List[float]:
    """Deterministic 8-dim vector. Different seeds yield different vectors
    so distance ties are extremely unlikely."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(8).astype(np.float32).tolist()


@pytest.fixture
def col_mixed(tmp_path, schema):
    """A Collection with rows in segments AND in the live memtable,
    plus some upserts and a few tombstones."""
    c = Collection("diff", str(tmp_path / "data"), schema)
    # First batch → flush → segment
    c.insert([
        {"id": i, "vec": _vec(i), "title": f"t{i}", "score": float(i) / 10, "active": (i % 2 == 0)}
        for i in range(20)
    ])
    c.flush()

    # Upsert two existing pks (will land in memtable; segment versions are stale)
    c.insert([
        {"id": 5, "vec": _vec(500), "title": "upsert5", "score": 9.99, "active": False},
        {"id": 12, "vec": _vec(120), "title": "upsert12", "score": 8.88, "active": True},
    ])

    # Delete two pks via tombstone
    c.delete(pks=[3, 7])

    # Add a few brand-new memtable rows
    c.insert([
        {"id": i, "vec": _vec(i), "title": f"t{i}", "score": float(i) / 10, "active": (i % 2 == 0)}
        for i in range(20, 25)
    ])

    yield c
    c.close()


@pytest.fixture
def col_two_partitions(tmp_path, schema):
    c = Collection("diff_p", str(tmp_path / "data"), schema)
    c.create_partition("p1")
    c.create_partition("p2")
    c.insert(
        [{"id": i, "vec": _vec(i), "title": "p1", "score": 0.5, "active": True} for i in range(10)],
        partition_name="p1",
    )
    c.insert(
        [{"id": 100 + i, "vec": _vec(100 + i), "title": "p2", "score": 0.5, "active": True} for i in range(10)],
        partition_name="p2",
    )
    c.flush()
    yield c
    c.close()


# ---------------------------------------------------------------------------
# Differential helper
# ---------------------------------------------------------------------------

def _run_old_path(
    col: Collection,
    queries,
    top_k,
    metric_type="COSINE",
    partition_names=None,
    expr=None,
    output_fields=None,
):
    q_arr = np.asarray(queries, dtype=np.float32)
    if q_arr.ndim != 2:
        raise ValueError("queries must be 2-D")

    compiled_filter = col._compile_filter(expr) if expr else None  # noqa: SLF001
    all_pks, all_seqs, all_vectors, all_records, filter_mask = assemble_candidates(
        segments=col._segment_cache.values(),  # noqa: SLF001
        memtable=col._memtable,                # noqa: SLF001
        vector_field=col._vector_name,         # noqa: SLF001
        partition_names=partition_names,
        filter_compiled=compiled_filter,
    )
    return execute_search(
        query_vectors=q_arr,
        all_pks=all_pks,
        all_seqs=all_seqs,
        all_vectors=all_vectors,
        all_records=all_records,
        delta_index=col._delta_index,          # noqa: SLF001
        top_k=top_k,
        metric_type=metric_type,
        pk_field=col._pk_name,                  # noqa: SLF001
        vector_field=col._vector_name,         # noqa: SLF001
        filter_mask=filter_mask,
        output_fields=output_fields,
        memtable=col._memtable,                # noqa: SLF001
    )


def _run_new_path(
    col: Collection,
    queries,
    top_k,
    metric_type="COSINE",
    partition_names=None,
    expr=None,
    output_fields=None,
):
    q_arr = np.asarray(queries, dtype=np.float32)
    compiled_filter = col._compile_filter(expr) if expr else None  # noqa: SLF001
    return execute_search_with_index(
        query_vectors=q_arr,
        segments=col._segment_cache.values(),  # noqa: SLF001
        memtable=col._memtable,                # noqa: SLF001
        delta_index=col._delta_index,          # noqa: SLF001
        top_k=top_k,
        metric_type=metric_type,
        pk_field=col._pk_name,                  # noqa: SLF001
        vector_field=col._vector_name,         # noqa: SLF001
        partition_names=partition_names,
        compiled_filter=compiled_filter,
        output_fields=output_fields,
    )


def _assert_results_equal(old, new):
    """Assert two result lists (List[List[dict]]) are equivalent.

    Distance ties can produce different orderings between old and new
    paths, so we compare ID sets and per-id distances rather than
    strict positional equality.
    """
    assert len(old) == len(new), f"nq mismatch: {len(old)} vs {len(new)}"
    for q in range(len(old)):
        old_q = old[q]
        new_q = new[q]
        assert len(old_q) == len(new_q), (
            f"top-k size mismatch on query {q}: old={len(old_q)} new={len(new_q)}"
        )
        old_by_id = {r["id"]: r["distance"] for r in old_q}
        new_by_id = {r["id"]: r["distance"] for r in new_q}
        assert set(old_by_id.keys()) == set(new_by_id.keys()), (
            f"id-set mismatch on query {q}:\n"
            f"  old: {sorted(old_by_id.keys())}\n"
            f"  new: {sorted(new_by_id.keys())}"
        )
        for pk in old_by_id:
            assert abs(old_by_id[pk] - new_by_id[pk]) < 1e-4, (
                f"distance mismatch for pk={pk}: old={old_by_id[pk]} new={new_by_id[pk]}"
            )


# ---------------------------------------------------------------------------
# Differential tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric", ["COSINE", "L2", "IP"])
def test_diff_basic(col_mixed, metric):
    queries = [_vec(900), _vec(901)]
    old = _run_old_path(col_mixed, queries, top_k=5, metric_type=metric)
    new = _run_new_path(col_mixed, queries, top_k=5, metric_type=metric)
    _assert_results_equal(old, new)


def test_diff_top_k_larger_than_collection(col_mixed):
    queries = [_vec(900)]
    old = _run_old_path(col_mixed, queries, top_k=200, metric_type="L2")
    new = _run_new_path(col_mixed, queries, top_k=200, metric_type="L2")
    _assert_results_equal(old, new)


def test_diff_with_filter_expr(col_mixed):
    queries = [_vec(900)]
    old = _run_old_path(
        col_mixed, queries, top_k=10, expr="active == true", metric_type="COSINE"
    )
    new = _run_new_path(
        col_mixed, queries, top_k=10, expr="active == true", metric_type="COSINE"
    )
    _assert_results_equal(old, new)


def test_diff_with_complex_filter(col_mixed):
    queries = [_vec(900)]
    expr = "score > 0.5 and id < 20"
    old = _run_old_path(col_mixed, queries, top_k=5, expr=expr, metric_type="L2")
    new = _run_new_path(col_mixed, queries, top_k=5, expr=expr, metric_type="L2")
    _assert_results_equal(old, new)


def test_diff_partition_filter(col_two_partitions):
    queries = [_vec(900)]
    old = _run_old_path(
        col_two_partitions, queries, top_k=5, partition_names=["p1"]
    )
    new = _run_new_path(
        col_two_partitions, queries, top_k=5, partition_names=["p1"]
    )
    _assert_results_equal(old, new)
    # Sanity: only p1 ids (0..9) should be present.
    assert all(r["id"] < 100 for r in new[0])


def test_diff_partition_filter_multiple(col_two_partitions):
    queries = [_vec(900)]
    old = _run_old_path(
        col_two_partitions, queries, top_k=20, partition_names=["p1", "p2"]
    )
    new = _run_new_path(
        col_two_partitions, queries, top_k=20, partition_names=["p1", "p2"]
    )
    _assert_results_equal(old, new)


def test_diff_output_fields_none(col_mixed):
    queries = [_vec(900)]
    old = _run_old_path(col_mixed, queries, top_k=5, output_fields=None)
    new = _run_new_path(col_mixed, queries, top_k=5, output_fields=None)
    _assert_results_equal(old, new)
    # Both should have the same entity field set.
    for o, n in zip(old[0], new[0]):
        assert set(o["entity"].keys()) == set(n["entity"].keys())


def test_diff_output_fields_subset(col_mixed):
    queries = [_vec(900)]
    of = ["title", "score"]
    old = _run_old_path(col_mixed, queries, top_k=5, output_fields=of)
    new = _run_new_path(col_mixed, queries, top_k=5, output_fields=of)
    _assert_results_equal(old, new)
    for r in new[0]:
        assert set(r["entity"].keys()) == {"title", "score"}


def test_diff_output_fields_empty(col_mixed):
    queries = [_vec(900)]
    old = _run_old_path(col_mixed, queries, top_k=5, output_fields=[])
    new = _run_new_path(col_mixed, queries, top_k=5, output_fields=[])
    _assert_results_equal(old, new)
    for r in new[0]:
        assert r["entity"] == {}


def test_diff_multi_query_topk(col_mixed):
    queries = [_vec(800), _vec(801), _vec(802)]
    old = _run_old_path(col_mixed, queries, top_k=7, metric_type="COSINE")
    new = _run_new_path(col_mixed, queries, top_k=7, metric_type="COSINE")
    _assert_results_equal(old, new)


def test_diff_after_compaction(tmp_path, schema):
    """Trigger multiple flushes to create multiple segments, then run
    the diff. This exercises cross-segment dedup + bitmap pipeline."""
    c = Collection("diff_compact", str(tmp_path / "data"), schema)
    try:
        for batch in range(4):
            c.insert([
                {"id": batch * 10 + i, "vec": _vec(batch * 10 + i),
                 "title": f"b{batch}", "score": 0.5, "active": True}
                for i in range(10)
            ])
            c.flush()
        # Upsert across segments
        c.insert([
            {"id": 5, "vec": _vec(5005), "title": "upsert5", "score": 9.0, "active": False},
            {"id": 25, "vec": _vec(2525), "title": "upsert25", "score": 9.0, "active": False},
        ])
        c.flush()

        queries = [_vec(900), _vec(901)]
        old = _run_old_path(c, queries, top_k=8, metric_type="L2")
        new = _run_new_path(c, queries, top_k=8, metric_type="L2")
        _assert_results_equal(old, new)
    finally:
        c.close()


def test_diff_memtable_only(tmp_path, schema):
    """Edge case: no flushed segments, only live memtable rows."""
    c = Collection("diff_mt", str(tmp_path / "data"), schema)
    try:
        c.insert([
            {"id": i, "vec": _vec(i), "title": "x", "score": 0.5, "active": True}
            for i in range(15)
        ])
        # No flush
        queries = [_vec(900)]
        old = _run_old_path(c, queries, top_k=5, metric_type="COSINE")
        new = _run_new_path(c, queries, top_k=5, metric_type="COSINE")
        _assert_results_equal(old, new)
    finally:
        c.close()


def test_diff_segment_only(tmp_path, schema):
    """Edge case: all data flushed, memtable empty."""
    c = Collection("diff_seg", str(tmp_path / "data"), schema)
    try:
        c.insert([
            {"id": i, "vec": _vec(i), "title": "x", "score": 0.5, "active": True}
            for i in range(15)
        ])
        c.flush()
        queries = [_vec(900)]
        old = _run_old_path(c, queries, top_k=5, metric_type="L2")
        new = _run_new_path(c, queries, top_k=5, metric_type="L2")
        _assert_results_equal(old, new)
    finally:
        c.close()


def test_diff_empty_collection(tmp_path, schema):
    c = Collection("diff_empty", str(tmp_path / "data"), schema)
    try:
        old = _run_old_path(c, [_vec(900)], top_k=5)
        new = _run_new_path(c, [_vec(900)], top_k=5)
        assert old == [[]]
        assert new == [[]]
    finally:
        c.close()


def test_diff_all_filtered_out(col_mixed):
    """Filter that excludes every row → both paths return empty."""
    queries = [_vec(900)]
    old = _run_old_path(col_mixed, queries, top_k=5, expr="score < -1000")
    new = _run_new_path(col_mixed, queries, top_k=5, expr="score < -1000")
    assert old == [[]]
    assert new == [[]]


# ---------------------------------------------------------------------------
# Direct test that the new path actually uses BruteForceIndex on segments
# ---------------------------------------------------------------------------

def test_new_path_uses_attached_segment_index(tmp_path, schema):
    """If a segment has a pre-attached BruteForceIndex, the new path
    should use it instead of building a fresh one. We can't easily
    instrument that, but we can at least confirm the result is still
    correct when an index is attached."""
    c = Collection("attached", str(tmp_path / "data"), schema)
    try:
        c.insert([
            {"id": i, "vec": _vec(i), "title": "x", "score": 0.5, "active": True}
            for i in range(10)
        ])
        c.flush()

        # Attach a fresh BruteForceIndex to every segment.
        for seg in c._segment_cache.values():  # noqa: SLF001
            seg.attach_index(BruteForceIndex.build(seg.vectors, "COSINE"))

        queries = [_vec(900)]
        new = _run_new_path(c, queries, top_k=5, metric_type="COSINE")
        old = _run_old_path(c, queries, top_k=5, metric_type="COSINE")
        _assert_results_equal(old, new)
    finally:
        c.close()


class _UnreachableRowIndex:
    """Fake ANN index that can never return one local row, like an HNSW
    node with no incoming edges."""

    def __init__(self, vectors, metric, unreachable):
        self._inner = BruteForceIndex.build(vectors, metric)
        self._unreachable = unreachable

    def search(self, queries, top_k, valid_mask=None, params=None):
        mask = np.ones(self._inner.num_vectors, dtype=bool)
        if valid_mask is not None:
            mask &= valid_mask
        mask[self._unreachable] = False
        return self._inner.search(queries, top_k, valid_mask=mask)


def test_exact_when_top_k_covers_all_valid_rows(tmp_path, schema):
    """Issue #369: an ANN index that misses a row must not hide it from
    pk-restricted searches or searches asking for every row."""
    c = Collection("unreachable", str(tmp_path / "data"), schema)
    try:
        c.insert([
            {"id": i, "vec": _vec(i), "title": "x", "score": 0.5, "active": True}
            for i in range(10)
        ])
        c.flush()
        c._wait_for_bg()  # noqa: SLF001
        (seg,) = c._segment_cache.values()  # noqa: SLF001
        missing_pk = 3
        local_id = list(seg.pks).index(missing_pk)
        seg.attach_index(_UnreachableRowIndex(seg.vectors, "L2", local_id))

        queries = [_vec(missing_pk)]
        by_pk = _run_new_path(
            c, queries, top_k=1, metric_type="L2", expr=f"id == {missing_pk}",
        )
        assert [r["id"] for r in by_pk[0]] == [missing_pk]

        everything = _run_new_path(c, queries, top_k=10, metric_type="L2")
        assert len(everything[0]) == 10
        assert everything[0][0]["id"] == missing_pk
    finally:
        c.close()


@pytest.mark.parametrize("index_type", ["HNSW", "HNSW_SQ"])
@pytest.mark.parametrize("metric", ["COSINE", "L2", "IP"])
def test_sparse_tenant_indexed_search(tmp_path, index_type, metric):
    pytest.importorskip("faiss")
    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=32),
        FieldSchema(name="tenant", dtype=DataType.INT64),
    ])
    rng = np.random.default_rng(398)
    vectors = rng.normal(size=(4000, 32)).astype(np.float32)
    queries = rng.normal(size=(50, 32)).astype(np.float32)
    c = Collection("tenants", str(tmp_path / "data"), schema)
    try:
        c.insert([{"id": i, "vec": v.tolist(), "tenant": i % 200}
                  for i, v in enumerate(vectors)])
        c.flush()
        c.create_index("vec", {"index_type": index_type, "metric_type": metric,
                               "params": {"M": 16, "efConstruction": 100}})
        c.create_index("tenant", {"index_type": "INVERTED"})
        (seg,) = c._segment_cache.values()  # noqa: SLF001
        assert seg.index is not None and seg.index.index_type == index_type
        assert "tenant" in seg.scalar_indexes
        results = c.search(
            queries.tolist(), top_k=10, expr="tenant == 7", search_params={"ef": 1},
        )
        ids, scores = BruteForceIndex.build(vectors, metric).search(
            queries, 10, np.arange(4000) % 200 == 7,
        )
        if metric == "COSINE":
            scores = 1 - scores
        elif metric == "IP":
            scores = -scores
        else:
            scores = scores ** 2
        assert all(len(row) == 10 for row in results)
        np.testing.assert_array_equal([[h["id"] for h in row] for row in results], ids)
        np.testing.assert_allclose(
            [[h["distance"] for h in row] for row in results], scores,
            rtol=1e-6 if metric == "IP" else 1e-7, atol=2e-6,
        )
    finally:
        c.close()


@pytest.mark.parametrize("index_type", ["HNSW", "HNSW_SQ"])
def test_filtered_hnsw_exact_only_for_queries_still_short(
    tmp_path, schema, monkeypatch, index_type,
):
    pytest.importorskip("faiss")
    rng = np.random.default_rng(398)
    vectors = rng.normal(size=(5000, 8)).astype(np.float32)
    mask = np.zeros(len(vectors), dtype=bool)
    mask[rng.choice(len(vectors), 400, replace=False)] = True
    queries = rng.normal(size=(2, 8)).astype(np.float32)
    c = Collection("retry", str(tmp_path / "data"), schema)
    try:
        c.insert([
            {"id": i, "vec": v.tolist(), "active": bool(mask[i]), "score": 0.0}
            for i, v in enumerate(vectors)
        ])
        c.flush()
        c.create_index("vec", {"index_type": index_type, "metric_type": "L2"})
        (seg,) = c._segment_cache.values()
        kwargs = dict(top_k=10, expr="active == true", search_params={"ef": 1})
        for hits in c.search(queries.tolist(), **kwargs):
            assert len(hits) == 10
            assert all(mask[hit["id"]] for hit in hits)

        calls = []

        def always_short(batch, k, *, params):
            # The first query has a complete ANN result. Only the second
            # should exhaust the retries and be scored against original rows.
            calls.append((len(batch), params.efSearch))
            ids = np.full((len(batch), k), -1, dtype=np.int64)
            dists = np.full((len(batch), k), np.inf, dtype=np.float32)
            if len(calls) == 1:
                ids[0] = np.flatnonzero(mask)[:k]
                dists[0] = np.arange(k)
            return dists, ids

        monkeypatch.setattr(seg.index._index, "search", always_short)
        first, second = c.search(queries.tolist(), **kwargs)
        assert calls == [(2, 1), (1, 64), (1, 128), (1, 256), (1, 512)]
        assert [h["id"] for h in first] == np.flatnonzero(mask)[:10].tolist()
        ids, dists = BruteForceIndex.build(vectors, "L2").search(queries[1:], 10, mask)
        np.testing.assert_array_equal([h["id"] for h in second], ids[0])
        np.testing.assert_allclose([h["distance"] for h in second], dists[0] ** 2)
    finally:
        c.close()


@pytest.mark.parametrize("index_type,expr", [
    ("HNSW", None), ("HNSW_SQ", None),
    ("HNSW", "id >= 0"), ("HNSW_SQ", "id >= 0"),
    ("IVF_FLAT", None), ("IVF_SQ8", None),
    ("IVF_FLAT", "id < 8"), ("IVF_SQ8", "id < 8"),
])
def test_short_results_outside_filtered_hnsw_do_not_trigger_scan(
    col_two_partitions, index_type, expr,
):
    col = col_two_partitions
    seg = next(s for s in col._segment_cache.values() if s.partition == "p1")
    calls = []

    def search(queries, top_k, valid_mask=None, params=None):
        calls.append((valid_mask, params))
        return np.array([[0, -1]]), np.array([[0.0, np.inf]])

    seg.attach_index(SimpleNamespace(index_type=index_type, metric="L2", search=search))
    params = {"nprobe": 1} if index_type.startswith("IVF") else {"ef": 8}
    [hits] = col.search(
        [_vec(0)], top_k=2, partition_names=["p1"], metric_type="L2",
        expr=expr, search_params=params,
    )
    assert [h["id"] for h in hits] == [0]
    assert len(calls) == 1
    assert (calls[0][0] is not None) == (expr == "id < 8")
    assert calls[0][1] == params


def test_filtered_hnsw_l2_batches_and_validates_queries(col_two_partitions, monkeypatch):
    from milvus_lite.index import brute_force
    from milvus_lite.search import executor_indexed

    col = col_two_partitions
    seg = next(s for s in col._segment_cache.values() if s.partition == "p1")
    seg.attach_index(SimpleNamespace(index_type="HNSW", metric="L2"))
    kwargs = dict(top_k=3, partition_names=["p1"], metric_type="L2", expr="id < 8")
    with pytest.raises(ValueError, match="dimension"):
        col.search([[1.0]], **kwargs)

    queries = np.array([_vec(i) for i in range(5)], dtype=np.float32)
    expected = _run_old_path(col, queries, **kwargs)
    # Two queries per batch, with 8 candidates of dimension 8.
    monkeypatch.setattr(executor_indexed, "_HNSW_L2_BATCH_BYTES", 2 * 2 * 8 * 8 * 4)
    compute = brute_force.compute_distances
    batches = []

    def record(batch, vectors, metric):
        batches.append(len(batch))
        return compute(batch, vectors, metric)

    monkeypatch.setattr(brute_force, "compute_distances", record)
    _assert_results_equal(expected, _run_new_path(col, queries, **kwargs))
    assert batches == [2, 2, 1]


def test_filtered_hnsw_rejects_mixed_metrics_across_segments(col_two_partitions):
    col = col_two_partitions
    for seg in col._segment_cache.values():
        seg.attach_index(SimpleNamespace(index_type="HNSW", metric="L2"))
    # The expression matches every row in p1 and only part of p2.
    with pytest.raises(ValueError, match="search metric IP.*index metric L2"):
        col.search([_vec(1)], top_k=2, expr="id < 108", metric_type="IP")
