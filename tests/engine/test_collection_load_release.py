"""Phase 9.3 — Collection.create_index / drop_index / load / release tests.

Validates the state machine and the search/get/query loaded-guard.
Milvus-aligned semantics:

    - Collection without IndexSpec → auto-loaded on construction
      (matches "no index = no need to load" intuition)
    - create_index preserves load state. When loaded, indexes are built
      inline for existing segments so search continues to work.
    - drop_index is blocked when loaded; caller must release() first.
    - After drop_index (from released), state stays released.
    - After release → released
"""

from contextlib import closing

import pytest

from milvus_lite.engine.collection import Collection
from milvus_lite.exceptions import (
    CollectionNotLoadedError,
    IndexAlreadyExistsError,
    IndexNotFoundError,
    SchemaValidationError,
)
from milvus_lite.index.spec import IndexSpec
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema
from milvus_lite.storage.manifest import Manifest


@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=4),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=64, nullable=True),
    ])


@pytest.fixture
def col(tmp_path, schema):
    c = Collection("t", str(tmp_path / "data"), schema)
    yield c
    c.close()


def _vec(i):
    return [float(i), float(i + 1), float(i + 2), float(i + 3)]


HNSW_PARAMS = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 16, "efConstruction": 200},
}

BRUTE_PARAMS = {
    "index_type": "BRUTE_FORCE",
    "metric_type": "L2",
    "params": {},
}


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------

def test_fresh_collection_has_no_index(col):
    assert col.has_index() is False
    assert col.get_index_info() is None
    # No index → auto-loaded (preserves backward compat).
    assert col.load_state == "loaded"


def test_search_works_when_no_index_attached(col):
    """Backward compat: existing tests don't call load(), and shouldn't have to."""
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    res = col.search([_vec(0)], top_k=3)
    assert len(res[0]) == 3


# ---------------------------------------------------------------------------
# create_index
# ---------------------------------------------------------------------------

def test_create_index_persists_spec(col):
    col.create_index("vec", BRUTE_PARAMS)
    assert col.has_index() is True
    info = col.get_index_info()
    assert info["index_type"] == "BRUTE_FORCE"
    assert info["metric_type"] == "L2"
    assert info["field_name"] == "vec"


def test_create_index_preserves_load_state(col):
    """Milvus semantics: create_index does not change load state.
    Builds indexes inline when the collection is loaded."""
    assert col.load_state == "loaded"
    col.create_index("vec", HNSW_PARAMS)
    assert col.load_state == "loaded"


def test_create_index_persists_across_restart(tmp_path, schema):
    c = Collection("t", str(tmp_path / "data"), schema)
    c.create_index("vec", HNSW_PARAMS)
    c.close()

    c2 = Collection("t", str(tmp_path / "data"), schema)
    try:
        assert c2.has_index() is True
        info = c2.get_index_info()
        assert info["index_type"] == "HNSW"
        # Restart with index spec defaults to released — must call load.
        assert c2.load_state == "released"
    finally:
        c2.close()


def test_create_index_twice_raises(col):
    col.create_index("vec", HNSW_PARAMS)
    with pytest.raises(IndexAlreadyExistsError):
        col.create_index("vec", BRUTE_PARAMS)


def test_create_index_unknown_field_raises(col):
    with pytest.raises(SchemaValidationError, match="unknown field"):
        col.create_index("ghost", HNSW_PARAMS)


def test_create_index_non_vector_field_raises(col):
    with pytest.raises(SchemaValidationError, match="vector"):
        col.create_index("title", HNSW_PARAMS)


@pytest.mark.parametrize("state", ["empty", "populated", "released"])
@pytest.mark.parametrize("field,params", [
    ("vec", {"index_type": "DISKANN", "metric_type": "COSINE"}),
    ("vec", {"index_type": "IVF_PQ", "metric_type": "L2"}),
    ("vec", {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}),
    ("vec", {"index_type": "INVERTED", "metric_type": "COSINE"}),
    ("vec", {"index_type": "FLAT", "metric_type": "BM25"}),
    ("vec", {"index_type": "HNSW", "metric_type": "NONE"}),
    ("vec", {"index_type": "FLAT", "metric_type": "unknown"}),
    ("vec", {"metric_type": "COSINE"}),
    ("vec", {"index_type": "FLAT"}),
    ("title", {"metric_type": "BM25"}),
    ("title", {"metric_type": "IP"}),
    ("title", {"index_type": "INVERTED", "metric_type": "L2"}),
    ("title", {"index_type": "INVERTED", "metric_type": "cosine"}),
    ("title", {"metric_type": "unknown"}),
    ("title", {"metric_type": ""}),
    ("title", {"metric_type": None}),
])
def test_invalid_index_leaves_collection_unchanged(col, tmp_path, state, field, params):
    if state != "empty":
        col.insert([{"id": 1, "vec": _vec(1), "title": "x"}])
        col.flush()
        col._wait_for_bg()
    if state == "released":
        # release() needs an existing index. Keep it throughout the retry.
        col.create_index("id", {"index_type": "INVERTED"})
        col.release()

    def manifests():
        return {p.name: p.read_bytes() for p in (tmp_path / "data").glob("manifest.json*")}

    before = col.index_specs_snapshot()
    on_disk = manifests()
    with pytest.raises(SchemaValidationError):
        col.create_index(field, params)

    assert col.index_specs_snapshot() == col._manifest.index_specs == before
    assert manifests() == on_disk
    assert col.load_state == ("released" if state == "released" else "loaded")
    assert not list(tmp_path.rglob(f"*.{field}.*idx"))

    col.create_index(field, BRUTE_PARAMS if field == "vec" else {})
    col.load()
    if state != "empty":
        assert col.search([_vec(1)], top_k=1, expr="title == 'x'")[0][0]["id"] == 1


@pytest.mark.parametrize("index_type", [
    "AUTOINDEX", "FLAT", "BRUTE_FORCE", "HNSW", "HNSW_SQ", "IVF_FLAT", "IVF_SQ8",
])
def test_create_supported_dense_index(col, index_type):
    col.create_index("vec", {"index_type": index_type.lower(), "metric_type": "ip"})
    assert col.get_index_info("vec")["index_type"] == index_type


@pytest.mark.parametrize("legacy,replacement", [
    (IndexSpec("vec", "DISKANN", "COSINE", {}), BRUTE_PARAMS),
    (IndexSpec("title", "INVERTED", "BM25", {}), {}),
])
def test_legacy_unsupported_index_can_be_described_and_replaced(tmp_path, schema, legacy, replacement):
    data_dir = str(tmp_path / "data")
    manifest = Manifest(data_dir)
    manifest.set_index_spec(legacy)
    manifest.save()

    with closing(Collection("t", data_dir, schema)) as col:
        field = legacy.field_name
        assert col.get_index_info(field) == legacy.to_dict()
        col.drop_index(field)
        col.create_index(field, replacement)
        info = col.get_index_info(field)
        assert info["index_type"] == replacement.get("index_type", "INVERTED")
        assert info["metric_type"] == replacement.get("metric_type", "NONE")


def test_create_index_passthrough_search_params(col):
    col.create_index("vec", {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16},
        "search_params": {"ef": 64},
    })
    info = col.get_index_info()
    assert info["search_params"] == {"ef": 64}


# ---------------------------------------------------------------------------
# drop_index
# ---------------------------------------------------------------------------

def test_drop_index_blocked_when_loaded(col):
    """Milvus semantics: drop_index requires release() first."""
    col.create_index("vec", HNSW_PARAMS)
    # create_index keeps state loaded
    assert col.load_state == "loaded"
    with pytest.raises(SchemaValidationError, match="loaded"):
        col.drop_index("vec")


def test_drop_index_clears_spec(col):
    col.create_index("vec", HNSW_PARAMS)
    col.release()
    col.drop_index("vec")
    assert col.has_index() is False
    assert col.get_index_info() is None


def test_drop_index_stays_released(col):
    """After drop_index from released, stays released."""
    col.create_index("vec", HNSW_PARAMS)
    col.release()
    col.drop_index("vec")
    # No indexes → auto-loaded path since there's nothing to load
    assert col.load_state == "loaded"


def test_drop_index_no_args_drops_existing(col):
    col.create_index("vec", HNSW_PARAMS)
    col.release()
    col.drop_index()
    assert col.has_index() is False


def test_drop_index_with_wrong_field_raises(col):
    col.create_index("vec", HNSW_PARAMS)
    col.release()
    with pytest.raises(IndexNotFoundError):
        col.drop_index("ghost")


def test_drop_index_when_no_index_raises(col):
    with pytest.raises(IndexNotFoundError):
        col.drop_index()


def test_drop_index_persists_across_restart(tmp_path, schema):
    c = Collection("t", str(tmp_path / "data"), schema)
    c.create_index("vec", HNSW_PARAMS)
    c.release()
    c.drop_index("vec")
    c.close()

    c2 = Collection("t", str(tmp_path / "data"), schema)
    try:
        assert c2.has_index() is False
        # Back to auto-loaded.
        assert c2.load_state == "loaded"
    finally:
        c2.close()


# ---------------------------------------------------------------------------
# load / release / state machine
# ---------------------------------------------------------------------------

def test_load_after_release_create_index(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)  # state stays loaded, indexes built
    col.release()
    assert col.load_state == "released"
    col.load()
    assert col.load_state == "loaded"


def test_load_attaches_index_to_segments(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)  # builds inline
    col.release()
    # Pre-load: no segment has an attached index.
    for seg in col._segment_cache.values():
        assert seg.index is None

    col.load()

    # Post-load: every segment has an index.
    for seg in col._segment_cache.values():
        assert seg.index is not None
        assert seg.index.metric == "L2"


def test_create_index_builds_inline_when_loaded(col):
    """Milvus semantics: create_index while loaded attaches indexes immediately."""
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    assert col.load_state == "loaded"
    col.create_index("vec", BRUTE_PARAMS)
    # State unchanged, and segments have indexes attached.
    assert col.load_state == "loaded"
    for seg in col._segment_cache.values():
        assert seg.index is not None


def test_load_is_idempotent(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    col.load()
    state1 = col.load_state
    col.load()  # second load should be a no-op
    assert col.load_state == state1


def test_load_when_no_index_is_noop(col):
    """No IndexSpec → already loaded; load() should be idempotent."""
    assert col.load_state == "loaded"
    col.load()
    assert col.load_state == "loaded"


def test_release_drops_segment_indexes(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    assert col.load_state == "released"
    for seg in col._segment_cache.values():
        assert seg.index is None


def test_background_snapshot_cannot_restore_released_index(col, monkeypatch):
    col.insert([{"id": 1, "vec": _vec(1), "title": "x"}])
    col.flush()
    col._wait_for_bg()
    col.create_index("title", {"index_type": "INVERTED"})
    snapshot = col._segments_snapshot
    [seg] = snapshot()
    assert "title" in seg.scalar_indexes

    # Reproduce release between the worker's initial load check and its build.
    def release_after_snapshot():
        segments = snapshot()
        col.release()
        return segments

    monkeypatch.setattr(col, "_segments_snapshot", release_after_snapshot)
    assert col._ensure_loaded_segments_indexed() == 0
    assert col.load_state == "released"
    assert "title" not in seg.scalar_indexes


def test_release_when_no_index_is_noop(col):
    """Without an IndexSpec, release() should not change state away from loaded."""
    col.release()
    assert col.load_state == "loaded"


def test_load_release_cycle(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    for _ in range(3):
        col.load()
        assert col.load_state == "loaded"
        col.release()
        assert col.load_state == "released"


# ---------------------------------------------------------------------------
# search/get/query loaded guard
# ---------------------------------------------------------------------------

def test_search_after_release_raises(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    with pytest.raises(CollectionNotLoadedError):
        col.search([_vec(0)], top_k=3)


def test_get_after_release_raises(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    with pytest.raises(CollectionNotLoadedError):
        col.get([0, 1, 2])


def test_query_after_release_raises(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    with pytest.raises(CollectionNotLoadedError):
        col.query("id >= 0")


def test_search_after_load_works(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    col.load()
    res = col.search([_vec(0)], top_k=3)
    assert len(res[0]) == 3


def test_search_after_create_release_raises(col):
    col.insert([{"id": i, "vec": _vec(i), "title": "x"} for i in range(5)])
    col.flush()
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    with pytest.raises(CollectionNotLoadedError):
        col.search([_vec(0)], top_k=3)


def test_insert_delete_work_in_released_state(col):
    """Writes should NOT require loaded state — only reads do."""
    col.create_index("vec", BRUTE_PARAMS)
    col.release()
    assert col.load_state == "released"
    # Both should succeed without raising.
    col.insert([{"id": 99, "vec": _vec(99), "title": "x"}])
    col.delete(pks=[99])


def test_describe_includes_load_state_and_index_spec(col):
    d = col.describe()
    assert d["load_state"] == "loaded"
    assert d["index_specs"] == {}

    col.create_index("vec", HNSW_PARAMS)
    d2 = col.describe()
    assert d2["load_state"] == "loaded"  # create_index preserves state
    assert "vec" in d2["index_specs"]
    assert d2["index_specs"]["vec"]["index_type"] == "HNSW"
    assert d2["index_specs"]["vec"]["metric_type"] == "COSINE"
