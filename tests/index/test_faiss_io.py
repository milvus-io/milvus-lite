"""Persistence across all FAISS backends under a non-ASCII directory."""

import numpy as np
import pytest

from milvus_lite.index.factory import (
    build_index_from_spec,
    is_faiss_available,
    load_index_from_spec,
)
from milvus_lite.index.spec import IndexSpec


@pytest.mark.skipif(not is_faiss_available(), reason="faiss-cpu is not installed")
@pytest.mark.parametrize("index_type", ["HNSW", "HNSW_SQ", "IVF_FLAT", "IVF_SQ8"])
def test_faiss_round_trip_unicode_path(tmp_path, index_type):
    directory = tmp_path / "向量"
    directory.mkdir()
    path = directory / "segment.idx"
    params = {"nlist": 2} if index_type.startswith("IVF") else {}
    spec = IndexSpec("vector", index_type, "L2", params)
    vectors = np.random.default_rng(42).standard_normal((128, 8)).astype(np.float32)
    index = build_index_from_spec(spec, vectors)
    ids, distances = index.search(vectors[:3], top_k=5)

    index.save(str(path))
    assert path.is_file()
    restored = load_index_from_spec(spec, str(path), dim=8)
    new_ids, new_distances = restored.search(vectors[:3], top_k=5)
    np.testing.assert_array_equal(new_ids, ids)
    np.testing.assert_allclose(new_distances, distances)
