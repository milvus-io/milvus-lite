"""Helpers for scalar-index-backed filter evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from milvus_lite.index.scalar import IndexedFilterPlan, PartialIndexedFilterPlan
    from milvus_lite.search.filter.semantic import CompiledExpr
    from milvus_lite.storage.segment import Segment


def evaluate_segment_filter(
    seg: "Segment",
    compiled_filter: "CompiledExpr",
    indexed_filter_plan: Optional[Union["IndexedFilterPlan", "PartialIndexedFilterPlan"]],
) -> np.ndarray:
    from milvus_lite.index.scalar import PartialIndexedFilterPlan
    from milvus_lite.search.filter import evaluate_mask

    plan = indexed_filter_plan
    if plan is None or not plan.required_fields <= seg.scalar_indexes.keys():
        return evaluate_mask(compiled_filter, seg.table)
    if not isinstance(plan, PartialIndexedFilterPlan):
        return plan.evaluate(seg.scalar_indexes).astype(bool, copy=False)

    mask = plan.indexed_plan.evaluate(seg.scalar_indexes)
    count = np.count_nonzero(mask)
    if not count:
        return mask

    # Project before take() so vectors and unrelated columns are never copied.
    needed = plan.residual.referenced_columns
    table = seg.table.select([name for name in seg.table.column_names if name in needed])
    if not table.num_columns:
        return evaluate_mask(compiled_filter, seg.table)
    if count == mask.size:
        return evaluate_mask(plan.residual, table)

    candidates = np.flatnonzero(mask)
    result = np.zeros_like(mask)
    result[candidates] = evaluate_mask(plan.residual, table.take(candidates))
    return result
