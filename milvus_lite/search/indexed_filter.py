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

    # Hybrid inference needs the full batch. Keep the original AND so a
    # Python fallback can short-circuit before evaluating excluded rows.
    expr = compiled_filter if plan.requires_full_batch else plan.residual
    needed = expr.referenced_columns
    table = seg.table.select([name for name in seg.table.column_names if name in needed])
    if plan.requires_full_batch or count == mask.size:
        return evaluate_mask(expr, table)
    # For dense matches, a vectorized Arrow scan avoids copying most rows.
    if expr.backend == "arrow" and count > mask.size // 2:
        return mask & evaluate_mask(expr, table)

    candidates = np.flatnonzero(mask)
    # A constant residual needs only the row count. Arrow cannot take rows
    # from a table with no columns.
    subset = table.take(candidates) if table.num_columns else table.slice(0, len(candidates))
    result = np.zeros_like(mask)
    result[candidates] = evaluate_mask(expr, subset)
    return result
