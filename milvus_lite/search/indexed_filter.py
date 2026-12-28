"""Helpers for scalar-index-backed filter evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from milvus_lite.index.scalar import IndexedFilterPlan, PartialIndexedFilterPlan
    from milvus_lite.search.filter.semantic import CompiledExpr
    from milvus_lite.storage.segment import Segment


# Bound the number of JSON values materialized in Python at once.
_RESIDUAL_BATCH_ROWS = 8192


def evaluate_segment_filter(
    seg: "Segment",
    compiled_filter: "CompiledExpr",
    indexed_filter_plan: Optional[Union["IndexedFilterPlan", "PartialIndexedFilterPlan"]],
) -> np.ndarray:
    from milvus_lite.index.scalar import PartialIndexedFilterPlan
    from milvus_lite.search.filter import evaluate_mask

    plan = indexed_filter_plan
    if plan is None:
        return evaluate_mask(compiled_filter, seg.table)

    # release() clears the segment's mapping in place. Pin the same index
    # references for the availability check and the lookup.
    indexes = seg.scalar_indexes.copy()
    if not plan.required_fields <= indexes.keys():
        return evaluate_mask(compiled_filter, seg.table)
    if not isinstance(plan, PartialIndexedFilterPlan):
        return plan.evaluate(indexes).astype(bool, copy=False)

    mask = plan.indexed_plan.evaluate(indexes)
    if not mask.any():
        return mask

    # Filter projected batches independently. A table-wide take() can
    # concatenate the entire chunked JSON column before gathering rows.
    needed = plan.residual.referenced_columns
    table = seg.table.select([name for name in seg.table.column_names if name in needed])
    if not table.num_columns:
        return evaluate_mask(compiled_filter, seg.table)

    result = np.zeros_like(mask)
    offset = 0
    for batch in table.to_batches(max_chunksize=_RESIDUAL_BATCH_ROWS):
        end = offset + batch.num_rows
        selected = mask[offset:end]
        output = result[offset:end]
        offset = end
        if not selected.any():
            continue
        if selected.all():
            output[:] = evaluate_mask(plan.residual, batch)
        else:
            output[selected] = evaluate_mask(plan.residual, batch.filter(selected))
    return result
