"""Helpers for scalar-index-backed filter evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import pyarrow as pa

if TYPE_CHECKING:
    from milvus_lite.index.scalar import IndexedFilterPlan, PartialIndexedFilterPlan
    from milvus_lite.search.filter.semantic import CompiledExpr
    from milvus_lite.storage.segment import Segment


def evaluate_segment_filter(
    seg: "Segment",
    compiled_filter: "CompiledExpr",
    indexed_filter_plan: Optional[Union["IndexedFilterPlan", "PartialIndexedFilterPlan"]],
) -> np.ndarray:
    from dataclasses import replace
    from milvus_lite.index.scalar import PartialIndexedFilterPlan
    from milvus_lite.search.filter import evaluate_mask
    from milvus_lite.search.filter.eval.python_backend import collect_referenced_columns

    if indexed_filter_plan is not None:
        if indexed_filter_plan.required_fields <= seg.scalar_indexes.keys():
            if isinstance(indexed_filter_plan, PartialIndexedFilterPlan):
                candidates = np.flatnonzero(indexed_filter_plan.indexed_plan.evaluate(seg.scalar_indexes))
                result = np.zeros(seg.table.num_rows, dtype=bool)
                if not len(candidates):
                    return result
                residual = replace(compiled_filter, ast=indexed_filter_plan.residual,
                                   backend=indexed_filter_plan.residual_backend)
                needed = collect_referenced_columns(residual.ast)
                selected = [n for n in seg.table.column_names if n in needed]
                if selected:
                    residual_table = seg.table.select(selected).take(candidates)
                else:
                    residual_table = pa.table({"_row": pa.nulls(len(candidates), type=pa.bool_())})
                result[candidates] = evaluate_mask(residual, residual_table)
                return result
            return indexed_filter_plan.evaluate(seg.scalar_indexes).astype(bool, copy=False)

    return evaluate_mask(compiled_filter, seg.table)


