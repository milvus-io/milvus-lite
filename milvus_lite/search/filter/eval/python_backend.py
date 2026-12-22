"""Row-wise Python backend for filter evaluation.

Slow but flexible — used as the differential-test baseline in F1 and
as the actual fallback in F2b ($meta dynamic field) and F3 (UDFs).

NULL semantics: Kleene three-valued logic. The internal _eval_row
returns Python `bool`, `True`, `False`, or `None` (= unknown). The
top-level entry collapses None → False so the caller gets a clean
BooleanArray with no null entries.
"""

from __future__ import annotations

import functools
import json
import operator
import re
from typing import TYPE_CHECKING, Any, Optional, Union

import pyarrow as pa

from milvus_lite.search.filter.ast import (
    And,
    ArithOp,
    BoolLit,
    CmpOp,
    FieldRef,
    FloatLit,
    GeometryOp,
    GeometryDWithinOp,
    GeometryIsValidOp,
    InOp,
    IntLit,
    IntervalLit,
    IsNullOp,
    LikeOp,
    ListLit,
    MetaAccess,
    PathAccess,
    Not,
    Or,
    StringLit,
    TimestampLit,
    TextMatchOp,
    ArrayContainsOp,
    ArrayLengthOp,
)
from milvus_lite.schema.timestamptz import (
    interval_micros_to_timedelta,
    micros_to_utc_datetime,
)

if TYPE_CHECKING:
    from milvus_lite.search.filter.semantic import CompiledExpr


_CMP_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<":  operator.lt,
    "<=": operator.le,
    ">":  operator.gt,
    ">=": operator.ge,
}

# Phase F2a — arithmetic
_ARITH_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def _like_to_regex(pattern: str) -> "re.Pattern[str]":
    """Translate a SQL LIKE pattern to a Python regex (anchored).

    Wildcards:
        '%' → '.*'
        '_' → '.'
    All other characters are regex-escaped. Escape character support
    (e.g. `\\%` for a literal %) is deferred to F3.
    """
    out: list[str] = []
    for ch in pattern:
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
    return re.compile("^" + "".join(out) + "$", re.DOTALL)


# Cache compiled LIKE patterns to avoid recompiling per row.
# Use functools.lru_cache to bound memory in long-running processes.
@functools.lru_cache(maxsize=1024)
def _get_like_regex(pattern: str) -> "re.Pattern[str]":
    return _like_to_regex(pattern)


def collect_referenced_columns(node) -> set[str]:
    """Collect physical columns across every dataclass AST node."""
    from dataclasses import fields, is_dataclass
    if isinstance(node, FieldRef):
        return {node.name}
    if isinstance(node, MetaAccess):
        return {"$meta"}
    children = node if isinstance(node, tuple) else (
        tuple(getattr(node, f.name) for f in fields(node)) if is_dataclass(node) else ()
    )
    return set().union(*(collect_referenced_columns(child) for child in children))


def evaluate_python(
    compiled: "CompiledExpr",
    data: Union[pa.Table, pa.RecordBatch],
) -> pa.BooleanArray:
    """Row-wise interpreter. Returns BooleanArray of length data.num_rows.

    None (Kleene unknown) at the top level becomes False (no row matches).
    """
    if isinstance(data, pa.RecordBatch):
        data = pa.Table.from_batches([data])

    if data.num_rows == 0:
        return pa.array([], type=pa.bool_())
    needed = collect_referenced_columns(compiled.ast)
    selected = [name for name in data.column_names if name in needed]
    if not selected:
        return pa.array([bool(_eval_row(compiled.ast, {}))] * data.num_rows, type=pa.bool_())
    rows = data.select(selected).to_pylist()
    out = [False] * len(rows)
    for i, row in enumerate(rows):
        result = _eval_row(compiled.ast, row)
        if result is None:
            out[i] = False
        else:
            out[i] = bool(result)
    return pa.array(out, type=pa.bool_())


def _eval_row(node, row: dict) -> Any:
    """Evaluate a single AST node against a single row dict.

    Returns:
        - Python int / float / str / bool for literals and field refs
        - True / False for boolean operations
        - None for Kleene "unknown" (e.g., comparing a NULL field)
    """
    if isinstance(node, IntLit):
        return node.value
    if isinstance(node, FloatLit):
        return node.value
    if isinstance(node, StringLit):
        return node.value
    if isinstance(node, BoolLit):
        return node.value
    if isinstance(node, TimestampLit):
        return micros_to_utc_datetime(node.value)
    if isinstance(node, IntervalLit):
        return interval_micros_to_timedelta(node.value)

    if isinstance(node, FieldRef):
        return row.get(node.name)

    if isinstance(node, CmpOp):
        left = _eval_row(node.left, row)
        right = _eval_row(node.right, row)
        if left is None or right is None:
            return None  # NULL propagation (Kleene)
        try:
            return _CMP_OPS[node.op](left, right)
        except TypeError:
            # Cross-type comparison at runtime — fall back to None.
            # (Should not happen if semantic.py did its job, but robust.)
            return None

    if isinstance(node, InOp):
        val = _eval_row(node.field, row)
        if val is None:
            return None  # NULL propagation (Kleene logic)
        members = {_eval_row(el, row) for el in node.values.elements}
        result = val in members
        return (not result) if node.negate else result

    if isinstance(node, And):
        # Kleene AND:
        #   any False → False
        #   else any None → None
        #   else True
        seen_null = False
        for op in node.operands:
            r = _eval_row(op, row)
            if r is False:
                return False
            if r is None:
                seen_null = True
        return None if seen_null else True

    if isinstance(node, Or):
        # Kleene OR:
        #   any True  → True
        #   else any None → None
        #   else False
        seen_null = False
        for op in node.operands:
            r = _eval_row(op, row)
            if r is True:
                return True
            if r is None:
                seen_null = True
        return None if seen_null else False

    if isinstance(node, Not):
        r = _eval_row(node.operand, row)
        if r is None:
            return None
        return not r

    # ── Phase F2a ───────────────────────────────────────────────
    if isinstance(node, ArithOp):
        left = _eval_row(node.left, row)
        right = _eval_row(node.right, row)
        if left is None or right is None:
            return None
        try:
            return _ARITH_OPS[node.op](left, right)
        except (TypeError, ZeroDivisionError):
            return None

    if isinstance(node, LikeOp):
        value = _eval_row(node.value, row)
        if value is None:
            return None
        if not isinstance(value, str):
            return False
        regex = _get_like_regex(node.pattern.value)
        return regex.match(value) is not None

    if isinstance(node, IsNullOp):
        # The operand may be a FieldRef, PathAccess, or MetaAccess; all
        # three evaluate missing data to None, so a missing column value,
        # a missing JSON key, and an explicit JSON null all count as
        # null — matching the server for IS NULL and exists alike.
        val = _eval_row(node.field, row)
        is_null = val is None
        return (not is_null) if node.negate else is_null

    # ── Phase F2b: $meta dynamic field access ───────────────────
    if isinstance(node, MetaAccess):
        meta_str = row.get("$meta")
        if meta_str is None:
            return None
        # The $meta column may be a pre-parsed dict (in test fixtures)
        # or a JSON string (the production wal/parquet representation).
        if isinstance(meta_str, dict):
            return meta_str.get(node.key)
        if not isinstance(meta_str, str):
            return None
        try:
            d = json.loads(meta_str)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not isinstance(d, dict):
            return None
        return d.get(node.key)

    if isinstance(node, PathAccess):
        value = _eval_row(node.base, row)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
        for part in node.path:
            if isinstance(part, str):
                if not isinstance(value, dict):
                    return None
                value = value.get(part)
            else:
                if not isinstance(value, (list, tuple)):
                    return None
                if part < 0 or part >= len(value):
                    return None
                value = value[part]
            if value is None:
                return None
        return value

    # ── Phase 11.6: text_match ──────────────────────────────────
    if isinstance(node, TextMatchOp):
        field_val = row.get(node.field.name)
        if field_val is None or not isinstance(field_val, str):
            return False
        # Tokenize both field value and query using StandardAnalyzer
        from milvus_lite.analyzer.standard import StandardAnalyzer
        analyzer = StandardAnalyzer()
        doc_tokens = set(analyzer.tokenize(field_val))
        query_tokens = set(analyzer.tokenize(node.query.value))
        if not query_tokens:
            return False
        # OR logic: match if any query token is in doc tokens
        return bool(doc_tokens & query_tokens)

    # ── Geometry functions ──────────────────────────────────────
    if isinstance(node, GeometryOp):
        field_val = row.get(node.field.name)
        if field_val is None:
            return False
        from milvus_lite.schema.geometry import (
            geometry_contains,
            geometry_intersects,
            geometry_within,
        )
        try:
            if node.op == "geometry_contains":
                return geometry_contains(field_val, node.geometry.value)
            if node.op == "geometry_within":
                return geometry_within(field_val, node.geometry.value)
            if node.op == "geometry_intersects":
                return geometry_intersects(field_val, node.geometry.value)
        except Exception:
            return False
        return False

    if isinstance(node, GeometryIsValidOp):
        field_val = row.get(node.field.name)
        if field_val is None:
            return False
        from milvus_lite.schema.geometry import geometry_is_valid
        return geometry_is_valid(field_val)

    if isinstance(node, GeometryDWithinOp):
        field_val = row.get(node.field.name)
        if field_val is None:
            return False
        from milvus_lite.schema.geometry import geometry_dwithin
        try:
            return geometry_dwithin(
                field_val,
                node.geometry.value,
                float(node.distance.value),
            )
        except Exception:
            return False

    # ── Array functions ─────────────────────────────────────────
    if isinstance(node, ArrayContainsOp):
        arr = _eval_row(node.value, row)
        if isinstance(arr, str):
            try:
                arr = json.loads(arr)
            except (json.JSONDecodeError, TypeError, ValueError):
                return False
        if arr is None or not isinstance(arr, (list, tuple)):
            return False
        if node.mode == "any_one":
            # array_contains(field, single_value)
            target = _eval_row(node.values, row)
            return target in arr
        # array_contains_all / array_contains_any with list
        if isinstance(node.values, ListLit):
            targets = [_eval_row(e, row) for e in node.values.elements]
        else:
            v = _eval_row(node.values, row)
            targets = v if isinstance(v, (list, tuple)) else [v]
        if node.mode == "all":
            return all(t in arr for t in targets)
        # mode == "any"
        return any(t in arr for t in targets)

    if isinstance(node, ArrayLengthOp):
        arr = _eval_row(node.value, row)
        if isinstance(arr, str):
            try:
                arr = json.loads(arr)
            except (json.JSONDecodeError, TypeError, ValueError):
                return 0
        if arr is None or not isinstance(arr, (list, tuple)):
            return 0
        return len(arr)

    raise TypeError(f"unknown AST node: {type(node).__name__}")
