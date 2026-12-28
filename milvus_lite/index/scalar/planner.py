"""Planner for scalar-index-covered filter expressions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional, Tuple

import numpy as np

from milvus_lite.schema.types import DataType
from milvus_lite.search.filter.ast import (
    And,
    BoolLit,
    CmpOp,
    Expr,
    FieldRef,
    FloatLit,
    InOp,
    IntLit,
    IsNullOp,
    ListLit,
    MetaAccess,
    Or,
    StringLit,
    TextMatchOp,
    TimestampLit,
)
from milvus_lite.search.filter.semantic import SEM_FLOAT, SEM_INT, CompiledExpr


@dataclass(frozen=True)
class ScalarPredicate:
    op: str
    field_name: str
    value: Any = None
    values: Tuple[Any, ...] = ()


class IndexedFilterPlan:
    required_fields: frozenset[str]

    def evaluate(self, indexes: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class PredicatePlan(IndexedFilterPlan):
    predicate: ScalarPredicate
    required_fields: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_fields", frozenset((self.predicate.field_name,)))

    def evaluate(self, indexes: dict[str, Any]) -> np.ndarray:
        return indexes[self.predicate.field_name].match(self.predicate)


@dataclass(frozen=True)
class AndPlan(IndexedFilterPlan):
    operands: Tuple[IndexedFilterPlan, ...]
    required_fields: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        fields = frozenset()
        for operand in self.operands:
            fields |= operand.required_fields
        object.__setattr__(self, "required_fields", fields)

    def evaluate(self, indexes: dict[str, Any]) -> np.ndarray:
        out = self.operands[0].evaluate(indexes).copy()
        if not out.any():
            return out
        for operand in self.operands[1:]:
            out &= operand.evaluate(indexes)
            if not out.any():
                return out
        return out


@dataclass(frozen=True)
class OrPlan(IndexedFilterPlan):
    operands: Tuple[IndexedFilterPlan, ...]
    required_fields: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        fields = frozenset()
        for operand in self.operands:
            fields |= operand.required_fields
        object.__setattr__(self, "required_fields", fields)

    def evaluate(self, indexes: dict[str, Any]) -> np.ndarray:
        out = self.operands[0].evaluate(indexes).copy()
        if out.all():
            return out
        for operand in self.operands[1:]:
            out |= operand.evaluate(indexes)
            if out.all():
                return out
        return out


_REVERSE_OP = {
    "<": ">",
    "<=": ">=",
    ">": "<",
    ">=": "<=",
    "==": "==",
    "!=": "!=",
}


@dataclass(frozen=True)
class PartialIndexedFilterPlan:
    indexed_plan: IndexedFilterPlan
    residual: CompiledExpr
    requires_full_batch: bool

    @property
    def required_fields(self) -> frozenset[str]:
        return self.indexed_plan.required_fields


def _safe_for_partial(plan: IndexedFilterPlan, compiled: CompiledExpr) -> bool:
    """Only remove predicates that agree with the original scan backend."""
    if isinstance(plan, (AndPlan, OrPlan)):
        return all(_safe_for_partial(child, compiled) for child in plan.operands)
    if not isinstance(plan, PredicatePlan):
        return False
    predicate = plan.predicate
    if predicate.op in ("is null", "is not null"):
        return True
    info = compiled.fields[predicate.field_name]
    # The index complements IN (including nulls), whereas Python propagates NULL.
    if predicate.op == "not in" and info.nullable and compiled.backend != "arrow":
        return False
    if info.sem_type == SEM_INT:
        # The index casts keys to int and searches a signed int64 array.
        values = predicate.values if predicate.op in ("in", "not in") else (predicate.value,)
        return all(isinstance(v, int) and -(2**63) <= v < 2**63 for v in values)
    if info.sem_type == SEM_FLOAT:
        # NaNs make range searches unreliable. Arrow IN also differs from
        # index keys on float32 rounding and signed zero.
        if predicate.op not in ("==", "!="):
            return False
        if isinstance(predicate.value, int):
            # Only push integer literals within the field's exact integer range.
            bits = 24 if info.dtype == DataType.FLOAT else 53
            return abs(predicate.value) <= 2**bits
    return True


def _can_subset_hybrid(node: Expr) -> bool:
    # Hybrid infers dynamic types over the entire segment. Narrowing the batch
    # can change Arrow coercion or prevent the mixed-type fallback to Python.
    if isinstance(node, (IsNullOp, TextMatchOp)):
        return True
    return isinstance(node, CmpOp) and (
        (isinstance(node.left, MetaAccess) and isinstance(node.right, StringLit))
        or (isinstance(node.right, MetaAccess) and isinstance(node.left, StringLit))
    )


def plan_indexed_filter(
    compiled: CompiledExpr, indexed_fields: Iterable[str],
) -> IndexedFilterPlan | PartialIndexedFilterPlan | None:
    indexed_fields = set(indexed_fields)
    full = _plan(compiled.ast, indexed_fields)
    if full is not None or not isinstance(compiled.ast, And):
        return full
    # Arrow validates integer-to-float casts across the original batch.
    # Taking only candidates could hide an out-of-range value.
    if compiled.backend == "arrow" and compiled.has_numeric_promotion:
        return None

    def conjuncts(node):
        if isinstance(node, And):
            for operand in node.operands:
                yield from conjuncts(operand)
        else:
            yield node

    indexed, residual = [], []
    for node in conjuncts(compiled.ast):
        plan = _plan(node, indexed_fields)
        if plan is None or not _safe_for_partial(plan, compiled):
            residual.append(node)
        else:
            indexed.append(plan)
    if not indexed:
        return None
    rest = residual[0] if len(residual) == 1 else And(tuple(residual), compiled.ast.pos)
    # Indexed predicates use only schema fields, so the residual keeps the
    # original backend and can be shared by every segment.
    return PartialIndexedFilterPlan(
        indexed[0] if len(indexed) == 1 else AndPlan(tuple(indexed)),
        replace(compiled, ast=rest),
        requires_full_batch=compiled.backend == "hybrid" and not all(
            _can_subset_hybrid(node) for node in residual
        ),
    )


def _plan(node, indexed_fields: set[str]) -> Optional[IndexedFilterPlan]:
    if isinstance(node, CmpOp):
        return _plan_cmp(node, indexed_fields)
    if isinstance(node, InOp):
        if not isinstance(node.field, FieldRef):
            return None
        if node.field.name not in indexed_fields:
            return None
        values = _literal_list(node.values)
        if values is None:
            return None
        op = "not in" if node.negate else "in"
        return PredicatePlan(ScalarPredicate(op=op, field_name=node.field.name, values=values))
    if isinstance(node, IsNullOp):
        if not isinstance(node.field, FieldRef):
            return None
        if node.field.name not in indexed_fields:
            return None
        op = "is not null" if node.negate else "is null"
        return PredicatePlan(ScalarPredicate(op=op, field_name=node.field.name))
    if isinstance(node, And):
        operands = tuple(_plan(op, indexed_fields) for op in node.operands)
        if any(op is None for op in operands):
            return None
        return AndPlan(operands)  # type: ignore[arg-type]
    if isinstance(node, Or):
        operands = tuple(_plan(op, indexed_fields) for op in node.operands)
        if any(op is None for op in operands):
            return None
        return OrPlan(operands)  # type: ignore[arg-type]
    return None


def _plan_cmp(node: CmpOp, indexed_fields: set[str]) -> Optional[IndexedFilterPlan]:
    if isinstance(node.left, FieldRef):
        field = node.left.name
        value = _literal_value(node.right)
        op = node.op
    elif isinstance(node.right, FieldRef):
        field = node.right.name
        value = _literal_value(node.left)
        op = _REVERSE_OP[node.op]
    else:
        return None
    if field not in indexed_fields or value is _UNSUPPORTED:
        return None
    return PredicatePlan(ScalarPredicate(op=op, field_name=field, value=value))


_UNSUPPORTED = object()


def _literal_value(node) -> Any:
    if isinstance(node, (IntLit, FloatLit, StringLit, BoolLit, TimestampLit)):
        return node.value
    return _UNSUPPORTED


def _literal_list(node: ListLit) -> Optional[Tuple[Any, ...]]:
    values = []
    for element in node.elements:
        value = _literal_value(element)
        if value is _UNSUPPORTED:
            return None
        values.append(value)
    return tuple(values)
