"""Planner for scalar-index-covered filter expressions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional, Tuple

import numpy as np
import pyarrow as pa

from milvus_lite.schema.types import DataType
from milvus_lite.search.filter.ast import (
    And,
    BoolLit,
    CmpOp,
    FieldRef,
    FloatLit,
    InOp,
    IntLit,
    IsNullOp,
    ListLit,
    Or,
    PathAccess,
    StringLit,
    TimestampLit,
)
from milvus_lite.search.filter.semantic import CompiledExpr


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

    @property
    def required_fields(self) -> frozenset[str]:
        return self.indexed_plan.required_fields


def plan_indexed_filter(
    compiled: CompiledExpr, indexed_fields: Iterable[str],
) -> IndexedFilterPlan | PartialIndexedFilterPlan | None:
    indexed_fields = set(indexed_fields)
    ast = compiled.ast
    full = _plan(ast, indexed_fields, compiled)
    if full is not None or compiled.backend != "python":
        return full

    # Only split a VARCHAR equality AND a declared JSON path equality.
    # Both compare strings row by row, without casts or batch type inference.
    if not isinstance(ast, And) or len(ast.operands) != 2:
        return None
    indexed = None
    residual = None
    for clause in ast.operands:
        if not isinstance(clause, CmpOp) or clause.op != "==":
            return None
        ref, literal = clause.left, clause.right
        if isinstance(ref, StringLit):
            ref, literal = literal, ref
        if not isinstance(literal, StringLit):
            return None
        if isinstance(ref, FieldRef) and compiled.fields[ref.name].dtype == DataType.VARCHAR:
            indexed = _plan_cmp(clause, indexed_fields)
        elif (
            isinstance(ref, PathAccess)
            and isinstance(ref.base, FieldRef)
            and compiled.fields[ref.base.name].dtype == DataType.JSON
        ):
            name = ref.base.name
            residual = replace(compiled, ast=clause, fields={name: compiled.fields[name]})
        else:
            return None

    if indexed is None or residual is None:
        return None
    return PartialIndexedFilterPlan(indexed, residual)


def _plan(
    node, indexed_fields: set[str], compiled: CompiledExpr,
) -> Optional[IndexedFilterPlan]:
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
        dtype = compiled.fields[node.field.name].dtype
        if values and dtype in (DataType.FLOAT, DataType.DOUBLE):
            # Arrow membership casts the value set to the column's precision.
            # Leave unsafe casts and signed zero to the scan: Python dict keys
            # cannot distinguish -0.0 from 0.0.
            target = pa.float32() if dtype == DataType.FLOAT else pa.float64()
            try:
                values = tuple(pa.array(values).cast(target).to_pylist())
            except (pa.ArrowInvalid, OverflowError):
                return None
            if 0.0 in values:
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
        operands = tuple(_plan(op, indexed_fields, compiled) for op in node.operands)
        if any(op is None for op in operands):
            return None
        return AndPlan(operands)  # type: ignore[arg-type]
    if isinstance(node, Or):
        operands = tuple(_plan(op, indexed_fields, compiled) for op in node.operands)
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
