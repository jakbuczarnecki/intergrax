# © Artur Czarnecki. All rights reserved.

"""Bounded interpreter for one produced pure function.

Produced code is untrusted, so it is never compiled or executed by Python. Only the
listed syntax is interpreted, with a step budget and size caps. No imports, attribute
reads, classes, recursion or I/O.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

MAX_SOURCE_CHARS = 4_000
MAX_STEPS = 20_000
MAX_SIZE = 10_000
MAX_INT = 10**18

# Produced code is dynamically typed; every operation on it is guarded at run time.
Value = Any


class InterpretationError(Exception):
    """The produced code is unsupported, over budget or raised."""


class _Return(Exception):
    def __init__(self, value: Value) -> None:
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


def _bounded_range(*args: int) -> list[int]:
    produced = range(*args)
    if len(produced) > MAX_SIZE:
        raise InterpretationError("range too large")
    return list(produced)


_BUILTINS: dict[str, Callable[..., Value]] = {
    "abs": abs,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": _bounded_range,
    "sorted": sorted,
    "str": str,
    "sum": sum,
}
_METHODS: dict[type, frozenset[str]] = {
    list: frozenset({"append", "extend", "pop", "sort"}),
    dict: frozenset({"get", "items", "keys", "values"}),
    str: frozenset({"split", "strip", "lower", "upper"}),
}
_BINARY: dict[type[ast.operator], Callable[[Value, Value], Value]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Value, Value], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


def _bounded(value: Value) -> Value:
    if isinstance(value, int) and abs(value) > MAX_INT:
        raise InterpretationError("integer too large")
    if isinstance(value, (str, list, tuple, dict)) and len(value) > MAX_SIZE:
        raise InterpretationError("collection too large")
    return value


class _Frame:
    def __init__(self, names: dict[str, Value]) -> None:
        self.names = names
        self.steps = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise InterpretationError("step budget exhausted")

    def block(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self.statement(statement)

    def statement(self, node: ast.stmt) -> None:
        self.tick()
        match node:
            case ast.Return(value=value):
                raise _Return(None if value is None else self.value(value))
            case ast.Assign(targets=[target], value=value):
                self.assign(target, self.value(value))
            case ast.AugAssign(target=ast.Name(id=name), op=op, value=value):
                self.names[name] = self.binary(op, self.names[name], self.value(value))
            case ast.Expr(value=value):
                self.value(value)
            case ast.If(test=test, body=body, orelse=orelse):
                self.block(body if self.value(test) else orelse)
            case ast.While(test=test, body=body, orelse=[]):
                while self.value(test):
                    self.tick()
                    if not self.loop_body(body):
                        break
            case ast.For(target=target, iter=source, body=body, orelse=[]):
                for item in list(self.value(source)):
                    self.tick()
                    self.assign(target, item)
                    if not self.loop_body(body):
                        break
            case ast.Break():
                raise _Break
            case ast.Continue():
                raise _Continue
            case ast.Pass():
                return
            case _:
                raise InterpretationError(f"unsupported statement {type(node).__name__}")

    def loop_body(self, body: list[ast.stmt]) -> bool:
        try:
            self.block(body)
        except _Break:
            return False
        except _Continue:
            return True
        return True

    def assign(self, target: ast.expr, value: Value) -> None:
        match target:
            case ast.Name(id=name):
                self.names[name] = value
            case ast.Tuple(elts=elements):
                items = list(value)
                if len(items) != len(elements):
                    raise InterpretationError("unpack mismatch")
                for element, item in zip(elements, items, strict=True):
                    self.assign(element, item)
            case ast.Subscript(value=container, slice=index):
                self.value(container)[self.value(index)] = value
            case _:
                raise InterpretationError("unsupported assignment")

    def binary(self, op: ast.operator, left: Value, right: Value) -> Value:
        function = _BINARY.get(type(op))
        if function is None:
            raise InterpretationError("unsupported operator")
        if isinstance(op, ast.Mult) and not all(isinstance(v, (int, float)) for v in (left, right)):
            raise InterpretationError("sequence repetition is not supported")
        if isinstance(op, ast.Mod) and isinstance(left, str):
            raise InterpretationError("string formatting is not supported")
        return _bounded(function(left, right))

    def value(self, node: ast.expr) -> Value:
        self.tick()
        match node:
            case ast.Constant(value=value):
                return value
            case ast.Name(id=name):
                return self.names[name]
            case ast.BinOp(left=left, op=op, right=right):
                return self.binary(op, self.value(left), self.value(right))
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return not self.value(operand)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return -self.value(operand)
            case ast.BoolOp(op=op, values=values):
                result: Value = None
                for child in values:
                    result = self.value(child)
                    if bool(result) is isinstance(op, ast.Or):
                        break
                return result
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                current = self.value(left)
                for comparison, comparator in zip(ops, comparators, strict=True):
                    other = self.value(comparator)
                    if not _COMPARE[type(comparison)](current, other):
                        return False
                    current = other
                return True
            case ast.IfExp(test=test, body=body, orelse=orelse):
                return self.value(body if self.value(test) else orelse)
            case ast.List(elts=elements):
                return [self.value(e) for e in elements]
            case ast.Tuple(elts=elements):
                return tuple(self.value(e) for e in elements)
            case ast.Dict(keys=keys, values=values):
                return {self.value(k): self.value(v) for k, v in zip(keys, values, strict=True) if k is not None}
            case ast.Subscript(value=container, slice=ast.Slice(lower=low, upper=high, step=step)):
                bounds = [None if part is None else self.value(part) for part in (low, high, step)]
                return self.value(container)[slice(*bounds)]
            case ast.Subscript(value=container, slice=index):
                return self.value(container)[self.value(index)]
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _BUILTINS:
                return _bounded(_BUILTINS[name](*[self.value(a) for a in args]))
            case ast.Call(func=ast.Attribute(value=owner, attr=method), args=args, keywords=[]):
                target = self.value(owner)
                if method not in _METHODS.get(type(target), frozenset()):
                    raise InterpretationError(f"unsupported method {method}")
                result = getattr(target, method)(*[self.value(a) for a in args])
                _bounded(target)
                return _bounded(result)
            case _:
                raise InterpretationError(f"unsupported expression {type(node).__name__}")


def run_function(source: str, function_name: str, arguments: list[Value]) -> Value:
    """Interpret ``function_name`` from ``source`` with ``arguments``."""
    if len(source) > MAX_SOURCE_CHARS:
        raise InterpretationError("source too large")
    try:
        module = ast.parse(source)
        match module.body:
            case [ast.FunctionDef(name=name, args=signature, body=body, decorator_list=[])] if name == function_name:
                names = [a.arg for a in signature.args]
                if signature.defaults or signature.vararg or signature.kwarg or len(names) != len(arguments):
                    raise InterpretationError("unsupported signature")
            case _:
                raise InterpretationError(f"source must define exactly the function {function_name}")
        frame = _Frame(dict(zip(names, arguments, strict=True)))
        try:
            frame.block(body)
        except _Return as result:
            return result.value
        return None
    except InterpretationError:
        raise
    except Exception as exc:  # noqa: BLE001 - any failure of produced code fails the case
        raise InterpretationError(f"{type(exc).__name__} in produced code") from exc
