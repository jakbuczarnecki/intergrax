# © Artur Czarnecki. All rights reserved.

"""Annotations that could hide code: a reader of types evaluates a text it finds in one.

A type is written with names, subscripts, ``|`` and texts that hold the same. Every name is followed through the
modules of the package to an import from outside, a class, a type variable or the value it was given; a name bound
in any other way or nowhere counts as a fault, and so does a call. The choices of ``Literal`` and what follows the
type in ``Annotated`` are values.

A class whose annotations name something that is not there yet is completed at its first use, and pydantic then
takes the names of whoever uses it first. So every binding in the package of a name such a class uses is followed,
also one local to a function.
"""

from __future__ import annotations

import ast
import builtins
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum

from .syntax import dotted

_TYPING = ("typing.", "typing_extensions.")
_BUILTINS = frozenset(dir(builtins))
_LITERAL = frozenset(f"{module}Literal" for module in _TYPING)
_ANNOTATED = frozenset(f"{module}Annotated" for module in _TYPING)
_PARAMETERS = frozenset(f"{module}ParamSpec" for module in _TYPING)
_NEW_TYPES = _PARAMETERS | {f"{module}{name}" for module in _TYPING for name in ("TypeVar", "NewType", "TypeVarTuple")}
#: ``conlist(int, min_length=1)``: the first argument is a type.
_COLLECTIONS = frozenset({"pydantic.conlist", "pydantic.conset", "pydantic.confrozenset"})
#: Calls whose result is a class or the description of a field, never a text.
_NO_TEXT_CALLS = frozenset(
    {"collections.namedtuple", "enum.Enum", "enum.IntEnum", "enum.StrEnum", "enum.Flag", "enum.IntFlag",
     "pydantic.Field", "dataclasses.field", "pydantic.conint", "pydantic.confloat", "pydantic.constr",
     "pydantic.conbytes", "pydantic.condecimal", "pydantic.condate"}
)  # fmt: skip
#: ``TypedDict("T", {"a": int})`` and ``NamedTuple("N", [("a", int)])``: the types of the fields are in the second part.
_FIELD_CALLS = frozenset(f"{module}{name}" for module in _TYPING for name in ("TypedDict", "NamedTuple"))
_ENUMS = frozenset({"enum.Enum", "enum.IntEnum", "enum.StrEnum", "enum.Flag", "enum.IntFlag"})
#: They return the class or the function they were given, or a class made from it.
_TYPE_DECORATORS = (*_TYPING, "pydantic.", "dataclasses.", "enum.", "abc.", "intergrax.")
_MEMBER_DECORATORS = frozenset(
    {"builtins.property", "builtins.staticmethod", "builtins.classmethod", "functools.total_ordering",
     "functools.cached_property", "functools.cache", "functools.lru_cache", "functools.wraps"}
)  # fmt: skip
#: They evaluate the text in their brackets.
_GENERICS = (*_TYPING, "pydantic.")
_MAX_STEPS = 8

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class _Kind(Enum):
    IMPORT = "import"
    CLASS = "class"
    FUNCTION = "function"
    TYPE_VARIABLE = "type_variable"
    VALUE = "value"
    UNKNOWN = "unknown"


@dataclass(eq=False)
class _Scope:
    parent: _Scope | None = None
    names: dict[str, list[_Binding]] = field(default_factory=dict)
    in_function: bool = False
    #: The line of the class whose body it is; 0 for a class made in a function.
    class_line: int | None = None
    #: The line on which the statement of that class stands, also in a function.
    line: int = 0
    #: The line from which a name of this function or class is surely there.
    ready: dict[str, int] = field(default_factory=dict)

    def find(self, name: str) -> list[_Binding]:
        """Every binding of the name in this scope and the ones around it."""
        found: list[_Binding] = []
        scope: _Scope | None = self
        while scope is not None:
            found.extend(scope.names.get(name, ()))
            scope = scope.parent
        return found

    def root(self) -> _Scope:
        scope = self
        while scope.parent is not None:
            scope = scope.parent
        return scope


@dataclass(eq=False)
class _Binding:
    kind: _Kind
    #: The scope the binding stands in; of a class and a function the one that also holds its type variables.
    scope: _Scope
    target: str = ""
    value: ast.expr | None = None
    definition: ast.ClassDef | _FunctionNode | None = None
    body: _Scope | None = None


@dataclass(eq=False)
class _Module:
    package: str
    scope: _Scope = field(default_factory=_Scope)
    #: Names a function gives a value outside itself.
    outer_names: set[str] = field(default_factory=set)
    #: ``(line, expression, scope)`` of everything read as a type.
    types: list[tuple[int, ast.expr, _Scope]] = field(default_factory=list)
    subscripts: list[tuple[ast.Subscript, _Scope]] = field(default_factory=list)
    patterns: dict[int, _Scope] = field(default_factory=dict)
    written: list[tuple[ast.Attribute, _Scope]] = field(default_factory=list)
    #: Every binding of a name, wherever it stands.
    bound: dict[str, list[_Binding]] = field(default_factory=dict)
    #: The line from which a name of the module is surely there.
    ready: dict[str, int] = field(default_factory=dict)
    #: Names that are taken away somewhere, so none of them is surely there.
    deleted: set[str] = field(default_factory=set)

    def bind(self, name: str, binding: _Binding, scope: _Scope) -> None:
        self.bound.setdefault(name, []).append(binding)
        scope.names.setdefault(name, []).append(binding)
        if name in self.outer_names and scope is not self.scope:
            self.scope.names.setdefault(name, []).append(binding)

    def unknown(self, name: str, scope: _Scope) -> None:
        self.bind(name, _Binding(_Kind.UNKNOWN, scope), scope)

    def read(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                self.outer_names.update(node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                self.deleted.add(node.id)
        self.ready = self._surely_bound(tree.body)
        pending: list[tuple[ast.AST, _Scope]] = [(tree, self.scope)]
        while pending:
            node, scope = pending.pop()
            pending.extend(self._visit(node, scope))

    def _surely_bound(self, statements: list[ast.stmt]) -> dict[str, int]:
        ready: dict[str, int] = {}
        for statement in statements:
            for name in _names_bound_by(statement):
                if name not in self.deleted:
                    ready.setdefault(name, statement.lineno)
        return ready

    def _visit(self, node: ast.AST, scope: _Scope) -> Iterator[tuple[ast.AST, _Scope]]:
        """Record what the node binds and annotates; what is left to read is returned with its scope."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from self._function(node, scope)
            return
        if isinstance(node, ast.ClassDef):
            yield from self._class(node, scope)
            return
        if isinstance(node, ast.Lambda):
            inner = _Scope(scope, in_function=True)
            self._parameters(node.args, inner)
            yield node.body, inner
            yield from ((default, scope) for default in (*node.args.defaults, *node.args.kw_defaults) if default)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.bind(target.id, _Binding(_Kind.VALUE, scope, value=node.value), scope)
                else:
                    yield target, scope
            yield node.value, scope
            return
        if isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            if isinstance(node, ast.AnnAssign):
                self.types.append((node.lineno, node.annotation, scope))
            if node.value is not None:
                if isinstance(node.target, ast.Name):
                    self.bind(node.target.id, _Binding(_Kind.VALUE, scope, value=node.value), scope)
                yield node.value, scope
            if not isinstance(node.target, ast.Name):
                yield node.target, scope
            return
        if isinstance(node, ast.TypeAlias):
            inner = self._type_variables(node.type_params, scope)
            self.bind(node.name.id, _Binding(_Kind.VALUE, inner, value=node.value), scope)
            yield node.value, inner
            return
        if isinstance(node, ast.comprehension):
            # Its names end with it, and nothing inside it is annotated; a class can be used there.
            for part in ast.walk(node.target):
                if isinstance(part, ast.Name):
                    own = _Scope(scope)
                    self.unknown(part.id, own)
            yield node.iter, scope
            yield from ((test, scope) for test in node.ifs)
            yield from ((part, scope) for part in ast.walk(node.target) if isinstance(part, ast.Attribute))
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                target = f"{self._absolute(node)}.{alias.name}"
                self.bind(alias.asname or alias.name, _Binding(_Kind.IMPORT, scope, target=target), scope)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                target = alias.name if alias.asname else root
                self.bind(alias.asname or root, _Binding(_Kind.IMPORT, scope, target=target), scope)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            self.unknown(node.name, scope)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            self.unknown(node.rest, scope)
        elif isinstance(node, ast.MatchClass):
            self.patterns[id(node)] = scope
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            self.unknown(node.id, scope)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            self.written.append((node, scope))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            self.subscripts.append((node, scope))
        yield from ((child, scope) for child in ast.iter_child_nodes(node))

    def _absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        parts = self.package.split(".")
        parts = parts[: len(parts) - (node.level - 1)]
        return ".".join([*parts, node.module] if node.module else parts)

    def _type_variables(self, parameters: list[ast.type_param], scope: _Scope) -> _Scope:
        inner = _Scope(scope)
        for parameter in parameters:
            if isinstance(parameter, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
                self.bind(parameter.name, _Binding(_Kind.TYPE_VARIABLE, inner), inner)
            if isinstance(parameter, ast.TypeVar) and parameter.bound is not None:
                self.types.append((parameter.lineno, parameter.bound, inner))
        return inner

    def _parameters(self, arguments: ast.arguments, body: _Scope) -> list[ast.arg]:
        found = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        found.extend(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None)
        for argument in found:
            self.unknown(argument.arg, body)
        return found

    def _function(self, node: _FunctionNode, scope: _Scope) -> Iterator[tuple[ast.AST, _Scope]]:
        outer = self._type_variables(node.type_params, scope)
        body = _Scope(outer, in_function=True, ready=self._surely_bound(node.body))
        self.bind(node.name, _Binding(_Kind.FUNCTION, outer, definition=node), scope)
        for argument in self._parameters(node.args, body):
            if argument.annotation is not None:
                self.types.append((argument.lineno, argument.annotation, outer))
        if node.returns is not None:
            self.types.append((node.lineno, node.returns, outer))
        outside = (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults)
        yield from ((expression, scope) for expression in outside if expression is not None)
        yield from ((statement, body) for statement in node.body)

    def _class(self, node: ast.ClassDef, scope: _Scope) -> Iterator[tuple[ast.AST, _Scope]]:
        outer = self._type_variables(node.type_params, scope)
        body = _Scope(
            outer,
            in_function=scope.in_function,
            class_line=0 if scope.in_function else node.lineno,
            line=node.lineno,
            ready=self._surely_bound(node.body),
        )
        self.bind(node.name, _Binding(_Kind.CLASS, outer, definition=node, body=body), scope)
        for base in node.bases:
            if isinstance(base, ast.Subscript):
                self.types.append((node.lineno, base, outer))
        outside = (*node.bases, *(keyword.value for keyword in node.keywords), *node.decorator_list)
        yield from ((expression, outer) for expression in outside)
        yield from ((statement, body) for statement in node.body)


def _names_bound_by(statement: ast.stmt) -> list[str]:
    """The names a statement of the module itself surely binds."""
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name.split(".")[0] for alias in statement.names]
    if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return [statement.name]
    if isinstance(statement, ast.TypeAlias):
        return [statement.name.id]
    targets = statement.targets if isinstance(statement, ast.Assign) else []
    if isinstance(statement, ast.AnnAssign) and statement.value is not None:
        targets = [statement.target]
    return [target.id for target in targets if isinstance(target, ast.Name)]


@dataclass(eq=False)
class _Part:
    """One expression read as a type; ``in_text`` when it stood in a text, where a call runs as it is read."""

    line: int
    expression: ast.expr
    scope: _Scope
    in_text: bool = False
    #: The body of the class that has the annotation.
    home: _Scope | None = None


class PackageTypes:
    """The names of every module of one package, followed from module to module."""

    def __init__(self, trees: Mapping[str, ast.Module]) -> None:
        self._modules: dict[str, _Module] = {}
        self._by_name: dict[str, _Module] = {}
        for path, tree in trees.items():
            parts = path.removesuffix(".py").split("/")
            module = self._modules[path] = _Module(package=".".join(parts[:-1]))
            module.read(tree)
            if parts[-1] == "__init__":
                parts.pop()
            self._by_name[".".join(parts)] = module
            # A package below "agents" or "applications" is imported without that folder too.
            if len(parts) > 1:
                self._by_name.setdefault(".".join(parts[1:]), module)
        self._kept: list[_Part] = []
        # Written as an attribute: of anything, of anything but "self", and of what is a class or a module.
        self._written: set[str] = set()
        self._written_outside: set[str] = set()
        self._written_shared: set[str] = set()
        written = [pair for module in self._modules.values() for pair in module.written]
        shared = {node.attr for node, scope in written if self._shared(node, scope)}
        self._written = {node.attr for node, _ in written}
        self._written_outside = {node.attr for node, _ in written if dotted(node.value) != "self"}
        self._written_shared = shared

    def _shared(self, node: ast.Attribute, scope: _Scope) -> bool:
        """Written to a class or a module, and not to one object."""
        name = dotted(node.value)
        if not name or name == "cls":
            return not isinstance(node.value, ast.Subscript)
        found = self._resolve(node.value, scope)
        return not found or any(binding.kind in (_Kind.CLASS, _Kind.IMPORT) for binding in found)

    def _own(self, parts: list[str]) -> list[tuple[_Scope, tuple[str, ...]]]:
        """The modules of the package the name leads to, with what is left of it; a package can rebind a module."""
        found: list[tuple[_Scope, tuple[str, ...]]] = []
        for length in range(len(parts), 0, -1):
            module = self._by_name.get(".".join(parts[:length]))
            if module is not None and (not found or parts[length] in module.scope.names):
                found.append((module.scope, tuple(parts[length:])))
        return found

    def _rebound(self, name: str, scope: _Scope) -> bool:
        """A module can be written from outside; "row.date = ..." says nothing of an imported ``date``."""
        while scope.parent is not None:
            scope = scope.parent
        imported = all(binding.kind is _Kind.IMPORT for binding in scope.names.get(name, ()))
        return name in (self._written_shared if imported else self._written_outside)

    def _resolve(self, expression: ast.expr, scope: _Scope) -> list[_Binding]:
        """What a name or an attribute chain can stand for; nothing for a module of the package."""
        unknown = _Binding(_Kind.UNKNOWN, scope)
        found: list[_Binding] = []
        seen: set[tuple[int, tuple[str, ...]]] = set()
        pending: list[tuple[_Binding, tuple[str, ...]]] = []

        def start(name: str, place: _Scope, rest: tuple[str, ...] = ()) -> None:
            root, *more = name.split(".")
            bindings = place.find(root)
            if bindings and self._rebound(root, place):
                found.append(unknown)
            pending.extend((binding, (*more, *rest)) for binding in bindings)
            if not bindings:
                # "__doc__" is a text of the module itself.
                known = root in _BUILTINS and not root.startswith("__")
                outside = ".".join(["builtins", root, *more, *rest])
                found.append(_Binding(_Kind.IMPORT, place, target=outside) if known else unknown)

        name = dotted(expression)
        if not name:
            return [unknown]
        start(name, scope)
        while pending:
            binding, rest = pending.pop()
            if (id(binding), rest) in seen:
                continue
            seen.add((id(binding), rest))
            inside: list[tuple[_Scope, tuple[str, ...]]] = []
            if len(rest) > _MAX_STEPS:
                found.append(unknown)
                continue
            if binding.kind is _Kind.IMPORT:
                parts = [*binding.target.split("."), *rest]
                inside = self._own(parts)
                if not inside:
                    found.append(_Binding(_Kind.IMPORT, scope, target=".".join(parts)))
                    continue
            elif binding.kind is _Kind.VALUE and binding.value is not None and dotted(binding.value):
                start(dotted(binding.value), binding.scope, rest)
                continue
            elif binding.kind is _Kind.CLASS and binding.body is not None and rest:
                inside = [(binding.body, rest)]
            elif binding.kind is _Kind.TYPE_VARIABLE and rest in (("args",), ("kwargs",)):
                found.append(binding)
                continue
            elif rest and not self._parameters_of(binding, rest):
                found.append(unknown)
                continue
            if not inside:
                found.append(binding)
            for place, (first, *others) in ((place, left) for place, left in inside if left):
                members = place.names.get(first, [])
                if not members or first in self._written:
                    found.append(unknown)
                pending.extend((member, tuple(others)) for member in members)
        return found

    def _parameters_of(self, binding: _Binding, rest: tuple[str, ...]) -> bool:
        """``P.args`` of ``P = ParamSpec("P")``."""
        return (
            rest in (("args",), ("kwargs",))
            and isinstance(binding.value, ast.Call)
            and self._is(binding.value.func, binding.scope, _PARAMETERS)
        )

    def _outside(self, expression: ast.expr, scope: _Scope) -> set[str]:
        """The full names of symbols from outside the package it can stand for; ``""`` for anything else."""
        found = self._resolve(expression, scope)
        return {binding.target if binding.kind is _Kind.IMPORT else "" for binding in found} or {""}

    def _is(self, expression: ast.expr, scope: _Scope, names: frozenset[str]) -> bool:
        return self._outside(expression, scope) <= names

    def _reads_text(self, node: ast.Subscript, scope: _Scope) -> bool:
        """A subscript outside an annotation that evaluates a text; ``Color[name]`` of an enumeration does not."""
        return any(
            binding.target.startswith(_GENERICS)
            or (
                isinstance(binding.definition, ast.ClassDef)
                and not any(self._is(base, binding.scope, _ENUMS) for base in binding.definition.bases)
            )
            for binding in self._resolve(node.value, scope)
        )

    def faults(self, path: str) -> Iterator[tuple[int, str]]:
        """``(line, fault)`` of every type of the module that could hide code."""
        module = self._modules[path]
        pending = [
            _Part(line, expression, scope, home=scope if scope.class_line is not None else None)
            for line, expression, scope in module.types
        ]
        pending.extend(
            _Part(node.lineno, node, scope) for node, scope in module.subscripts if self._reads_text(node, scope)
        )
        seen: set[tuple[int, bool, int]] = set()
        found: dict[tuple[int, str], None] = {}
        used: dict[int, dict[str, int]] = {}
        unfinished: set[int] = set()
        while pending:
            part = pending.pop()
            key = (id(part.expression), part.in_text, id(part.home))
            if key in seen:
                continue
            # A text makes new nodes; the list keeps them, so that no later node gets the same identity.
            seen.add(key)
            self._kept.append(part)
            if part.home is not None and isinstance(part.expression, (ast.Name, ast.Attribute)):
                name = dotted(part.expression).partition(".")[0]
                used.setdefault(id(part.home), {}).setdefault(name, part.line)
                if not self._there(name, part, part.home, module):
                    unfinished.add(id(part.home))
            for step in self._steps(part):
                if isinstance(step, str):
                    found[(part.line, step)] = None
                else:
                    pending.append(step)
            if not pending:
                for home in unfinished:
                    pending.extend(part for name, line in used.pop(home).items() for part in self._anywhere(name, line))
                unfinished.clear()
        self._kept.clear()
        return iter(found)

    def _there(self, name: str, part: _Part, home: _Scope, module: _Module) -> bool:
        """The name is surely bound when the class is made, so the class is complete from the start."""
        if not part.in_text and part.scope.root() is not module.scope:
            return True
        scope: _Scope | None = part.scope if part.scope.root() is module.scope else home
        while scope is not None and name not in scope.names:
            scope = scope.parent
        if scope is None:
            return name in _BUILTINS
        if scope is module.scope:
            return module.ready.get(name, sys.maxsize) <= (home.class_line or 0)
        if all(binding.kind is _Kind.TYPE_VARIABLE for binding in scope.names[name]):
            return True
        if scope is home:
            return name in scope.ready
        # A text is read with the names of the block the class stands in, and with none of a block further out.
        outer = home.parent
        direct = outer is not None and not outer.names and scope is outer.parent
        return direct and scope.ready.get(name, sys.maxsize) <= home.line

    def _anywhere(self, name: str, line: int) -> Iterator[_Part]:
        """The name as every place of the package that binds it understands it."""
        for module in self._modules.values():
            for binding in module.bound.get(name, ()):
                yield _Part(line, ast.Name(name, ast.Load()), binding.scope)

    def _steps(self, part: _Part) -> Iterator[_Part | str]:
        """The types one is made of, or the fault found in it."""
        line, node, scope, in_text, home = part.line, part.expression, part.scope, part.in_text, part.home

        def inner(*expressions: ast.expr) -> Iterator[_Part]:
            return (_Part(line, expression, scope, in_text, home) for expression in expressions)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                try:
                    yield _Part(line, ast.parse(node.value.strip(), mode="eval").body, scope, True, home)
                except (SyntaxError, ValueError, RecursionError, MemoryError):
                    yield "an annotation holds a text that is no type"
        elif isinstance(node, ast.Call):
            yield from self._call(node, part)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            for binding in self._resolve(node, scope):
                yield from self._binding(binding, line, home)
            # A text of another module is read with the names of the module that has the class.
            if in_text and home is not None and scope.root() is not home.root():
                if home.find(dotted(node).partition(".")[0]):
                    yield _Part(line, node, home, in_text, home)
        elif isinstance(node, ast.Subscript):
            annotated = self._is(node.value, scope, _ANNOTATED)
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if annotated or self._is(node.value, scope, _LITERAL):
                if in_text and any(
                    isinstance(child, ast.Call) and not (annotated and self._describes(child, scope))
                    for item in items
                    for child in ast.walk(item)
                ):
                    yield "calls a function in the text of an annotation"
                if annotated:
                    yield from inner(*items[:1])
            else:
                yield from inner(node.value, *items)
        elif isinstance(node, (ast.Tuple, ast.List)):
            yield from inner(*node.elts)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            yield from inner(node.left, node.right)
        elif isinstance(node, ast.Starred):
            yield from inner(node.value)
        else:
            yield "an annotation is composed of other things than types"

    def _call(self, node: ast.Call, part: _Part) -> Iterator[_Part | str]:
        known = _NEW_TYPES | _COLLECTIONS | _NO_TEXT_CALLS | _FIELD_CALLS
        if part.in_text or not self._is(node.func, part.scope, known):
            yield "calls a function in an annotation"
        elif self._is(node.func, part.scope, _FIELD_CALLS):
            yield from self._fields(node, part)
        elif not self._is(node.func, part.scope, _NO_TEXT_CALLS):
            first = 1 if self._is(node.func, part.scope, _NEW_TYPES) else 0
            named = (None, "tp", "bound", "default", "item_type")
            types = [*node.args[first:], *(item.value for item in node.keywords if item.arg in named)]
            yield from (_Part(part.line, expression, part.scope, home=part.home) for expression in types)

    def _fields(self, node: ast.Call, part: _Part) -> Iterator[_Part | str]:
        """The types of ``TypedDict("T", {"a": int})`` and ``NamedTuple("N", [("a", int)])``."""
        types = [item.value for item in node.keywords if item.arg not in ("total", "closed")]
        for argument in node.args[1:]:
            if isinstance(argument, ast.Dict) and None not in argument.keys:
                types.extend(argument.values)
            elif isinstance(argument, (ast.List, ast.Tuple)) and all(
                isinstance(pair, (ast.List, ast.Tuple)) and len(pair.elts) == 2 for pair in argument.elts
            ):
                types.extend(pair.elts[1] for pair in argument.elts if isinstance(pair, (ast.List, ast.Tuple)))
            else:
                yield "an annotation uses a class whose fields are not written down"
        yield from (_Part(part.line, expression, part.scope, home=part.home) for expression in types)

    def _describes(self, node: ast.Call, scope: _Scope) -> bool:
        """``Field(ge=1)`` with plain values runs nothing of the package."""
        functions = self._outside(node.func, scope)
        return all(name == "pydantic.Field" or name.startswith("annotated_types.") for name in functions) and all(
            isinstance(value.operand if isinstance(value, ast.UnaryOp) else value, ast.Constant)
            for value in (*node.args, *(keyword.value for keyword in node.keywords))
        )

    def _binding(self, binding: _Binding, line: int, home: _Scope | None) -> Iterator[_Part | str]:
        if binding.kind is _Kind.UNKNOWN:
            yield "an annotation uses a name whose value is not known"
        elif binding.kind is _Kind.VALUE and binding.value is not None:
            yield _Part(line, binding.value, binding.scope, home=home)
        elif binding.definition is not None:
            decorators = [
                name
                for item in binding.definition.decorator_list
                for name in self._outside(item.func if isinstance(item, ast.Call) else item, binding.scope)
            ]
            if not all(name.startswith(_TYPE_DECORATORS) or name in _MEMBER_DECORATORS for name in decorators):
                yield "an annotation uses a name that a decorator can replace"
            if isinstance(binding.definition, ast.ClassDef) and binding.body is not None:
                if "__class_getitem__" in binding.body.names or not all(
                    keyword.arg
                    and (keyword.arg != "metaclass" or "" not in self._outside(keyword.value, binding.scope))
                    for keyword in binding.definition.keywords
                ):
                    yield "an annotation uses a class that decides itself what it stands for"
                yield from (_Part(line, base, binding.scope) for base in binding.definition.bases)

    def positional_fields(self, path: str, pattern: ast.MatchClass) -> list[str] | None:
        """The attributes ``case Point(x, y)`` can read; ``None`` when the class does not show them."""
        scope = self._modules[path].patterns[id(pattern)]
        found = self._resolve(pattern.cls, scope)
        if len(found) != 1 or not isinstance(found[0].definition, ast.ClassDef) or found[0].body is None:
            return None
        place, definition, body = found[0].scope, found[0].definition, found[0].body
        decorators = [self._outside(d.func if isinstance(d, ast.Call) else d, place) for d in definition.decorator_list]
        bases = [self._outside(base, place) for base in definition.bases]
        plain = (decorators, bases) in (([{"dataclasses.dataclass"}], []), ([], [{"typing.NamedTuple"}]))
        statements = (ast.AnnAssign, ast.Assign, ast.FunctionDef, ast.AsyncFunctionDef, ast.Expr, ast.Pass)
        if (
            not plain
            or definition.keywords
            or "__match_args__" in {*body.names, *self._written}
            or not all(isinstance(statement, statements) for statement in definition.body)
        ):
            return None
        return [
            statement.target.id
            for statement in definition.body
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
        ]
