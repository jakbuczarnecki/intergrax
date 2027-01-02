# © Artur Czarnecki. All rights reserved.

"""How much two members of the family share, counted from the code that runs and the columns it reads.

Method: from the functions a member runs, every top-level definition of this package they name is
followed (through relative imports) until nothing new is found. Code lines are the lines of those
definitions without blank lines, comments and docstrings. Fields are the domain fields the member's
files hold. Shared is what both members reach; the whole is what either reaches.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from typing import Final

from .pack import module_text

METHOD: Final = (
    "definitions of the reconciliation package reached by name from each member's entry functions; code lines "
    "without blanks, comments and docstrings; domain fields held by each member's files; shared = intersection "
    "over union"
)

Definition = tuple[str, str]


class _Module:
    def __init__(self, text: str) -> None:
        self.lines = text.split("\n")
        self.definitions: dict[str, ast.stmt] = {}
        self.imports: dict[str, Definition] = {}
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                self.definitions[node.name] = node
            elif isinstance(node, ast.Assign):
                self.definitions.update({t.id: node for t in node.targets if isinstance(t, ast.Name)})
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                self.definitions[node.target.id] = node
            elif isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = (f"{node.module}.py", alias.name)

    def code_lines(self, node: ast.stmt) -> int:
        skipped: set[int] = set()
        for inner in ast.walk(node):
            if isinstance(inner, ast.Expr) and isinstance(inner.value, ast.Constant):
                skipped.update(range(inner.lineno, (inner.end_lineno or inner.lineno) + 1))
        decorators = node.decorator_list if isinstance(node, ast.FunctionDef | ast.ClassDef) else []
        first = min([node.lineno, *(item.lineno for item in decorators)])
        return sum(
            1
            for number in range(first, (node.end_lineno or node.lineno) + 1)
            if number not in skipped and (text := self.lines[number - 1].strip()) and not text.startswith("#")
        )


def reached(entries: Sequence[Definition], source: Callable[[str], str] = module_text) -> dict[Definition, int]:
    """Every definition reached from ``entries`` with its number of code lines."""
    modules: dict[str, _Module] = {}
    found: dict[Definition, int] = {}
    waiting = list(entries)
    while waiting:
        module_name, name = waiting.pop()
        module = modules.get(module_name)
        if module is None:
            module = modules[module_name] = _Module(source(module_name))
        if name in module.imports:
            waiting.append(module.imports[name])
            continue
        node = module.definitions.get(name)
        if node is None or (module_name, name) in found:
            continue
        found[(module_name, name)] = module.code_lines(node)
        waiting.extend((module_name, item.id) for item in ast.walk(node) if isinstance(item, ast.Name))
    return found
