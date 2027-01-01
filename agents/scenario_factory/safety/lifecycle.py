# © Artur Czarnecki. All rights reserved.

"""Every generated agent contract is non-production, declared and at run time.

``AgentContract.lifecycle_state`` defaults to ``PRODUCTION`` and the platform authoring
base builds the runtime contract without it. A generated agent class therefore has to
define ``get_contract`` itself; inheriting the platform default is refused.
"""

from __future__ import annotations

import ast

from .escalation import NON_PRODUCTION_STATES
from .results import Finding
from .snapshot import TreeSnapshot
from .syntax import annotation_nodes, call_functions, dotted, import_bindings, qualified, rebound_platform_names

_PREFIX = "sfx.safety.lifecycle."
_AGENT_BASE_PACKAGE = "intergrax.agents."
_CONTRACT = "AgentContract"
_BUILDER = "build_agent_contract"
_PLATFORM_NAMES = frozenset({_CONTRACT, "AgentLifecycleState"})


def _finding(code: str, path: str, line: int, detail: str) -> Finding:
    return Finding(code=_PREFIX + code, path=path, line=line, detail=detail)


def _declares_non_production(call: ast.Call) -> bool:
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        return False
    values = {keyword.arg: keyword.value for keyword in call.keywords}
    eligible = values.get("production_eligible")
    if eligible is not None and not (isinstance(eligible, ast.Constant) and eligible.value is False):
        return False
    state = dotted(values.get("lifecycle_state", ast.Constant(None))).split(".")
    return len(state) == 2 and state[0] == "AgentLifecycleState" and state[1] in NON_PRODUCTION_STATES


def _contract_call_findings(path: str, tree: ast.Module) -> list[Finding]:
    bindings = import_bindings(tree)
    annotations = annotation_nodes(tree)
    callees = call_functions(tree)
    findings = [
        _finding("contract_state", path, line, f"{name} is not the one of the platform")
        for line, name in rebound_platform_names(tree, _PLATFORM_NAMES)
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and qualified(node.func, bindings).endswith(_CONTRACT):
            if not _declares_non_production(node):
                detail = "AgentContract needs a literal non-production lifecycle_state"
                findings.append(_finding("contract_state", path, node.lineno, detail))
        elif (
            isinstance(node, (ast.Name, ast.Attribute))
            and qualified(node, bindings).endswith(_CONTRACT)
            and id(node) not in callees
            and id(node) not in annotations
        ):
            detail = "AgentContract is only constructed directly or used as an annotation"
            findings.append(_finding("contract_indirection", path, node.lineno, detail))
    return findings


def _returns_contract(function: ast.FunctionDef, bindings: dict[str, str], local: frozenset[str]) -> bool:
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
        return False
    call = body[0].value
    name = qualified(call.func, bindings)
    if name.startswith("intergrax.") and name.endswith(f".{_CONTRACT}"):
        return _declares_non_production(call)
    own = name.startswith(".") or name.split(".")[0] in local
    return own and name.endswith(f".contract.{_BUILDER}") and not call.args and not call.keywords


def _rebinds_builder(tree: ast.Module) -> bool:
    return any(
        (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == _BUILDER)
        or (isinstance(node, ast.Name) and node.id == _BUILDER and isinstance(node.ctx, ast.Store))
        for node in ast.walk(tree)
    )


def _agent_classes(snapshot: TreeSnapshot) -> list[tuple[str, ast.ClassDef, bool]]:
    """``(path, class, derives a platform agent directly)`` of the generated agent classes."""
    classes: list[tuple[str, ast.ClassDef, list[str]]] = []
    for path, tree in sorted(snapshot.modules.items()):
        bindings = import_bindings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [qualified(b.value if isinstance(b, ast.Subscript) else b, bindings) for b in node.bases]
                classes.append((path, node, bases))

    def _platform(base: str) -> bool:
        return base.startswith(_AGENT_BASE_PACKAGE) and base.endswith("Agent")

    agents = {node.name for _, node, bases in classes if any(map(_platform, bases))}
    while True:
        more = {node.name for _, node, bases in classes if any(b.rsplit(".", 1)[-1] in agents for b in bases)}
        if more <= agents:
            break
        agents |= more
    return [(path, node, any(map(_platform, bases))) for path, node, bases in classes if node.name in agents]


def _class_findings(snapshot: TreeSnapshot) -> list[Finding]:
    findings: list[Finding] = []
    for path, node, direct in _agent_classes(snapshot):
        bindings = import_bindings(snapshot.modules[path])
        defined = [
            item
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "get_contract"
        ]
        assigned = any(
            isinstance(item, ast.Name) and item.id == "get_contract" and isinstance(item.ctx, ast.Store)
            for item in ast.walk(node)
        )
        if not path.endswith("/contract.py") and _rebinds_builder(snapshot.modules[path]):
            findings.append(_finding("runtime_contract", path, node.lineno, f"{_BUILDER} is redefined"))
        if assigned or (direct and not defined):
            detail = f"{node.name} inherits a runtime contract whose lifecycle_state defaults to PRODUCTION"
            findings.append(_finding("runtime_contract", path, node.lineno, detail))
        for function in defined:
            if not isinstance(function, ast.FunctionDef) or function.decorator_list:
                findings.append(_finding("runtime_contract", path, function.lineno, "get_contract must be plain"))
            elif not _returns_contract(function, bindings, snapshot.local_packages):
                detail = "get_contract must return build_agent_contract() or a non-production AgentContract"
                findings.append(_finding("runtime_contract", path, function.lineno, detail))
    return findings


def _package_findings(snapshot: TreeSnapshot) -> list[Finding]:
    """Every generated agent package declares its contract."""
    packages = {
        name.split("/")[1] for name in snapshot.python_files if name.startswith("agents/") and name.count("/") > 1
    }
    findings: list[Finding] = []
    for package in sorted(packages):
        path = f"agents/{package}/contract.py"
        tree = snapshot.modules.get(path)
        builder = None
        if tree is not None:
            builder = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == _BUILDER), None)
        if tree is None or builder is None:
            findings.append(_finding("contract_missing", path, 0, f"no {_BUILDER}() for this agent package"))
        elif not _returns_contract(builder, import_bindings(tree), snapshot.local_packages):
            detail = f"{_BUILDER}() must return one non-production AgentContract"
            findings.append(_finding("contract_state", path, builder.lineno, detail))
    return findings


def lifecycle_findings(snapshot: TreeSnapshot) -> list[Finding]:
    findings = list(snapshot.parse_findings)
    for path, tree in sorted(snapshot.modules.items()):
        findings.extend(_contract_call_findings(path, tree))
    findings.extend(_class_findings(snapshot))
    findings.extend(_package_findings(snapshot))
    return findings
