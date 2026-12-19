"""NT-RW-GAT-02 (EX-L-01, EX-L-11): one canonical scenario ``get_steps(self, context)`` signature.

Every scenario agent under ``platform_proofs/scenarios`` and ``agents`` declares ``get_steps`` with
exactly one argument besides ``self``, the execution context. The pre-context ``get_steps(self)`` form
only survives as a deprecation path in ``resolve_eval_scenario_steps``; no in-tree agent may use it.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import pytest
from intergrax.contracts.evaluation_contracts import resolve_eval_scenario_steps
from tests.unit.architecture.rw_gates_scan_files import scanned_python_files

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_ROOTS = ("platform_proofs/scenarios", "agents")


def _get_steps_defs() -> list[tuple[str, int, list[str], str]]:
    found: list[tuple[str, int, list[str], str]] = []
    for path in sorted(scanned_python_files(_REPO)):
        rel = path.relative_to(_REPO).as_posix()
        if not rel.startswith(tuple(f"{root}/" for root in _ROOTS)) or "/tests/" in rel:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "get_steps":
                args = node.args
                names = [a.arg for a in (*args.posonlyargs, *args.args)]
                names = [n for n in names if n != "self"]
                extra = [a.arg for a in args.kwonlyargs]
                params = [a for a in (*args.posonlyargs, *args.args) if a.arg != "self"]
                annotation = ast.unparse(params[0].annotation) if len(params) == 1 and params[0].annotation else ""
                found.append((rel, node.lineno, names + extra, annotation))
    return found


def test_scan_is_not_vacuous() -> None:
    assert _get_steps_defs(), "no scenario get_steps definition found: the scan roots are wrong"


def test_every_scenario_agent_uses_the_canonical_get_steps_signature() -> None:
    drift = [f"{rel}:{line} get_steps{tuple(names)}" for rel, line, names, _ in _get_steps_defs() if len(names) != 1]
    assert not drift, "get_steps must be get_steps(self, context): " + "; ".join(drift)


def test_resolver_does_not_take_the_deprecation_path_for_scenario_agents() -> None:
    from platform_proofs.scenarios.indirect_prompt_injection.application.agent import OrderAssistantAgent

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        steps = resolve_eval_scenario_steps(OrderAssistantAgent.__new__(OrderAssistantAgent), object())  # type: ignore[arg-type]
    assert steps


def test_every_scenario_get_steps_context_is_typed_runtime_execution_context() -> None:
    """The resolver passes a ``RuntimeExecutionContext`` (``EvalScenarioStepSource`` protocol)."""
    drift = [
        f"{rel}:{line} context: {annotation or '<missing>'}"
        for rel, line, _, annotation in _get_steps_defs()
        if annotation != "RuntimeExecutionContext"
    ]
    assert not drift, "get_steps context must be annotated RuntimeExecutionContext: " + "; ".join(drift)
