"""FRZ-CTR-03 "no pseudo-contract dicts": no new untyped string-keyed mapping on the frozen contract surface.

Counted: ``dict``/``Dict``/``Mapping``/``MutableMapping`` that is bare or ``[str, Any|object]``, in a parameter,
return, annotated attribute or type alias under ``intergrax/contracts`` (the typing-ratchet surface). A mapping
with a typed value is not counted. The pinned sites are existing debt, not accepted contracts: a count may only
go down, and the pin moves with it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SURFACE = Path(__file__).resolve().parents[3] / "intergrax" / "contracts"
_MAPPINGS = frozenset({"dict", "Dict", "Mapping", "MutableMapping"})
_UNTYPED_VALUES = frozenset({"Any", "object"})

_PINNED: dict[str, int] = {
    "acp_token_metering.py": 4,
    "agent_contract_meta.py": 3,
    "agent_contract_section12.py": 2,
    "agent_decision.py": 5,
    "agent_execution_result.py": 3,
    "agent_handoff.py": 1,
    "agent_run.py": 9,
    "agent_run_trace.py": 1,
    "agent_step.py": 3,
    "agent_step_context.py": 2,
    "application_observability_attributes.py": 1,
    "application_run_summary.py": 1,
    "artifact_ref.py": 1,
    "budget_reaction_hook.py": 3,
    "canonical_payload_hash.py": 3,
    "capability_metering/usage_event.py": 1,
    "collaborative_work.py": 1,
    "context_assembly.py": 3,
    "context_optimization_policy.py": 4,
    "declarative_hitl.py": 1,
    "declarative_tool_invoke_result.py": 1,
    "delegated_execution_provider.py": 1,
    "delegation_authority.py": 2,
    "evaluated_policy_decision.py": 1,
    "evaluation_contracts.py": 2,
    "execution/suspended_operation/descriptor_persisted.py": 3,
    "execution_continuation.py": 1,
    "execution_evidence/boundary_event.py": 3,
    "execution_interrupt.py": 1,
    "external_operations/attempt.py": 1,
    "external_work.py": 6,
    "governed_continuation.py": 5,
    "host_profile_slices.py": 1,
    "human_approver.py": 1,
    "meaningful_side_effect.py": 2,
    "org_policy.py": 1,
    "partial_result_contract.py": 1,
    "predictive/context.py": 3,
    "privacy_redaction.py": 3,
    "request_identity_spine.py": 2,
    "root_execution_child_work_ingress.py": 1,
    "runtime_cost.py": 1,
    "runtime_event.py": 2,
    "runtime_execution_context.py": 10,
    "runtime_policy.py": 1,
    "runtime_policy_bundle.py": 2,
    "sanctioned_external_work_operation.py": 8,
    "self_healing/execution/context.py": 1,
    "shared_context.py": 6,
    "side_effect.py": 3,
    "structured_json_value.py": 1,
    "task_envelope.py": 3,
    "task_routing.py": 3,
    "tool_request.py": 2,
    "tracing/values.py": 2,
    "uaep_decision_record.py": 1,
}


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def _type_expressions(tree: ast.Module) -> list[ast.expr]:
    found: list[ast.expr | None] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)):
            found.append(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(node.returns)
        if isinstance(node, ast.TypeAlias):
            found.append(node.value)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, (ast.Subscript, ast.BinOp)):
            found.append(node.value)
    return [
        ast.parse(expr.value, mode="eval").body
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str)
        else expr
        for expr in found
        if expr is not None
    ]


def _untyped_mappings(expression: ast.expr) -> int:
    subscripted: set[int] = set()
    count = 0
    for node in ast.walk(expression):
        if not isinstance(node, ast.Subscript) or _name(node.value) not in _MAPPINGS:
            continue
        subscripted.add(id(node.value))
        if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
            key, value = node.slice.elts
            count += _name(key) == "str" and _name(value) in _UNTYPED_VALUES
    return count + sum(
        _name(node) in _MAPPINGS and id(node) not in subscripted
        for node in ast.walk(expression)
        if isinstance(node, (ast.Name, ast.Attribute))
    )


def _surface_counts(surface: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted(surface.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total = sum(_untyped_mappings(expression) for expression in _type_expressions(tree))
        if total:
            counts[path.relative_to(surface).as_posix()] = total
    return counts


def _violations(counts: dict[str, int], pinned: dict[str, int]) -> list[str]:
    return [
        f"{path}: pinned={pinned.get(path, 0)} current={counts.get(path, 0)}"
        for path in sorted(counts.keys() | pinned.keys())
        if counts.get(path, 0) != pinned.get(path, 0)
    ]


def test_contract_surface_has_no_new_pseudo_contract_dict() -> None:
    """Above the pin: declare a typed contract. Below the pin: lower it in the same change."""
    assert _violations(_surface_counts(_SURFACE), _PINNED) == []


@pytest.mark.parametrize(
    "source",
    [
        "class Contract:\n    payload: dict[str, Any]\n",
        "def admit(payload: Mapping[str, object]) -> None: ...\n",
        "def read() -> typing.Dict[str, typing.Any]: ...\n",
        "def admit(payload: MutableMapping) -> None: ...\n",
        'def admit(payload: "dict[str, Any] | None") -> None: ...\n',
        "Payload = dict[str, Any]\n",
        "type Payload = dict[str, Any]\n",
    ],
)
def test_seeded_pseudo_contract_dict_is_reported(tmp_path: Path, source: str) -> None:
    (tmp_path / "seeded.py").write_text(source, encoding="utf-8")
    assert _violations(_surface_counts(tmp_path), {}) == ["seeded.py: pinned=0 current=1"]


def test_seeded_extra_site_in_a_pinned_module_and_unlowered_pin_are_reported(tmp_path: Path) -> None:
    (tmp_path / "seeded.py").write_text("a: dict[str, Any]\nb: dict[str, Any]\n", encoding="utf-8")
    counts = _surface_counts(tmp_path)
    assert _violations(counts, {"seeded.py": 1}) == ["seeded.py: pinned=1 current=2"]
    assert _violations(counts, {"seeded.py": 3}) == ["seeded.py: pinned=3 current=2"]


def test_typed_mapping_values_are_not_pseudo_contracts(tmp_path: Path) -> None:
    (tmp_path / "typed.py").write_text("a: dict[str, str]\nb: Mapping[str, JsonValue]\n", encoding="utf-8")
    assert _surface_counts(tmp_path) == {}
