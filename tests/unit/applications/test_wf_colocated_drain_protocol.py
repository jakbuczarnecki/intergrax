# © Artur Czarnecki. All rights reserved.

"""NT-WF-C01..C05 — colocated serving structural drain protocol (FRZ-RPL-04)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest
from intergrax.agent_distribution.deployment import RuntimeDeploymentAdapter
from intergrax.agent_distribution.runtime_revision import MaterializationTopology
from intergrax.applications._shared.colocated_serving_runtime_composition import (
    ColocatedServingAdmissionTopologyError,
    _require_colocated_serving_drain_capable,
    begin_colocated_serving_execution_drain_on_strict_session_close,
    revoke_colocated_serving_execution_admission_fail_closed_on_strict_session_close,
)
from intergrax.applications._shared.serving_runtime_handoff import (
    ServingRuntimeHandoff,
    ServingUnitIdentity,
)

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_DRAIN_BINDING_SOURCES = (_REPO / "intergrax/applications/_shared/colocated_serving_runtime_composition.py",)
_ADAPTER_CLASS = "VenvBundleColocatedRuntimeDeploymentAdapter"


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname if alias.asname is not None else alias.name
                aliases[bound] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith(f".{_ADAPTER_CLASS}"):
                    bound = alias.asname if alias.asname is not None else alias.name.split(".")[-1]
                    aliases[bound] = _ADAPTER_CLASS
    return aliases


def _type_expr_refers_to_colocated_adapter(node: ast.expr, aliases: dict[str, str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == _ADAPTER_CLASS:
        return True
    if isinstance(node, ast.Name):
        resolved = aliases.get(node.id, node.id)
        return resolved == _ADAPTER_CLASS
    if isinstance(node, ast.Tuple):
        return any(_type_expr_refers_to_colocated_adapter(elt, aliases) for elt in node.elts)
    return False


def _find_forbidden_concrete_adapter_isinstance(source: str) -> list[str]:
    tree = ast.parse(source)
    aliases = _import_aliases(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "isinstance"):
            continue
        if len(node.args) < 2:
            continue
        if _type_expr_refers_to_colocated_adapter(node.args[1], aliases):
            hits.append(ast.get_source_segment(source, node) or "isinstance(...)")
    return hits


def test_nt_wf_c01_no_isinstance_check_on_colocated_adapter() -> None:
    for path in _DRAIN_BINDING_SOURCES:
        source = path.read_text(encoding="utf-8")
        hits = _find_forbidden_concrete_adapter_isinstance(source)
        assert hits == [], f"{path.name}: {hits}"


@pytest.mark.parametrize(
    ("snippet", "expect_hit"),
    [
        (
            "from intergrax.foo import VenvBundleColocatedRuntimeDeploymentAdapter\n"
            "def f(deployment_adapter):\n"
            "    return isinstance(deployment_adapter, VenvBundleColocatedRuntimeDeploymentAdapter)\n",
            True,
        ),
        (
            "import intergrax.agent_distribution.venv_bundle as vb\n"
            "def f(deployment_adapter):\n"
            "    return isinstance(deployment_adapter, vb.VenvBundleColocatedRuntimeDeploymentAdapter)\n",
            True,
        ),
        (
            "from intergrax.foo import VenvBundleColocatedRuntimeDeploymentAdapter as ColocatedAdapter\n"
            "def f(deployment_adapter):\n"
            "    return isinstance(deployment_adapter, ColocatedAdapter)\n",
            True,
        ),
        (
            "class ColocatedServingDrainCapable(Protocol):\n"
            "    pass\n"
            "def f(adapter):\n"
            "    return isinstance(adapter, ColocatedServingDrainCapable)\n",
            False,
        ),
    ],
)
def test_nt_wf_c01_detector_negative_and_legal_fixtures(snippet: str, expect_hit: bool) -> None:
    hits = _find_forbidden_concrete_adapter_isinstance(snippet)
    if expect_hit:
        assert hits, snippet
    else:
        assert hits == []


@dataclass
class _StructuralDrainAdapter:
    revision_calls: list[tuple[object, str]]
    bound_calls: list[str]

    def begin_drain(self, revision: object, *, serving_unit_ref: str) -> None:
        self.revision_calls.append((revision, serving_unit_ref))

    def begin_drain_for_bound_serving_unit(self, serving_unit_ref: str) -> None:
        self.bound_calls.append(serving_unit_ref)


def test_nt_wf_c02_structural_drain_accepted() -> None:
    adapter = _StructuralDrainAdapter(revision_calls=[], bound_calls=[])
    capable = _require_colocated_serving_drain_capable(adapter)  # type: ignore[arg-type]
    capable.begin_drain_for_bound_serving_unit("unit-a")
    assert adapter.bound_calls == ["unit-a"]


def test_nt_wf_c03_normal_drain_preserves_revision_and_unit() -> None:
    captured: list[tuple[object, str]] = []

    @dataclass
    class _DrainAdapter:
        def begin_drain(self, revision: object, *, serving_unit_ref: str) -> None:
            captured.append((revision, serving_unit_ref))

        def begin_drain_for_bound_serving_unit(self, serving_unit_ref: str) -> None:
            captured.append(("bound-only", serving_unit_ref))

    revision = object()
    handoff = ServingRuntimeHandoff(
        identity=ServingUnitIdentity(
            application_id="app",
            application_environment_id="env",
            runtime_revision_id="rev-1",
            serving_unit_ref="unit-a",
            materialization_artifact_digest="dig",
            materialization_topology=MaterializationTopology.VENV_BUNDLE,
        ),
        runtime_agent_factory_resolver=object(),  # type: ignore[arg-type]
        colocated_execution_admission=object(),  # type: ignore[arg-type]
    )

    class _RevisionStore:
        def get_revision(self, revision_id: str) -> object | None:
            assert revision_id == "rev-1"
            return revision

    begin_colocated_serving_execution_drain_on_strict_session_close(
        deployment_adapter=_DrainAdapter(),  # type: ignore[arg-type]
        handoff=handoff,
        revision_store=_RevisionStore(),  # type: ignore[arg-type]
    )
    assert captured == [(revision, "unit-a")]


def test_nt_wf_c04_emergency_path_preserves_bound_unit_without_revision() -> None:
    captured: list[str] = []

    @dataclass
    class _DrainAdapter:
        def begin_drain(self, revision: object, *, serving_unit_ref: str) -> None:
            captured.append(serving_unit_ref)

        def begin_drain_for_bound_serving_unit(self, serving_unit_ref: str) -> None:
            captured.append(serving_unit_ref)

    handoff = ServingRuntimeHandoff(
        identity=ServingUnitIdentity(
            application_id="app",
            application_environment_id="env",
            runtime_revision_id="rev-missing",
            serving_unit_ref="unit-b",
            materialization_artifact_digest="dig",
            materialization_topology=MaterializationTopology.VENV_BUNDLE,
        ),
        runtime_agent_factory_resolver=object(),  # type: ignore[arg-type]
        colocated_execution_admission=object(),  # type: ignore[arg-type]
    )

    class _RevisionStore:
        def get_revision(self, revision_id: str) -> None:
            assert revision_id == "rev-missing"
            return None

    revoke_colocated_serving_execution_admission_fail_closed_on_strict_session_close(
        deployment_adapter=_DrainAdapter(),  # type: ignore[arg-type]
        handoff=handoff,
        revision_store=_RevisionStore(),  # type: ignore[arg-type]
    )
    assert captured == ["unit-b"]


def test_nt_wf_c05_incompatible_drain_refused() -> None:
    class _NoDrain(RuntimeDeploymentAdapter):
        pass

    with pytest.raises(ColocatedServingAdmissionTopologyError):
        _require_colocated_serving_drain_capable(_NoDrain())  # type: ignore[arg-type]
