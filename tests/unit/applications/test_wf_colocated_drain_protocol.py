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
_COLOCATED_SOURCE = _REPO / "intergrax/applications/_shared/colocated_serving_runtime_composition.py"


def test_nt_wf_c01_no_isinstance_check_on_colocated_adapter() -> None:
    tree = ast.parse(_COLOCATED_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "isinstance":
            for arg in node.args:
                if isinstance(arg, ast.Name) and arg.id == "deployment_adapter":
                    for c in ast.walk(node):
                        if isinstance(c, ast.Attribute) and c.attr == "VenvBundleColocatedRuntimeDeploymentAdapter":
                            pytest.fail("concrete adapter isinstance check remains on drain binding")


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
