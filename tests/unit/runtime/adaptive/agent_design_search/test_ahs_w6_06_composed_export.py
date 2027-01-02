# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): the composed LAB W2 controller can export, and only with a permitting decision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.adaptive.agent_design_search.evidence_export import (
    AdasEvidenceExport,
    AdasEvidenceExportError,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

from .test_ahs_w6_06_data_lifecycle import _Policy, _Sink
from .w2_experience_chain import IDENTITY, W2Run, compose, run_w2

pytestmark = pytest.mark.unit


def _search(tmp_path: Path, export: dict[str, Any] | None = None) -> W2Run:
    return run_w2(tmp_path, compose(tmp_path), export=export)


def _boundary(policy: _Policy) -> ControlPlaneMutationAuthorizationBoundary:
    return ControlPlaneMutationAuthorizationBoundary(evaluator=policy)


def _composed(tmp_path: Path, policy: _Policy, sink: _Sink) -> W2Run:
    return _search(tmp_path, {"control_plane": _boundary(policy), "events": sink})


def _export(run: W2Run, identity: RequestIdentity) -> AdasEvidenceExport:
    return run.controller.export_evidence(identity, run.objective, run.result.search_run_id, operation_id="op-1")


def _phases(sink: _Sink) -> list[tuple[str, str]]:
    return [(event.action.value, event.phase.value) for event in sink.events]


def test_a_permitted_principal_exports_the_search_of_the_composed_controller(tmp_path: Path) -> None:
    policy, sink = _Policy(), _Sink()
    run = _composed(tmp_path, policy, sink)

    export = _export(run, IDENTITY)

    assert export.verify()
    assert export.search_run_id == run.result.search_run_id
    assert export.candidates
    assert [request.mutation_type for request in policy.requests] == ["adas.data.export_evidence"]
    assert _phases(sink) == [("export_evidence", "authorized"), ("export_evidence", "completed")]


def test_a_principal_of_another_tenant_gets_nothing(tmp_path: Path) -> None:
    policy, sink = _Policy(), _Sink()
    run = _composed(tmp_path, policy, sink)

    with pytest.raises(AdasEvidenceExportError, match="not authorised"):
        _export(run, RequestIdentity(tenant_id="tenant-other", user_id=IDENTITY.user_id))

    assert policy.requests == []
    assert _phases(sink) == [("export_evidence", "refused")]


def test_a_control_plane_denial_gets_nothing(tmp_path: Path) -> None:
    policy, sink = _Policy(PolicyAction.DENY), _Sink()
    run = _composed(tmp_path, policy, sink)

    with pytest.raises(AdasEvidenceExportError, match="not authorised"):
        _export(run, IDENTITY)

    assert _phases(sink) == [("export_evidence", "refused")]


def test_a_composition_without_an_authoriser_refuses_every_export(tmp_path: Path) -> None:
    run = _search(tmp_path)

    with pytest.raises(AdasEvidenceExportError, match="no authoriser"):
        _export(run, IDENTITY)


@pytest.mark.parametrize("supplied", ["control_plane", "events"])
def test_half_of_an_authoriser_is_refused_at_composition(tmp_path: Path, supplied: str) -> None:
    part = {"control_plane": _boundary(_Policy()), "events": _Sink()}[supplied]

    with pytest.raises(ValueError, match="both the control-plane boundary and the event sink"):
        _search(tmp_path, {supplied: part})
