# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): evidence leaves only with an audited control-plane decision."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.evidence_export import (
    AdasEvidenceExport,
    AdasEvidenceExportError,
    export_search_evidence,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

from .test_ahs_w6_06_data_lifecycle import _Policy, _Sink
from .test_contracts import sample_record

pytestmark = pytest.mark.unit

_OWN = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_CALLER = RequestIdentity(tenant_id="tenant-a", user_id="user-a")


def permitted_export(operation_id: str = "op-export") -> dict[str, Any]:
    """The authorisation arguments of an export whose control plane allows it."""
    from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataOperationAuthorizer

    return {
        "authorizer": AdasDataOperationAuthorizer(
            control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=_Policy()), events=_Sink()
        ),
        "operation_id": operation_id,
    }


def _request() -> dict[str, Any]:
    archive = InMemoryAgentDesignArchive()
    archive.append_candidate_snapshot(sample_record(), **_OWN)
    return {"objective_id": "obj-1", "search_run_id": "run-1", "archive": archive, **_OWN}


def test_an_export_without_an_authoriser_gets_nothing() -> None:
    with pytest.raises(AdasEvidenceExportError):
        export_search_evidence(_CALLER, **_request())


def _export(identity: RequestIdentity, policy: _Policy, sink: _Sink) -> AdasEvidenceExport:
    from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataOperationAuthorizer

    authorizer = AdasDataOperationAuthorizer(
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=policy), events=sink
    )
    return export_search_evidence(identity, authorizer=authorizer, operation_id="op-1", **_request())


def _phases(sink: _Sink) -> list[tuple[str, str]]:
    return [(event.action.value, event.phase.value) for event in sink.events]


def test_the_same_tenant_without_permission_gets_nothing_and_the_refusal_is_audited() -> None:
    policy, sink = _Policy(PolicyAction.DENY), _Sink()

    with pytest.raises(AdasEvidenceExportError):
        _export(_CALLER, policy, sink)

    assert _phases(sink) == [("export_evidence", "refused")]


def test_a_permitted_export_is_decided_and_audited() -> None:
    policy, sink = _Policy(), _Sink()

    assert _export(_CALLER, policy, sink).verify()
    assert [request.mutation_type for request in policy.requests] == ["adas.data.export_evidence"]
    assert _phases(sink) == [("export_evidence", "authorized"), ("export_evidence", "completed")]


def test_another_tenant_is_refused_without_a_decision() -> None:
    policy, sink = _Policy(), _Sink()

    with pytest.raises(AdasEvidenceExportError):
        _export(RequestIdentity(tenant_id="tenant-b", user_id="user-a"), policy, sink)

    assert policy.requests == []
    assert _phases(sink) == [("export_evidence", "refused")]


def test_an_export_that_cannot_be_audited_is_not_released() -> None:
    from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataPhase

    for phase in (AdasDataPhase.AUTHORIZED, AdasDataPhase.COMPLETED):
        with pytest.raises(RuntimeError):
            _export(_CALLER, _Policy(), _Sink(fail_on=phase))
