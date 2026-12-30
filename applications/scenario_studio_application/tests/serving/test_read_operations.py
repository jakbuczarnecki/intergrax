# © Artur Czarnecki. All rights reserved.

"""Workspace listings and the declared result type of every operation (SFS-W4-02)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services import SfxError, SfxRequestContext
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.results import CANONICAL_JSON_OPERATIONS, RESULT_TYPES
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.serving.openapi_export import openapi_document
from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit

_BLUEPRINT = f"sfx:{support.SCENARIO}:blueprint"
_LISTINGS: dict[str, dict[str, Any]] = {
    "sfx.list_scenarios": {},
    "sfx.list_approvals": {},
    "sfx.list_artifacts": {"scenario_id": support.SCENARIO},
    "sfx.list_versions": {"scenario_id": support.SCENARIO, "artifact_id": _BLUEPRINT},
    "sfx.read_version": {"scenario_id": support.SCENARIO, "artifact_id": _BLUEPRINT, "version": 1},
    "sfx.diff_blueprint": {"scenario_id": support.SCENARIO, "from_version": 1, "to_version": 1},
    "sfx.list_sandbox_runs": {"scenario_id": support.SCENARIO},
    "sfx.list_missions": {"scenario_id": support.SCENARIO},
    "sfx.list_candidates": {"scenario_id": support.SCENARIO},
    "sfx.list_metric_declarations": {"scenario_id": support.SCENARIO},
    "sfx.list_comparisons": {"scenario_id": support.SCENARIO},
    "sfx.read_steps": {"scenario_id": support.SCENARIO},
    "sfx.compare_versions": {
        "scenario_id": support.SCENARIO,
        "artifact_id": _BLUEPRINT,
        "from_version": 1,
        "to_version": 1,
    },
    "sfx.list_rejections": {},
    "sfx.list_pending_approvals": {},
    "sfx.read_approval_package": {"scenario_id": support.SCENARIO, "version": 1},
    "sfx.read_interview": {"scenario_id": support.SCENARIO},
    "sfx.preview_specification": {"scenario_id": support.SCENARIO, "scenario_slug": "invoice_validation"},
    "sfx.read_statement_sources": {"scenario_id": support.SCENARIO},
}


@pytest.fixture(scope="module")
def studio(tmp_path_factory: pytest.TempPathFactory) -> Iterator[support.Studio]:
    walked = support.Studio(tmp_path_factory.mktemp("reads"))
    walked.walk_to("APPROVED")
    yield walked


def _members(tenant_id: str, workspace_id: str) -> InMemoryWorkspaceMembershipRepository:
    repository = InMemoryWorkspaceMembershipRepository()
    repository.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            membership_id="membership-reader",
            principal_id="reader",
            role=WorkspaceMembershipRole.OBSERVER,
            status=MembershipStatus.ACTIVE,
        )
    )
    return repository


def _as_reader(studio: support.Studio, operation_id: str, tenant_id: str, workspace_id: str) -> dict[str, Any]:
    """An observer of another scope over the same stores."""
    layer = build_service_layer(replace(studio.ports, memberships=_members(tenant_id, workspace_id)))
    context = SfxRequestContext.model_validate(
        {
            "door": "STUDIO",
            "mode": "MANUAL",
            "requested_level": None,
            "credential": "IDP_BEARER",
            "actor_kind": "HUMAN",
            "tenant_id": tenant_id,
            "principal_id": "reader",
            "workspace_id": workspace_id,
        }
    )
    content = json.dumps({**_LISTINGS[operation_id], "workspace_id": workspace_id}).encode()
    result = layer.invoke(operation_id, content, context)
    assert result.record is not None
    return result.record


def test_the_scenario_list_states_the_stored_head(studio: support.Studio) -> None:
    view = studio.ok("sfx.list_scenarios")

    [scenario] = view["scenarios"]
    assert scenario["scenario_id"] == support.SCENARIO
    assert scenario["state"] == studio.state() == "APPROVED"
    assert scenario["digest"].startswith("sha256:")
    assert scenario["last_actor"]["principal_id"]
    assert view["next_after_scenario_id"] is None


def test_an_approval_states_who_when_why_and_the_exact_digest(studio: support.Studio) -> None:
    [approval] = studio.ok("sfx.list_approvals")["approvals"]

    assert approval["binding_id"] == studio.approval["binding_id"]
    assert approval["approver"]["principal_id"] == support.APPROVER
    assert approval["artifact_ref"]["canonical_digest"] == studio.blueprint["canonical_digest"]
    assert approval["decided_at"]
    assert (approval["verdict"], approval["reason"], approval["status"]) == (
        "APPROVED",
        "The design matches the stated goal.",
        "CURRENT",
    )


def test_versions_and_artifacts_name_what_is_stored(studio: support.Studio) -> None:
    versions = studio.on("sfx.list_versions", artifact_id=_BLUEPRINT)["versions"]
    artifacts = studio.on("sfx.list_artifacts")["artifacts"]

    assert [item["artifact_ref"]["version"] for item in versions] == list(range(1, len(versions) + 1))
    assert versions[-1]["approval_binding_refs"] == [studio.approval["binding_id"]]
    assert _BLUEPRINT in [item["artifact_id"] for item in artifacts]
    assert studio.on("sfx.diff_blueprint", from_version=1, to_version=1)["changes"] == []


def test_a_stored_version_is_read_exactly(studio: support.Studio) -> None:
    record = studio.on("sfx.read_version", artifact_id=_BLUEPRINT, version=studio.blueprint["version"])

    assert record == studio.blueprint
    mission = f"sfx:{support.SCENARIO}:mission:{support.MISSION_ID}"
    refusal = studio.refused("sfx.read_version", scenario_id=support.SCENARIO, artifact_id=mission, version=1)
    assert refusal == "sfx.validation.failed"


def test_a_page_is_bounded_and_continues_in_stable_order(studio: support.Studio) -> None:
    everything = [item["artifact_id"] for item in studio.on("sfx.list_artifacts")["artifacts"]]
    first = studio.on("sfx.list_artifacts", limit=2)
    second = studio.on("sfx.list_artifacts", limit=2, after_artifact_id=first["next_after_artifact_id"])

    paged = [item["artifact_id"] for item in (*first["artifacts"], *second["artifacts"])]
    assert paged == everything[:4] == sorted(everything)[:4]
    for limit in (0, 101):
        assert studio.refused("sfx.list_scenarios", limit=limit) == "sfx.validation.failed"


@pytest.mark.parametrize(("tenant_id", "workspace_id"), [("tenant-other", support.WORKSPACE), (support.TENANT, "w-2")])
def test_another_scope_sees_nothing(studio: support.Studio, tenant_id: str, workspace_id: str) -> None:
    assert _as_reader(studio, "sfx.list_scenarios", tenant_id, workspace_id)["scenarios"] == []
    assert _as_reader(studio, "sfx.list_approvals", tenant_id, workspace_id)["approvals"] == []
    assert _as_reader(studio, "sfx.list_rejections", tenant_id, workspace_id)["rejections"] == []
    assert _as_reader(studio, "sfx.list_pending_approvals", tenant_id, workspace_id)["pending"] == []
    for operation_id in (
        "sfx.list_artifacts",
        "sfx.list_versions",
        "sfx.read_version",
        "sfx.diff_blueprint",
        "sfx.read_approval_package",
    ):
        with pytest.raises(SfxError) as refused:
            _as_reader(studio, operation_id, tenant_id, workspace_id)
        assert refused.value.code == "sfx.persistence.not_found"


@pytest.mark.parametrize("operation_id", sorted(_LISTINGS))
def test_a_caller_who_is_no_member_reads_nothing(studio: support.Studio, operation_id: str) -> None:
    assert studio.refused(operation_id, "stranger", **_LISTINGS[operation_id]) == "sfx.policy.not_a_workspace_member"


def test_every_operation_declares_its_result_and_the_document_publishes_it() -> None:
    document = openapi_document()

    assert set(RESULT_TYPES) == {item.operation_id for item in SERVICE_CATALOG.operations}
    for operation_id, models in RESULT_TYPES.items():
        responses = document["paths"][route_path(operation_id)]["post"]["responses"]
        properties = responses["200"]["content"]["application/json"]["schema"]["properties"]
        assert (properties["record"] == {"type": "null"}) is (not models), operation_id
        assert ("canonical_json" in properties) is (operation_id in CANONICAL_JSON_OPERATIONS)
        refusals = {
            json.dumps(value["content"], sort_keys=True) for status, value in responses.items() if status != "200"
        }
        assert len(refusals) == 1
        assert "SfxErrorBody" in refusals.pop()


def test_every_result_of_a_walk_is_of_its_declared_type(tmp_path: Path) -> None:
    walked = support.Studio(tmp_path)
    seen: list[tuple[str, Any]] = []
    post = walked.post

    def recording(operation_id: str, user: str = support.OPERATOR, **body: Any) -> tuple[int, dict[str, Any]]:
        status, answer = post(operation_id, user, **body)
        if status == 200:
            seen.append((operation_id, answer["record"]))
        return status, answer

    walked.post = recording  # type: ignore[method-assign]
    walked.walk_to("ADMISSION_DOSSIER_READY")
    for operation_id, body in _LISTINGS.items():
        walked.ok(operation_id, **body)

    assert len({operation_id for operation_id, _ in seen}) >= 15
    for operation_id, record in seen:
        models = RESULT_TYPES[operation_id]
        if not models:
            assert record is None, operation_id
            continue
        content = json.dumps(record)
        matching = [model for model in models if _accepts(model, content)]
        assert matching, operation_id


def _accepts(model: Any, content: str) -> bool:
    try:
        model.model_validate_json(content)
    except ValueError:
        return False
    return True
