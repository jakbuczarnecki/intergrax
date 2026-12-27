# © Artur Czarnecki. All rights reserved.

"""One valid input per catalog operation (REF-1); a new operation needs a new entry here.

Tenant, workspace and author match the door principal of the parity suite, so that an
authorized call reaches the port of its owner.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Final

from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import TypeAdapter

from agents.scenario_factory import contracts as c
from agents.scenario_factory.contracts import Door
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.blueprint.support import proposal
from agents.scenario_factory.tests.persistence.support import session_state
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.testplan.support import payload

TENANT: Final = "tenant-a"
WORKSPACE: Final = "workspace-a"
AUTHOR: Final = {"principal_id": "user-1", "actor_kind": "HUMAN"}
_DIGEST: Final = "sha256:" + "1" * 64
_BUDGETS: Final = {
    "max_llm_calls": 10,
    "max_tool_calls": 10,
    "max_total_tokens": 1000,
    "max_wall_time_seconds": 30,
    "max_cost_minor_units": 100,
    "currency": "EUR",
}


def record_data(contract: type[c.SfxRecord], **overrides: Any) -> dict[str, Any]:
    """JSON data of a sealed REF-1 record of the door principal's tenant."""
    fields = {**payloads()[contract], **overrides}
    if "tenant_id" in fields:
        fields.update(tenant_id=overrides.get("tenant_id", TENANT))
        fields.update(workspace_id=overrides.get("workspace_id", WORKSPACE))
    return contract.sealed(**fields).model_dump(mode="json", by_alias=True)


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _ref(schema_id: str, artifact_id: str) -> dict[str, Any]:
    return {"schema_id": schema_id, "artifact_id": artifact_id, "version": 1, "canonical_digest": _DIGEST}


def _scenario(**extra: Any) -> dict[str, Any]:
    return {"workspace_id": WORKSPACE, "scenario_id": "ref1", **extra}


def _artifact(_: Door) -> dict[str, Any]:
    return record_data(c.BusinessProblemStatement)


def _save_session(door: Door) -> dict[str, Any]:
    fields = session_state(1).model_dump(mode="json", exclude={"canonical_digest"})
    fields.update(door=door, created_by=AUTHOR)
    return {"workspace_id": WORKSPACE, "state": c.SfxSessionState.sealed(**fields).model_dump(mode="json")}


def _planning() -> dict[str, Any]:
    return PlanningRequest.model_validate(payload(created_by=AUTHOR)).model_dump(mode="json", by_alias=True)


def handoff_request() -> dict[str, Any]:
    return record_data(c.EngineeringHandoffRequest, created_by=AUTHOR)


_BLUEPRINT: Final = _ref("sfx.scenario_blueprint.v1", "sfx:ref1:blueprint")
_SPECIFICATION: Final = _ref("sfx.business_scenario_specification.v1", "sfx:ref1:specification")
_TEST_PLAN: Final = _ref("sfx.scenario_test_plan.v1", "sfx:ref1:test-plan")
_RUN: Final = {"run_id": "run-1", "mission_id": "mission-1", "candidate_id": "candidate-1"}

SAMPLES: Final[dict[str, Callable[[Door], dict[str, Any]]]] = {
    "sfx.validate": _artifact,
    "sfx.show": _artifact,
    "sfx.canonicalize": _artifact,
    "sfx.open_session": lambda _: _scenario(session_id="chat-1", work_item_id="work-item-ref1"),
    "sfx.save_session": _save_session,
    "sfx.resume_session": lambda _: _scenario(),
    "sfx.approve_blueprint": lambda _: _scenario(
        blueprint_ref=_BLUEPRINT,
        reviewed_digest=_DIGEST,
        decision_proposal=TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    ),
    "sfx.plan_tests": lambda _: {"workspace_id": WORKSPACE, "approval_ref": "approval-1", "planning": _planning()},
    "sfx.submit_engineering": lambda _: {"workspace_id": WORKSPACE, "request": handoff_request()},
    "sfx.show_job": lambda _: _scenario(job_id="job-1"),
    "sfx.run_job": lambda _: _scenario(job_id="job-1"),
    "sfx.check_safety": lambda _: _scenario(job_id="job-1", budgets=_BUDGETS),
    "sfx.run_sandbox": lambda _: _scenario(job_id="job-1", run_id="run-1", test_plan_ref=_TEST_PLAN, budgets=_BUDGETS),
    "sfx.evaluate_run": lambda _: _scenario(job_id="job-1", acceptance_truth=_planning()["acceptance_truth"], **_RUN),
    "sfx.show_verdict": lambda _: _scenario(**_RUN),
    "sfx.prepare_engineering_draft": lambda _: _scenario(
        approval_ref="approval-1",
        blueprint_ref=_BLUEPRINT,
        specification_ref=_SPECIFICATION,
        test_plan_ref=_TEST_PLAN,
    ),
    "sfx.submit_agentic_handoff": lambda _: {
        "workspace_id": WORKSPACE,
        "request": handoff_request(),
        "specification_ref": _SPECIFICATION,
        "test_plan_ref": _TEST_PLAN,
    },
}


def sample(operation_id: str, door: Door) -> dict[str, Any]:
    """Valid input of ``operation_id``; a missing sample is a failure, never a skip."""
    if operation_id not in SAMPLES:
        raise AssertionError(f"{operation_id} has no sample command in {__name__}")
    return SAMPLES[operation_id](door)
