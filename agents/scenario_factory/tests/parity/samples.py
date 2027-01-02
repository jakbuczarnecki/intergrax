# © Artur Czarnecki. All rights reserved.

"""One valid input per catalog operation (REF-1); a new operation needs a new entry here.

Tenant, workspace and author match the door principal of the parity suite, so that an
authorized call reaches the port of its owner.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import BaseModel, TypeAdapter

from agents.scenario_factory import contracts as c
from agents.scenario_factory.audit_export.records import AuditExportApprovalRef, CustomerAuditManifest
from agents.scenario_factory.autonomy import AutonomyEnvelope, GrantQuery, GrantRequest, GrantRevocation
from agents.scenario_factory.catalog.operations import (
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    ScenarioCloneRequest,
)
from agents.scenario_factory.contracts import Door
from agents.scenario_factory.customer.contracts import CustomerClosureApprovalRef
from agents.scenario_factory.dossier.models import DossierRequest
from agents.scenario_factory.dossier.operations import DossierExportRequest
from agents.scenario_factory.engineering.delegated.adapter import DelegatedUse
from agents.scenario_factory.mission.operations import MissionCommand
from agents.scenario_factory.proposal.contracts import ProposalApprovalRef
from agents.scenario_factory.services.lifecycle_read import LifecycleQuery
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.blueprint.support import proposal
from agents.scenario_factory.tests.candidates.support import RULES
from agents.scenario_factory.tests.persistence.support import session_state
from agents.scenario_factory.tests.ref1_fixtures import NOW, payloads
from agents.scenario_factory.tests.resolution.support import claims
from agents.scenario_factory.tests.testplan.support import payload
from agents.scenario_factory.tests.value.support import money, number, share, terms
from agents.scenario_factory.value import HandoffRequest, RunInput, ValueRequest

TENANT: Final = "tenant-a"
WORKSPACE: Final = "workspace-a"
AUTHOR: Final = {"principal_id": "user-1", "actor_kind": "HUMAN"}
_DIGEST: Final = "sha256:" + "1" * 64
_OPENED_AT: Final = datetime(2026, 1, 1, tzinfo=UTC)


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


def _deployed(version: str) -> dict[str, str]:
    return {"package_id": "echo-scenario", "package_version": version, "package_checksum": "sha256:" + "0" * 64}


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


def _data(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True)


def _sealed(contract: type[c.SfxRecord], **fields: Any) -> dict[str, Any]:
    return _data(contract.sealed(**fields))


def _tenant_scoped(**extra: Any) -> dict[str, Any]:
    return {"tenant_id": TENANT, "workspace_id": WORKSPACE, **extra}


def _grant_query(_: Door) -> dict[str, Any]:
    return _sealed(GrantQuery, tenant_id=TENANT, scenario_id="ref1", mission_id="mission-1")


def _grant_revocation(_: Door) -> dict[str, Any]:
    return _sealed(GrantRevocation, tenant_id=TENANT, scenario_id="ref1", mission_id="mission-1", reason="stop")


def _approval() -> dict[str, Any]:
    return record_data(c.ScenarioApprovalRef)


def _grant_request(_: Door) -> dict[str, Any]:
    envelope = AutonomyEnvelope.sealed(
        tenant_id=TENANT,
        mission_id="mission-1",
        goal_digest=_DIGEST,
        blueprint_digest_pin=_DIGEST,
        approval_ref="approval-1",
        max_iterations=3,
        max_parallel_candidates=2,
        cost_budget={"currency": "PLN", "max_amount": 100},
        mission_deadline=_OPENED_AT + timedelta(hours=8),
        allowed_asset_refs=["asset:ref1/blueprint"],
        allowed_effect_classes=["SANDBOX_RUN"],
        deny_egress=True,
        stop_on_stagnation_rounds=2,
    )
    return _sealed(
        GrantRequest,
        tenant_id=TENANT,
        scenario_id="ref1",
        envelope=envelope,
        approval=_approval(),
        blueprint_ref=_BLUEPRINT,
        proposed_by={"principal_id": "agent-sfx", "actor_kind": "AGENT"},
        expires_at=_OPENED_AT + timedelta(hours=4),
    )


def _mission_command(_: Door) -> dict[str, Any]:
    return _sealed(
        MissionCommand,
        tenant_id=TENANT,
        scenario_id="ref1",
        mission_id="mission-1",
        work_item_id="work-item-ref1",
        reason="operator request",
    )


def _dossier_request(_: Door) -> dict[str, Any]:
    return _sealed(
        DossierRequest,
        **_tenant_scoped(scenario_id="ref1"),
        engineering_job_ref=None,
        integration_plan_ref=None,
        qualification_record_refs=(),
        mission_id=None,
        candidate_id=None,
        run_id=None,
        report_refs=(),
        adversarial_result_refs=(),
    )


def _runs() -> tuple[RunInput, ...]:
    report = _ref("sfx.scenario_run_report.v1", "sfx:ref1:run-report")
    return (
        RunInput.model_validate({"run_report_ref": report, "mission_id": "mission-1", "candidate_id": "candidate-1"}),
    )


def _value_request(_: Door) -> dict[str, Any]:
    return _sealed(
        ValueRequest,
        **_tenant_scoped(scenario_id="ref1"),
        requested_at=NOW,
        runs=_runs(),
        manual_minutes_per_case=number(10),
        cases_per_month=number(1000),
        cost_per_hour=money(3000),
        automated_share_bp=share(8000),
        run_cost_per_case=money(20),
    )


def _value_handoff(_: Door) -> dict[str, Any]:
    return _sealed(HandoffRequest, **_tenant_scoped(scenario_id="ref1"), runs=_runs(), pilot_terms=terms())


def _package(**extra: Any) -> dict[str, Any]:
    entry = payloads()[c.ScenarioCatalogEntry]
    return _tenant_scoped(package_id=entry["package_id"], package_version=entry["package_version"], **extra)


def _open_scenario(_: Door) -> dict[str, Any]:
    return _scenario(
        work_item_id="work-item-ref1",
        problem_text_untrusted="Invoices are matched by hand.",
        language="en",
        domain="finance",
        business_objective="Match invoices with purchase orders.",
        success_criteria=[{"criterion_id": "G1", "statement": "Every invoice is matched or explained."}],
        data_classification="INTERNAL",
    )


def _intake(_: Door) -> dict[str, Any]:
    source = {
        "source_id": "source-1",
        "source_kind": "TEXT",
        "origin": "upload",
        "data_classification": "SYNTHETIC_LAB",
        "allowed_use_scope": "DISCOVERY_ONLY",
        "content_base64": base64.b64encode(b"invoice,total").decode("ascii"),
    }
    return _scenario(mission_id="mission-1", sources=[source])


def _submit_delegated(_: Door) -> dict[str, Any]:
    use = DelegatedUse(
        iteration_id="iteration-1", asset_refs=("asset:ref1/blueprint",), currency="PLN", estimated_cost=1
    )
    return {
        "workspace_id": WORKSPACE,
        "mission_id": "mission-1",
        "candidate_id": "candidate-1",
        "request": handoff_request(),
        "specification_ref": _SPECIFICATION,
        "test_plan_ref": _TEST_PLAN,
        "use": _data(use),
    }


_BLUEPRINT: Final = _ref("sfx.scenario_blueprint.v1", "sfx:ref1:blueprint")
_SPECIFICATION: Final = _ref("sfx.business_scenario_specification.v1", "sfx:ref1:specification")
_TEST_PLAN: Final = _ref("sfx.scenario_test_plan.v1", "sfx:ref1:test-plan")
_CERTIFICATION: Final = _ref("sfx.scenario_qualification_record.v1", "sfx:ref1:qualification:sandbox_certified")
_DOSSIER: Final = _ref("sfx.scenario_dossier.v1", "sfx:ref1:dossier")
_RUN: Final = {"run_id": "run-1", "mission_id": "mission-1", "candidate_id": "candidate-1"}


_DIAGNOSIS_LIMITS: dict[str, Any] = {
    "max_starts": 10,
    "window_seconds": 3_600,
    "cost_per_start_minor_units": 1,
    "cost_budget_minor_units": 100,
    "currency": "EUR",
}


def _reference(contract: type[c.SfxRecord]) -> dict[str, Any]:
    fields = record_data(contract)
    return {name: fields[name] for name in ("artifact_id", "version", "canonical_digest")} | {
        "schema_id": fields["schema_version"]
    }


_INDICATORS: list[dict[str, Any]] = [
    {"indicator_id": name, "kind": kind, "bound": "AT_MOST", "limit": 10, "unit": "count", "max_age_seconds": 60}
    for name, kind in (("error-rate", "TECHNICAL"), ("open-cases", "BUSINESS"))
]
_PLAN_TERMS: dict[str, Any] = {
    "metric": "manual share",
    "unit": "percent",
    "baseline": "40",
    "period": {"start": "2027-01-01T00:00:00+00:00", "end": "2027-04-01T00:00:00+00:00"},
    "source": "the ledger",
    "calculation": "manual over all",
    "owner": {"principal_id": "user-owner", "actor_kind": "HUMAN"},
}


def _human_ref(contract: type[c.SfxRecord], kind: str) -> dict[str, Any]:
    source = _approval()
    kept = ("binding_id", "work_artifact_version_ref", "decision_proposal_ref", "approver", "created_at")
    return _sealed(
        contract,
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        work_item_id="work-1",
        approval_kind=kind,
        approved_artifact_digest=_DIGEST,
        **{name: source[name] for name in kept},
    )


def _audit_manifest() -> dict[str, Any]:
    return _sealed(
        CustomerAuditManifest,
        **_tenant_scoped(work_item_id="sfx-audit-export", scenario_id="audit-export", artifact_id="audit-1"),
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
        period=_AUDIT_PERIOD,
        workspace_ids=[WORKSPACE],
        files=[],
        **dict.fromkeys(("record_count", "decision_count", "write_count", "unknown_outcome_count", "finding_count"), 0),
        absence_count=0,
        masked_count=0,
    )


_AUDIT_PERIOD: dict[str, str] = {"start": "2026-01-01T00:00:00.000000Z", "end": "2026-02-01T00:00:00.000000Z"}
_CUSTOMER_ORDER: dict[str, Any] = {
    "workspace_ids": [WORKSPACE],
    "members": [{"principal_id": name, "role": "admin", "approves": True} for name in ("user-1", "user-2")],
    "limits": {"retention_days": 30, "max_processings": 1},
}


def _proposal_export(_: Door) -> dict[str, Any]:
    source = _approval()
    kept = ("binding_id", "work_artifact_version_ref", "decision_proposal_ref", "approver", "created_at")
    approval = _sealed(
        ProposalApprovalRef,
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        work_item_id="work-1",
        approval_kind="PROPOSAL_EXPORT",
        approved_artifact_digest=_DIGEST,
        **{name: source[name] for name in kept},
    )
    return _scenario(approval=approval)


SAMPLES: Final[dict[str, Callable[[Door], dict[str, Any]]]] = {
    "sfx.validate": _artifact,
    "sfx.model_configuration": lambda _: {"workspace_id": WORKSPACE},
    "sfx.model_configure": lambda _: {
        "workspace_id": WORKSPACE,
        "action": "SET_CONNECTION",
        "expected_version": 0,
        "connection": {"connection_id": "local", "provider": "ollama", "data_classes": ["INTERNAL"]},
    },
    "sfx.register_read": lambda _: {"workspace_id": WORKSPACE},
    "sfx.register_declare_owner": lambda _: _scenario(work_item_id="wi-1", customer_owner_id="user-2"),
    "sfx.register_declare_use": lambda _: _scenario(
        work_item_id="wi-1",
        inventory_ref=_ref("sfx.system_inventory.v1", "ref1:inventory"),
        source_scenario_id="ref0",
        qualification_ref=_ref("sfx.connection_qualification.v1", "ref0:connection"),
        system_id="erp",
        operation_ids=["invoices.list"],
        data_origin="SYNTHETIC",
    ),
    "sfx.register_read_use": lambda _: _scenario(system_id="erp", source_scenario_id="ref0"),
    "sfx.register_approve_use": lambda _: _scenario(
        use_ref=_ref("sfx.integration_use.v1", "ref1:integration_use:1"), reviewed_digest=_DIGEST, reason="reviewed"
    ),
    "sfx.customer_model_read": lambda _: {"workspace_id": WORKSPACE, "open_conflicts_only": True},
    "sfx.customer_model_decide": lambda _: {
        "workspace_id": WORKSPACE,
        "term_id": "order.amount",
        "definition_digest": "sha256:" + "0" * 64,
        "reason": "finance reports use it",
        "model_ref": _ref("sfx.customer_domain_model.v1", "sfx-customer-model:customer-domain-model"),
    },
    "sfx.regeneration_freeze": lambda _: _scenario(
        work_item_id="work-item-ref1",
        scenario_path="platform_proofs/scenarios/synthetic_orders",
        criteria=[{"criterion_id": "total", "statement": "the total equals the sum of the lines"}],
        data=[],
        measures=[],
        hand_built=[],
        hand_built_by=[],
    ),
    "sfx.regeneration_read": lambda _: _scenario(),
    "sfx.regeneration_judge": lambda _: _scenario(run_id="run-1", results=[]),
    "sfx.takeover_take": lambda _: _scenario(mission_id="mission-1", scenario_name="orders", documents=[]),
    "sfx.takeover_read": lambda _: _scenario(),
    "sfx.family_instantiate": lambda _: _scenario(
        family_id="reconciliation",
        customer_ref="customer-b",
        package_id="package-1",
        package_version="1.0.0",
        work_item_id="wi-copy",
    ),
    "sfx.family_reuse_measure": lambda _: _scenario(blueprint_ref=_BLUEPRINT, approval=_approval(), uses=[]),
    "sfx.family_reuse_read": lambda _: _scenario(),
    "sfx.data_holding_read": lambda _: _scenario(processing_id="processing-1"),
    "sfx.data_processing_delete": lambda _: _scenario(processing_id="processing-1"),
    "sfx.data_deletion_verify": lambda _: _scenario(processing_id="processing-1"),
    "sfx.customer_open": lambda _: {"workspace_id": WORKSPACE, "order": _CUSTOMER_ORDER},
    "sfx.customer_request_closure": lambda _: {"workspace_id": WORKSPACE, "reason_code": "contract-ended"},
    "sfx.customer_approve_closure": lambda _: {
        "workspace_id": WORKSPACE,
        "reviewed_digest": _DIGEST,
        "reason": "the contract ended",
    },
    "sfx.customer_close": lambda _: {
        "workspace_id": WORKSPACE,
        "approval": _human_ref(CustomerClosureApprovalRef, "CUSTOMER_CLOSURE"),
    },
    "sfx.audit_export_prepare": lambda _: {"workspace_id": WORKSPACE, "period": _AUDIT_PERIOD},
    "sfx.audit_export_approve": lambda _: {
        "workspace_id": WORKSPACE,
        "manifest": _audit_manifest(),
        "reviewed_digest": _DIGEST,
        "reason": "reviewed",
    },
    "sfx.audit_export_package": lambda _: {
        "workspace_id": WORKSPACE,
        "manifest": _audit_manifest(),
        "approval": _human_ref(AuditExportApprovalRef, "AUDIT_EXPORT"),
    },
    "sfx.links_propose": lambda _: _scenario(),
    "sfx.links_read": lambda _: _scenario(),
    "sfx.links_confirm": lambda _: _scenario(
        specification_ref=_ref("sfx.business_scenario_specification.v1", "ref1:specification"),
        offers=[],
        uses=[],
        states_no_links=True,
    ),
    "sfx.deploy": lambda _: _scenario(
        deployment_id="dep-1",
        environment_class="LAB",
        package=_deployed("1.1.0"),
        decision_id="decision-new",
        rollback={"package": _deployed("1.0.0"), "decision_id": "decision-old"},
        start={"schedule": None, "event_types": [], "person": True},
    ),
    "sfx.deployment_suspend": lambda _: _scenario(deployment_id="dep-1", cause_code="wrong-results"),
    "sfx.incident_assess": lambda _: _scenario(incident_id="inc-1", evidence=[]),
    "sfx.deployment_resume": lambda _: _scenario(deployment_id="deployment-1", reason_code="cause-removed"),
    "sfx.handover_publish": lambda _: _scenario(
        output_id="invoice",
        result_key="2027-01",
        content_base64="e30=",
        media_type="application/json",
        data_origin="SYNTHETIC",
        simulated=True,
    ),
    "sfx.handover_withdraw": lambda _: _scenario(output_id="invoice", result_key="2027-01", reason="wrong input"),
    "sfx.handover_read_result": lambda _: _scenario(output_id="invoice", result_key="2027-01"),
    "sfx.handover_receipts": lambda _: _scenario(),
    "sfx.model_test": lambda _: {"workspace_id": WORKSPACE, "connection_id": "local", "model": "llama3.1:8b"},
    "sfx.show": _artifact,
    "sfx.canonicalize": _artifact,
    "sfx.open_session": lambda _: _scenario(session_id="chat-1", work_item_id="work-item-ref1"),
    "sfx.save_session": _save_session,
    "sfx.resume_session": lambda _: _scenario(),
    "sfx.approve_blueprint": lambda _: _scenario(
        blueprint_ref=_BLUEPRINT,
        reviewed_digest=_DIGEST,
        reason="Reviewed.",
        decision_proposal=TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    ),
    "sfx.reject_blueprint": lambda _: _scenario(
        blueprint_ref=_BLUEPRINT,
        reviewed_digest=_DIGEST,
        reason="The plan misses an integration.",
        decision_proposal=TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    ),
    "sfx.plan_tests": lambda _: {"workspace_id": WORKSPACE, "approval_ref": "approval-1", "planning": _planning()},
    "sfx.submit_engineering": lambda _: {"workspace_id": WORKSPACE, "request": handoff_request()},
    "sfx.show_job": lambda _: _scenario(job_id="job-1"),
    "sfx.run_job": lambda _: _scenario(job_id="job-1"),
    "sfx.check_safety": lambda _: _scenario(job_id="job-1"),
    "sfx.run_sandbox": lambda _: _scenario(job_id="job-1", run_id="run-1", test_plan_ref=_TEST_PLAN),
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
    "sfx.approve_dossier_export": lambda _: _scenario(
        dossier_ref=_DOSSIER,
        reviewed_digest=_DIGEST,
        reason="Reviewed.",
        decision_proposal=TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    ),
    "sfx.autonomy_read": _grant_query,
    "sfx.autonomy_status": _grant_query,
    "sfx.autonomy_record": _grant_request,
    "sfx.autonomy_revoke": _grant_revocation,
    "sfx.mission_pause": _mission_command,
    "sfx.mission_resume": _mission_command,
    "sfx.mission_revoke_grant": _mission_command,
    "sfx.lifecycle_read": lambda _: _sealed(LifecycleQuery, **_tenant_scoped(scenario_id="ref1")),
    "sfx.mission_status": _mission_command,
    "sfx.mission_stop": _mission_command,
    "sfx.catalog_list": lambda _: _sealed(CatalogListRequest, **_tenant_scoped(tag=None, include_retired=False)),
    "sfx.catalog_lookup": lambda _: _sealed(CatalogLookupRequest, **_package()),
    "sfx.catalog_list_package": lambda _: _sealed(
        CatalogListPackageRequest,
        **_tenant_scoped(scenario_id="ref1"),
        qualification_record_ref=_CERTIFICATION,
        title="Invoice matching",
        summary="LAB sandbox",
        tags=("finance",),
    ),
    "sfx.catalog_set_state": lambda _: _sealed(
        CatalogSetStateRequest, **_package(state="deprecated", reason="Replaced", replacement_package_id=None)
    ),
    "sfx.scenario_clone": lambda door: _sealed(
        ScenarioCloneRequest, **_package(scenario_id="ref1-copy", work_item_id="work-item-copy", door=door)
    ),
    "sfx.dossier_assemble": _dossier_request,
    "sfx.dossier_export": lambda _: _sealed(
        DossierExportRequest, **_tenant_scoped(scenario_id="ref1"), dossier_ref=_DOSSIER, approval=_approval()
    ),
    "sfx.value_estimate": _value_request,
    "sfx.value_handoff": _value_handoff,
    "sfx.open_scenario": _open_scenario,
    "sfx.intake_sources": _intake,
    "sfx.discovery_turn": lambda _: _scenario(action="START"),
    "sfx.store_specification": lambda _: _scenario(scenario_slug="invoice_validation"),
    "sfx.confirm_assumption": lambda _: _scenario(fact_id="assume:0-1"),
    "sfx.confirm_statement": lambda _: _scenario(version=1, list_name="business_rules", entry_id="BR-001"),
    "sfx.edit_discovery": lambda _: _scenario(set_facts={"group:actors": "Accountant"}),
    "sfx.read_interview": lambda _: _scenario(),
    "sfx.preview_specification": lambda _: _scenario(scenario_slug="invoice_validation"),
    "sfx.read_statement_sources": lambda _: _scenario(),
    "sfx.store_blueprint": lambda _: _scenario(claims=[_data(claim) for claim in claims()]),
    "sfx.store_mission": lambda _: _scenario(
        mission_id="mission-1", execution_mode="ASSISTED", acceptance_truth=_planning()["acceptance_truth"]
    ),
    "sfx.declare_metrics": lambda _: _scenario(
        mission_id="mission-1", work_item_id="work-item-ref1", rules=[_data(rule) for rule in RULES]
    ),
    "sfx.compare_candidates": lambda _: _scenario(
        mission_id="mission-1",
        work_item_id="work-item-ref1",
        comparison_id="comparison-1",
        declaration_digest=_DIGEST,
    ),
    "sfx.run_report": lambda _: _scenario(
        mission_id="mission-1", candidate_id="candidate-1", blueprint_ref=_BLUEPRINT, run_id="run-1"
    ),
    "sfx.export_package": lambda _: _scenario(
        job_id="job-1", mission_id="mission-1", candidate_id="candidate-1", run_id="run-1", scenario_origin="SYNTHETIC"
    ),
    "sfx.submit_delegated": _submit_delegated,
    "sfx.list_scenarios": lambda _: {"workspace_id": WORKSPACE, "limit": 10},
    "sfx.list_approvals": lambda _: {"workspace_id": WORKSPACE, "limit": 10},
    "sfx.list_rejections": lambda _: {"workspace_id": WORKSPACE, "limit": 10},
    "sfx.list_pending_approvals": lambda _: {"workspace_id": WORKSPACE, "limit": 10},
    "sfx.read_approval_package": lambda _: _scenario(version=1),
    "sfx.list_artifacts": lambda _: _scenario(limit=10),
    "sfx.list_versions": lambda _: _scenario(artifact_id="sfx:ref1:blueprint"),
    "sfx.read_version": lambda _: _scenario(artifact_id="sfx:ref1:blueprint", version=1),
    "sfx.diff_blueprint": lambda _: _scenario(from_version=1, to_version=1),
    "sfx.list_sandbox_runs": lambda _: _scenario(limit=10),
    "sfx.list_missions": lambda _: _scenario(limit=10),
    "sfx.list_candidates": lambda _: _scenario(limit=10),
    "sfx.list_metric_declarations": lambda _: _scenario(mission_id="mission-1", limit=10),
    "sfx.list_comparisons": lambda _: _scenario(mission_id="mission-1", limit=10),
    "sfx.read_comparison": lambda _: _scenario(mission_id="mission-1", comparison_id="comparison-1"),
    "sfx.read_evidence": lambda _: _scenario(evidence_ref="sfx-run:ref1:run:sha256:0"),
    "sfx.read_rule_checks": lambda _: _scenario(run_id="run-1"),
    "sfx.compare_versions": lambda _: _scenario(artifact_id="sfx:ref1:blueprint", from_version=1, to_version=1),
    "sfx.read_steps": lambda _: _scenario(),
    "sfx.record_qualification": lambda _: _scenario(
        job_id="job-1",
        checks=[{"check_id": "HO-1", "status": "PASS", "evidence_ref": "evidence-review"}],
        verdict="PASS",
        limitations=[],
        **_RUN,
    ),
    "sfx.certify_sandbox": lambda _: _scenario(
        qualification_ref=_ref("sfx.scenario_qualification_record.v1", "sfx:ref1:qualification"),
        reviewed_digest=_DIGEST,
        decision_proposal=TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    ),
    "sfx.store_integration_plan": lambda _: _scenario(
        blueprint_ref=_BLUEPRINT,
        integrations=[
            {
                "integration_id": "erp",
                "kind": "FIXTURE_ADAPTER",
                "adapter_ref": "erp.adapter",
                "settings": {},
                "secret_refs": [],
                "network_egress": {"mode": "DENY_ALL", "allowlist": []},
                "prod_q_required": False,
            }
        ],
    ),
    "sfx.record_iteration": lambda _: _scenario(job_id="job-1", mission_id="mission-1", candidate_id="candidate-1"),
    "sfx.verify_delivery": lambda _: _scenario(
        handoff_request_ref=_ref("sfx.engineering_handoff_request.v1", "sfx:ref1:engineering-handoff")
    ),
    "sfx.read_customer_map": lambda _: {"workspace_id": WORKSPACE},
    "sfx.request_rediagnosis": lambda _: {
        "workspace_id": WORKSPACE,
        "effect_ref": _ref("sfx.scenario_value_report.v1", "sfx:ref1:value-report"),
        "effect_scenario_id": "ref1",
        "diagnosis_scenario_id": "ref1",
        "deployment_id": "dep-1",
    },
    "sfx.compare_rediagnosis": lambda _: {
        "workspace_id": WORKSPACE,
        "effect_ref": _ref("sfx.scenario_value_report.v1", "sfx:ref1:value-report"),
        "diagnosis_scenario_id": "ref1",
    },
    "sfx.read_rediagnosis": lambda _: {
        "workspace_id": WORKSPACE,
        "effect_ref": _ref("sfx.scenario_value_report.v1", "sfx:ref1:value-report"),
        "diagnosis_scenario_id": "ref1",
    },
    "sfx.list_next_steps": lambda _: {"workspace_id": WORKSPACE},
    "sfx.choose_next_step": lambda _: {
        "workspace_id": WORKSPACE,
        "proposal_digest": _DIGEST,
        "opportunity_id": "opportunity-1",
        "reason": "checked",
    },
    "sfx.list_opportunities": lambda _: {"workspace_id": WORKSPACE},
    "sfx.decide_opportunity": lambda _: {
        "workspace_id": WORKSPACE,
        "opportunity_id": "opportunity-1",
        "choice": "ACCEPTED",
        "reason": "checked",
    },
    "sfx.open_opportunity_scenario": lambda _: {
        "workspace_id": WORKSPACE,
        "opportunity_id": "opportunity-1",
        "language": "en",
        "domain": "finance",
        "business_objective": "recover the loss",
        "data_classification": "INTERNAL",
    },
    "sfx.compose_proposal": lambda _: _scenario(work_item_id="work-1"),
    "sfx.read_proposal": lambda _: _scenario(),
    "sfx.approve_proposal": lambda _: _scenario(reviewed_digest=_DIGEST, reason="reviewed"),
    "sfx.export_proposal": _proposal_export,
    "sfx.propose_measurement_plan": lambda _: _scenario(work_item_id="work-1", terms=_PLAN_TERMS),
    "sfx.change_measurement_plan": lambda _: _scenario(terms=_PLAN_TERMS, reason="re-read"),
    "sfx.read_measurement_plans": lambda _: _scenario(),
    "sfx.approve_measurement_plan": lambda _: _scenario(reviewed_digest=_DIGEST, reason="reviewed"),
    "sfx.schedule_diagnosis": lambda _: _scenario(
        deployment_id="deployment-1",
        qualification_ref=_reference(c.ScenarioQualificationRecord),
        blueprint_ref=_reference(c.ScenarioBlueprint),
        approval=_approval(),
        limits=_DIAGNOSIS_LIMITS,
    ),
    "sfx.stop_diagnosis": lambda _: _scenario(deployment_id="deployment-1"),
    "sfx.read_schedule_approval": lambda _: _scenario(deployment_id="deployment-1"),
    "sfx.list_runs": lambda _: _scenario(deployment_id="deployment-1"),
    "sfx.read_deployment": lambda _: _scenario(deployment_id="deployment-1"),
    "sfx.declare_indicator_plan": lambda _: _scenario(
        work_item_id="work-1",
        deployment_id="deployment-1",
        indicators=_INDICATORS,
        detect_within_seconds=300,
        sampling={"size": 5, "seed": "seed-1", "min_pass": 8_000},
    ),
}


def sample(operation_id: str, door: Door) -> dict[str, Any]:
    """Valid input of ``operation_id``; a missing sample is a failure, never a skip."""
    if operation_id not in SAMPLES:
        raise AssertionError(f"{operation_id} has no sample command in {__name__}")
    return SAMPLES[operation_id](door)
