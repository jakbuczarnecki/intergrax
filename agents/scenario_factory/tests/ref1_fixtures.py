# © Artur Czarnecki. All rights reserved.

"""REF-1 (invoice matching) payloads for every SFX contract; illustrative values only."""

from __future__ import annotations

from typing import Any

from agents.scenario_factory import contracts as c

DIGEST = "sha256:" + "a" * 64
SHA = "b" * 40
NOW = "2026-01-15T09:30:00.000000Z"
HUMAN = {"principal_id": "user-operator", "actor_kind": "HUMAN"}
AGENT = {"principal_id": "agent-builder", "actor_kind": "AGENT"}
PACKAGE = {
    "package_id": "ref1.invoice-matching",
    "package_version": "0.1.0",
    "package_checksum": DIGEST,
}


def envelope(artifact_id: str, **overrides: Any) -> dict[str, Any]:
    return {
        "tenant_id": "tenant-lab",
        "workspace_id": "ws-1",
        "work_item_id": "wi-1",
        "scenario_id": "ref1",
        "artifact_id": artifact_id,
        "version": 1,
        "created_at": NOW,
        "created_by": HUMAN,
        **overrides,
    }


def ref(schema_id: str, artifact_id: str, version: int = 1) -> dict[str, Any]:
    return {
        "schema_id": schema_id,
        "artifact_id": artifact_id,
        "version": version,
        "canonical_digest": DIGEST,
    }


def payloads() -> dict[type[c.SfxRecord], dict[str, Any]]:
    """Fresh, valid field values (without digest) for CON-01..17."""
    spec_ref = ref("sfx.business_scenario_specification.v1", "spec-1")
    blueprint_ref = ref("sfx.scenario_blueprint.v1", "bp-1")
    return {
        c.BusinessProblemStatement: {
            **envelope("problem-1"),
            "problem_text_untrusted": "Faktury zakupowe są dopasowywane ręcznie 🧾",
            "language": "pl",
            "domain": "accounts payable",
            "business_objective": "Match invoices to purchase orders and goods receipts",
            "stakeholders": [{"role": "AP clerk", "concern": "manual matching time"}],
            "constraints": ["no real ERP effect", "LAB sandbox only"],
            "success_criteria": [{"criterion_id": "SC-1", "statement": "no duplicates"}],
            "data_classification": "CONFIDENTIAL",
            "source_door": "CLI",
        },
        c.DiscoveryRecord: {
            **envelope("discovery-1"),
            "problem_statement_ref": ref("sfx.business_problem_statement.v1", "problem-1"),
            "turns": [
                {
                    "turn_index": 0,
                    "question_id": "q-1",
                    "question_text": "Which documents are matched?",
                    "answer_text_untrusted": "Invoice, purchase order, goods receipt",
                    "answered_by": HUMAN,
                    "answer_kind": "ANSWERED",
                },
                {
                    "turn_index": 1,
                    "question_id": "q-2",
                    "question_text": "What is the daily volume?",
                    "answer_text_untrusted": None,
                    "answered_by": None,
                    "answer_kind": "SKIPPED",
                },
            ],
            "inferred_facts": [
                {
                    "fact_id": "f-1",
                    "statement": "Three-way match is required",
                    "source": "ANSWERED",
                    "confidence_bp": 9000,
                }
            ],
            "open_questions": ["What is the daily volume?"],
            "completeness_bp": 8750,
            "turn_recording_ref": None,
        },
        c.BusinessScenarioSpecification: {
            **envelope("spec-1"),
            "discovery_record_ref": ref("sfx.discovery_record.v1", "discovery-1"),
            "scenario_slug": "invoice_matching",
            "title": "Invoice matching",
            "objective": "Detect mismatches before payment",
            "actors": [{"actor_id": "clerk", "role": "AP clerk", "kind": "HUMAN"}],
            "inputs": [
                {
                    "input_id": "invoice",
                    "description": "Supplier invoice",
                    "data_classification": "CONFIDENTIAL",
                }
            ],
            "outputs": [{"output_id": "decision", "description": "Match decision"}],
            "business_rules": [{"rule_id": "vat", "statement": "VAT matches rules", "deterministic": True}],
            "decision_points": [
                {
                    "decision_id": "unknown-po",
                    "description": "Unknown purchase order",
                    "requires_human_approval": True,
                }
            ],
            "integrations_required": [{"integration_id": "erp", "purpose": "Read orders", "direction": "INBOUND"}],
            "non_functional": {"latency_p95_target_ms": 5000, "volume_per_day": None},
            "acceptance_criteria": [
                {
                    "criterion_id": "REF1-O-02",
                    "statement": "A duplicate invoice is rejected idempotently",
                    "measured_by": "duplicate fixture produces zero effects",
                }
            ],
            "field_provenance": {"title": "ANSWERED", "objective": "INFERRED"},
            "authority_level_requested": "L2",
        },
        c.CapabilityResolutionReport: {
            **envelope("resolution-1"),
            "specification_ref": spec_ref,
            "inventory_ref": {"inventory_version": "2026.01", "inventory_digest": DIGEST},
            "resolutions": [
                {
                    "requirement_id": "match",
                    "capability_id": None,
                    "resolution": "UNRESOLVED",
                    "rationale": "No capability row covers three-way matching",
                    "evidence_ref": None,
                }
            ],
            "unresolved_count": 1,
        },
        c.ScenarioBlueprint: {
            **envelope("bp-1"),
            "specification_ref": spec_ref,
            "resolution_report_ref": ref("sfx.capability_resolution_report.v1", "resolution-1"),
            "scenario_slug": "invoice_matching",
            "workspace_path": "applications/invoice_matching_scenario/",
            "capability_bindings": [
                {
                    "binding_id": "b-1",
                    "requirement_id": "match",
                    "capability_id": "rag.retrieval",
                    "resolution": "REUSE_WITH_CONFIGURATION",
                    "configuration_ref": None,
                }
            ],
            "agents": [{"agent_id": "matcher", "role": "matches", "lifecycle_state": "experimental"}],
            "tool_allowlist": [{"tool_id": "erp.read", "side_effect": "READ"}],
            "integration_plan_ref": None,
            "test_plan_ref": None,
            "authority_level": "L2",
            "environment_profile": "LAB",
        },
        c.IntegrationSetupPlan: {
            **envelope("integrations-1"),
            "blueprint_ref": blueprint_ref,
            "integrations": [
                {
                    "integration_id": "erp",
                    "kind": "FIXTURE_ADAPTER",
                    "adapter_ref": "erp.fixture",
                    "settings": {"page_size": 50, "dry_run": True, "region": "eu"},
                    "secret_refs": [{"name": "erp_auth", "secret_ref": "env:ERP_AUTH"}],
                    "network_egress": {"mode": "DENY_ALL", "allowlist": []},
                    "prod_q_required": False,
                }
            ],
        },
        c.ScenarioTestPlan: {
            **envelope("test-plan-1"),
            "blueprint_ref": blueprint_ref,
            "test_cases": [
                {
                    "test_id": "t-duplicate",
                    "kind": "NEGATIVE",
                    "description": "Duplicate invoice",
                    "fixture_ref": "fixture.duplicate",
                    "expected_outcome": "rejected",
                    "acceptance_criterion_ids": ["REF1-O-02"],
                }
            ],
            "eval_suites": [{"suite_id": "s-1", "metric": "accuracy", "target_ref": "OD-SFX-07"}],
            "authority_level": "L2",
        },
        c.EngineeringHandoffRequest: {
            **envelope("handoff-1"),
            "blueprint_ref": blueprint_ref,
            "blueprint_digest": DIGEST,
            "approval_ref": "approval-1",
            "mode": "AGENTIC_ENGINEERING",
            "workspace_path": "applications/invoice_matching_scenario/",
            "sef_intent_draft": {
                "intent_id": "intent-1",
                "text_untrusted": "Build the approved blueprint",
                "operator_id": "user-operator",
                "created_at": NOW,
            },
        },
        c.ScenarioRunReport: {
            **envelope("run-1"),
            "blueprint_ref": blueprint_ref,
            "package": PACKAGE,
            "run_id": "run-1",
            "measurement_sha": SHA,
            "authority_level": "L2",
            "environment_profile": "LAB",
            "started_at": NOW,
            "finished_at": "2026-01-15T09:31:00.000000Z",
            "outcome": "SUCCEEDED",
            "test_results": [{"test_id": "t-duplicate", "status": "PASS", "evidence_ref": None}],
            "measurements": {
                "latency_p50_ms": 120,
                "latency_p95_ms": 400,
                "throughput_per_minute": None,
                "tokens_total": 1000,
                "cost_minor_units": 12,
                "currency": "PLN",
            },
            "evidence_refs": ["evidence-1"],
            "proof_artifact_path": ".tmp/proof/sfx/run-1/",
        },
        c.ScenarioValueReport: {
            **envelope("value-1"),
            "run_report_refs": [ref("sfx.scenario_run_report.v1", "run-1")],
            "currency": "PLN",
            "assumptions": [{"assumption_id": "a-1", "statement": "volume", "source": "ESTIMATED"}],
            "baseline": {
                "manual_minutes_per_case": 12,
                "cases_per_month": 800,
                "cost_per_hour_minor_units": 9000,
            },
            "projected": {"automated_share_bp": 7000, "run_cost_per_case_minor_units": 15},
            "estimate": {"savings_per_month_minor_units": 996000, "payback_months": "3.50"},
            "basis": "ESTIMATE",
        },
        c.ScenarioCatalogEntry: {
            **envelope("catalog-1"),
            "scenario_work_item_id": "wi-1",
            **PACKAGE,
            "listing_state": "listed",
            "title": "Invoice matching",
            "summary": "Three-way match in the LAB sandbox",
            "tags": ["finance", "accounts-payable"],
            "blueprint_ref": blueprint_ref,
            "qualification_record_ref": None,
            "max_authority_level": "L2",
            "certification_scope": "SANDBOX_ONLY",
            "deprecation": None,
        },
        c.SfxSessionState: {
            **envelope("session-1"),
            "chat_session_id": "chat-1",
            "door": "STUDIO",
            "current_stage": "DISCOVER",
            "lifecycle_state_snapshot": "DRAFT",
            "active_artifact_refs": [ref("sfx.business_problem_statement.v1", "problem-1")],
            "pending_question_ids": ["q-2"],
            "resume_cursor": None,
        },
        c.ScenarioApprovalRef: {
            "tenant_id": "tenant-lab",
            "workspace_id": "ws-1",
            "work_item_id": "wi-1",
            "binding_id": "binding-1",
            "approval_kind": "BLUEPRINT_APPROVAL",
            "work_artifact_version_ref": {
                "work_artifact_id": "wa-1",
                "work_artifact_version_id": "wav-1",
            },
            "approved_artifact_digest": DIGEST,
            "decision_proposal_ref": {
                "decision_id": "dec-1",
                "lineage_version": "1",
                "branch_id": "main",
            },
            "approver": HUMAN,
            "created_at": NOW,
        },
        c.ScenarioLifecycleRecord: {
            **envelope("lifecycle-1"),
            "event_kind": "TRANSITION",
            "sequence": 1,
            "previous_record_digest": None,
            "from": None,
            "to": "DRAFT",
            "actor": HUMAN,
            "intervention_class": "DESIGNED_ANSWER",
            "subject_artifact_ref": None,
            "evidence_refs": [],
            "decision_binding_ref": None,
            "engineering_job_ref": None,
            "legacy_lifecycle_projection": "DESIGN",
            "reason": None,
        },
        c.EngineeringJobRecord: {
            **envelope("job-1"),
            "handoff_request_ref": ref("sfx.engineering_handoff_request.v1", "handoff-1"),
            "mode": "DETERMINISTIC_SCAFFOLD",
            "job_state": "SUCCEEDED",
            "assignment_id": "assign-1",
            "execution_link_id": None,
            "task_checkpoint_ref": {"task_id": "task-1", "checkpoint_id": "cp-1", "revision": 0},
            "sef_job_ref": None,
            "attempt": 1,
            "max_attempts": 3,
            "output": {
                "package": PACKAGE,
                "generated_tree_digest": DIGEST,
                "delivery_manifest_digest": None,
                "evidence_bundle_digest": None,
            },
            "failure": None,
        },
        c.ScenarioQualificationRecord: {
            **envelope("qualification-1"),
            "package": PACKAGE,
            "blueprint_digest": DIGEST,
            "engineering_job_ref": ref("sfx.engineering_job_record.v1", "job-1"),
            "measurement_sha": SHA,
            "qualification_level": "SANDBOX_CERTIFIED",
            "checks": [{"check_id": "HO-2", "status": "PASS", "evidence_ref": "evidence-1"}],
            "verdict": "PASS",
            "implementer": AGENT,
            "verifier": HUMAN,
            "evidence_bundle_digest": DIGEST,
            "limitations": ["fixture integrations only"],
            "certifies_production": False,
        },
        c.ScenarioAdmissionDossier: {
            **envelope("dossier-1"),
            "package": PACKAGE,
            "canonical_artifacts": [blueprint_ref, spec_ref],
            "engineering_evidence_bundle_digest": None,
            "qualification_record_refs": [ref("sfx.scenario_qualification_record.v1", "qualification-1")],
            "security_gate_results": [{"gate_id": "sast", "status": "PASS", "evidence_ref": "evidence-1"}],
            "required_integrations_for_prod_q": [
                {"integration_id": "erp", "kind": "erp", "prod_q_status": "NOT_QUALIFIED"}
            ],
            "known_limitations": [],
            "admission_owner_ref": None,
            "is_admission": False,
        },
    }


def build[R: c.SfxRecord](contract: type[R], **overrides: Any) -> R:
    return contract.sealed(**{**payloads()[contract], **overrides})
