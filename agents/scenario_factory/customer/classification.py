# © Artur Czarnecki. All rights reserved.

"""What closing a customer does with every kind the factory stores.

Every record schema is in exactly one of the two lists and every store of the deletion inventory has a
treatment; ``tests/customer/test_classification.py`` fails for a new one that is in neither, and closing
refuses a stored record of an unlisted kind before it touches anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from .contracts import StoreTreatment

#: Records that stay, each with its reason. None of them holds customer content.
KEPT_RECORD_SCHEMAS: Final[Mapping[str, str]] = {
    "sfx.customer_data_processing_record.v1": "the legal basis the data was processed under; terms, no data content",
    "sfx.customer_data_holding.v1": "the digests the deletion proof is checked against",
    "sfx.customer_data_deletion_proof.v1": "the proof of deletion of one processing: digests and store names",
    "sfx.customer_audit_manifest.v1": "what was exported before deletion: paths and digests",
    "sfx.customer_closure_request.v1": "the recorded decision to close: identifiers and the stated reason",
    "sfx.customer_closure_progress.v1": "what closing removed, by identifier and digest",
    "sfx.customer_closure_proof.v1": "the proof of closing itself: identifiers, digests and reasons",
}

_INVENTORY: Final = "no customer content per the store inventory; this operation does not reach it"

#: One entry per store of ``intake.stores.DATA_STORES``.
STORE_TREATMENT: Final[Mapping[str, tuple[StoreTreatment, str]]] = {
    "sfx.source_content": ("ERASED_VERIFIED", "released bytes erased by digest and read back"),
    "sfx.artifact_records": ("ERASED_VERIFIED", "record bodies erased and read back; the listed kinds stay"),
    "sfx.diagnostic_findings": ("ERASED_VERIFIED", "finding records are erased with the other record bodies"),
    "sfx.proposal_packages": ("ERASED_VERIFIED", "proposal records are erased with the other record bodies"),
    "sfx.typed_text": ("ERASED_VERIFIED", "record bodies erased; copies in session storage are listed as not proven"),
    "sfx.deployment_starts": ("KEPT", "identifiers, times and digests; they keep a start from running twice"),
    "sfx.suspension_state": ("KEPT", "identifiers and codes; the suspension keeps every deployment stopped"),
    "sfx.audit_export": ("KEPT", "the manifest holds paths and digests; written files are the customer's copy"),
    "sfx.intake_datasets": ("NOT_PERSISTED", "imported tables are never stored"),
    "sfx.pdf_work_files": ("NOT_PERSISTED", "temporary copies are removed after reading"),
    "sfx.engineering_files": ("KEPT", _INVENTORY),
    "sfx.report_packages": ("KEPT", _INVENTORY),
    "sfx.takeover_files": ("KEPT", _INVENTORY),
    "sfx.job_state": ("KEPT", _INVENTORY),
    "sfx.schema_files": ("KEPT", _INVENTORY),
    "platform.logs": ("NOT_PROVEN", "no erasure or search contract for logs"),
    "platform.backups": ("NOT_PROVEN", "backups and object versions cannot be reached"),
    "platform.event_store": ("NOT_PROVEN", "no erasure contract for runtime events"),
    "external.sub_processors": ("NOT_PROVEN", "ask each sub-processor for its own confirmation"),
}

#: Platform rows this operation cannot remove; named in every proof.
NOT_PROVEN_PLATFORM: Final[Mapping[str, str]] = {
    "platform.collaborative_work_rows": "work item and artifact rows stay: identifiers, digests, work item titles",
    "platform.decision_records": "recorded decisions, their reasons and bindings are kept by the platform",
    "platform.membership_rows": "revoked memberships, grants and operation profiles stay as identifiers",
    "sfx.scenario_runtime_storage": "what a deployed scenario stored for itself is not erased here",
    "platform.session_storage": "session storage belongs to the platform owner and is not erased here",
}

#: Every other record schema: its body is erased when the customer is closed.
ERASED_RECORD_SCHEMAS: Final = frozenset(
    {
        "sfx.action_approval_ref.v1",
        "sfx.action_outcome.v1",
        "sfx.action_proposal.v1",
        "sfx.audit_export_approval_ref.v1",
        "sfx.autonomy_envelope.v1",
        "sfx.autonomy_grant_query.v1",
        "sfx.autonomy_grant_record.v1",
        "sfx.autonomy_grant_request.v1",
        "sfx.autonomy_grant_revocation.v1",
        "sfx.autonomy_grant_status.v1",
        "sfx.back_test_run_record.v1",
        "sfx.business_problem_statement.v1",
        "sfx.business_scenario_specification.v1",
        "sfx.candidate_comparison.v1",
        "sfx.candidate_comparison_report.v1",
        "sfx.candidate_iteration.v1",
        "sfx.candidate_metric_declaration.v1",
        "sfx.capability_resolution_report.v1",
        "sfx.catalog_list_package_request.v1",
        "sfx.catalog_list_request.v1",
        "sfx.catalog_lookup_request.v1",
        "sfx.catalog_set_state_request.v1",
        "sfx.commercial_handoff.v1",
        "sfx.commercial_handoff_request.v1",
        "sfx.connection_qualification.v1",
        "sfx.customer_closure_approval_ref.v1",
        "sfx.customer_domain_model.v1",
        "sfx.customer_profile.v1",
        "sfx.customer_scenario_register.v1",
        "sfx.data_quality_profile.v1",
        "sfx.deployment_record.v1",
        "sfx.diagnosis_schedule.v1",
        "sfx.diagnostic_finding.v1",
        "sfx.diagnostic_findings_report.v1",
        "sfx.discovery_record.v1",
        "sfx.dossier_export_request.v1",
        "sfx.dossier_request.v1",
        "sfx.engineering_handoff_request.v1",
        "sfx.engineering_job_record.v1",
        "sfx.family_asset_entry.v1",
        "sfx.family_domain_model.v1",
        "sfx.family_instantiation.v1",
        "sfx.family_reuse_record.v1",
        "sfx.field_classification.v1",
        "sfx.incident_record.v1",
        "sfx.integration_setup_plan.v1",
        "sfx.integration_use.v1",
        "sfx.integration_use_approval.v1",
        "sfx.lifecycle_query.v1",
        "sfx.lifecycle_stream.v1",
        "sfx.measurement_plan.v1",
        "sfx.mission_command.v1",
        "sfx.mission_record.v1",
        "sfx.mission_run_receipt.v1",
        "sfx.mission_status.v1",
        "sfx.mission_step.v1",
        "sfx.model_configuration.v1",
        "sfx.opportunity_assessment.v1",
        "sfx.opportunity_build_entry.v1",
        "sfx.opportunity_criteria.v1",
        "sfx.opportunity_decision.v1",
        "sfx.opportunity_portfolio.v1",
        "sfx.opportunity_sighting.v1",
        "sfx.production_alert.v1",
        "sfx.production_evaluation_record.v1",
        "sfx.production_indicator_plan.v1",
        "sfx.proposal_approval_ref.v1",
        "sfx.proposal_package.v1",
        "sfx.regeneration_comparison_record.v1",
        "sfx.root_cause_record.v1",
        "sfx.safety_report.v1",
        "sfx.sandbox_run_record.v1",
        "sfx.sandbox_run_result.v1",
        "sfx.scenario_admission_dossier.v1",
        "sfx.scenario_approval_ref.v1",
        "sfx.scenario_blueprint.v1",
        "sfx.scenario_catalog_entry.v1",
        "sfx.scenario_clone_lineage.v1",
        "sfx.scenario_clone_request.v1",
        "sfx.scenario_evaluation_report.v1",
        "sfx.scenario_evaluation_verdict.v1",
        "sfx.scenario_lifecycle_record.v1",
        "sfx.scenario_link_declaration.v1",
        "sfx.scenario_owner_declaration.v1",
        "sfx.scenario_qualification_record.v1",
        "sfx.scenario_run_report.v1",
        "sfx.scenario_takeover_record.v1",
        "sfx.scenario_test_plan.v1",
        "sfx.scenario_value_report.v1",
        "sfx.scenario_value_request.v1",
        "sfx.semantic_mapping.v1",
        "sfx.sfx_session_state.v1",
        "sfx.solution_strategy_comparison.v1",
        "sfx.source_intake_manifest.v1",
        "sfx.specification_validation.v1",
        "sfx.strategy_criteria.v1",
        "sfx.strategy_decision.v1",
        "sfx.synthetic_replica_record.v1",
        "sfx.system_inventory.v1",
        "sfx.usage_cost_statement.v1",
        "sfx.usage_reconciliation.v1",
    }
)
