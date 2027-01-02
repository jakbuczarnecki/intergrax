# © Artur Czarnecki. All rights reserved.

"""The result type of every catalog operation: the model its ``record`` member carries.

The doors publish these; no door declares a result schema of its own. An empty tuple means the
operation answers ``record: null``.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel

from ..audit_export.operations import AuditExportPackageView
from ..audit_export.records import AuditExportApprovalRef, CustomerAuditManifest
from ..autonomy.contracts import GrantStatus, SfxGrantRecord
from ..candidates.contracts import CandidateComparisonReport, MetricDeclaration
from ..catalog.instantiation_records import FamilyInstantiation, FamilyReuseRecord
from ..catalog.reuse import ScenarioCloneLineage
from ..contracts import (
    CONTRACTS_BY_SCHEMA_ID,
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    EngineeringJobRecord,
    Identifier,
    IntegrationSetupPlan,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioCatalogEntry,
    ScenarioQualificationRecord,
    ScenarioRunReport,
    ScenarioTestPlan,
    ScenarioValueReport,
    SefIntentDraft,
    SefJobRef,
    SfxContractModel,
    SfxSessionState,
)
from ..contracts.base import ArrayOf
from ..customer.contracts import (
    CustomerClosureApprovalRef,
    CustomerClosureRequest,
    CustomerProfile,
)
from ..customer.operations import CustomerClosingView
from ..customer_map.contracts import DiagnosisDelta, RediagnosisRequest
from ..customer_model.contracts import CustomerDomainModel
from ..customer_model.operations import CustomerModelView
from ..deployment.contracts import DeploymentRecord
from ..deployment.incident_contracts import IncidentRecord
from ..dossier.models import DossierAssembly
from ..evaluation.contracts import ScenarioEvaluationVerdict
from ..execution.models import SandboxRunResult
from ..handover.contracts import ScenarioResult
from ..handover.operations import ReceiptPageView, WithdrawalView
from ..intake.manifest import SourceIntakeManifest
from ..intake.processing_contracts import DataDeletionProof, DataHoldingRecord
from ..links.contracts import ScenarioLinkDeclaration
from ..links.operations import LinkDeclarationView, LinkProposalsView
from ..measurement.contracts import MeasurementPlan
from ..mission.operations import MissionStatusView
from ..mission.step_job import MissionStepView
from ..model_configuration.contracts import ModelConfigurationRecord
from ..monitoring.contracts import ProductionIndicatorPlan
from ..persistence.contracts import CandidateIteration, MissionRecord
from ..portfolio import OpportunityBuildEntry, OpportunityDecision
from ..proposal.contracts import ProposalApprovalRef, ProposalPackage
from ..regeneration.records import RegenerationComparisonRecord
from ..register.contracts import IntegrationUse, IntegrationUseApproval, ScenarioOwnerDeclaration
from ..register.operations import IntegrationUseView, RegisterPageView
from ..safety.recorded import SafetyReportRecord
from ..scheduling.contracts import DiagnosisSchedule
from ..takeover.records import ScenarioTakeoverRecord
from ..value.contracts import CommercialHandoff
from .approval_reads import ApprovalPackageView, PendingApprovalListView, RejectionListView, RejectionSummary
from .customer_map_doors import CustomerMapPageView, NextStepPageView, RediagnosisView
from .delivery import DeliveryView
from .history_reads import (
    CandidateListView,
    ComparisonListView,
    ComparisonView,
    EvidenceView,
    MetricDeclarationListView,
    MissionListView,
    RuleCheckListView,
    SandboxRunListView,
    VersionComparisonView,
)
from .interview_reads import InterviewView, SpecificationPreviewView, StatementSourceListView
from .lifecycle_read import LifecycleStreamView
from .measurement_doors import MeasurementPlanPageView
from .model_operations import ModelTestView
from .model_views import ModelConfigurationView
from .package_export import PocPackageView
from .portfolio_doors import OpportunityPageView
from .product import DiscoveryTurnView
from .proposal_doors import ProposalExportView, ProposalView
from .reads import (
    VERSIONED_TYPES,
    ApprovalListView,
    ArtifactListView,
    BlueprintDiff,
    ScenarioListView,
    VersionListView,
)
from .run_doors import DeploymentView, RunListView
from .scheduling_doors import ScheduleApprovalView
from .steps import StepListView


class SessionOpenedView(SfxContractModel):
    """What ``sfx.open_session`` answers."""

    session_id: Identifier
    scenario_id: Identifier
    user_id: Identifier | None


class CatalogEntriesView(SfxContractModel):
    """What ``sfx.catalog_list`` answers."""

    entries: ArrayOf[ScenarioCatalogEntry]


#: Operations that answer ``canonical_json`` next to their record.
CANONICAL_JSON_OPERATIONS: Final = frozenset({"sfx.canonicalize", "sfx.dossier_export"})

_ANY_CONTRACT: Final[tuple[type[BaseModel], ...]] = tuple(
    contract for _, contract in sorted(CONTRACTS_BY_SCHEMA_ID.items())
)

RESULT_TYPES: Final[dict[str, tuple[type[BaseModel], ...]]] = {
    "sfx.validate": (),
    "sfx.show": _ANY_CONTRACT,
    "sfx.canonicalize": (),
    "sfx.open_session": (SessionOpenedView,),
    "sfx.save_session": (SfxSessionState,),
    "sfx.resume_session": (SfxSessionState,),
    "sfx.approve_blueprint": (ScenarioApprovalRef,),
    "sfx.reject_blueprint": (RejectionSummary,),
    "sfx.plan_tests": (ScenarioTestPlan,),
    "sfx.submit_engineering": (EngineeringJobRecord,),
    "sfx.show_job": (EngineeringJobRecord,),
    "sfx.run_job": (EngineeringJobRecord, MissionStepView),
    "sfx.check_safety": (SafetyReportRecord,),
    "sfx.run_sandbox": (SandboxRunResult,),
    "sfx.evaluate_run": (ScenarioEvaluationVerdict,),
    "sfx.show_verdict": (ScenarioEvaluationVerdict,),
    "sfx.prepare_engineering_draft": (SefIntentDraft,),
    "sfx.submit_agentic_handoff": (SefJobRef,),
    "sfx.declare_metrics": (MetricDeclaration,),
    "sfx.compare_candidates": (CandidateComparisonReport,),
    "sfx.submit_delegated": (SefJobRef,),
    "sfx.run_report": (ScenarioRunReport,),
    "sfx.export_package": (PocPackageView,),
    "sfx.record_iteration": (CandidateIteration,),
    "sfx.autonomy_record": (SfxGrantRecord,),
    "sfx.autonomy_read": (SfxGrantRecord,),
    "sfx.autonomy_revoke": (SfxGrantRecord,),
    "sfx.autonomy_status": (GrantStatus,),
    "sfx.mission_pause": (MissionStatusView,),
    "sfx.mission_resume": (MissionStatusView,),
    "sfx.mission_revoke_grant": (MissionStatusView,),
    "sfx.mission_status": (MissionStatusView,),
    "sfx.mission_stop": (MissionStatusView,),
    "sfx.lifecycle_read": (LifecycleStreamView,),
    "sfx.catalog_list": (CatalogEntriesView,),
    "sfx.catalog_lookup": (ScenarioCatalogEntry,),
    "sfx.catalog_list_package": (ScenarioCatalogEntry,),
    "sfx.catalog_set_state": (ScenarioCatalogEntry,),
    "sfx.scenario_clone": (ScenarioCloneLineage,),
    "sfx.dossier_assemble": (DossierAssembly,),
    "sfx.dossier_export": (),
    "sfx.value_estimate": (ScenarioValueReport,),
    "sfx.value_handoff": (CommercialHandoff,),
    "sfx.approve_dossier_export": (ScenarioApprovalRef,),
    "sfx.open_scenario": (BusinessProblemStatement,),
    "sfx.intake_sources": (SourceIntakeManifest,),
    "sfx.discovery_turn": (DiscoveryTurnView,),
    "sfx.confirm_assumption": (DiscoveryTurnView,),
    "sfx.confirm_statement": (DiscoveryTurnView,),
    "sfx.edit_discovery": (DiscoveryTurnView,),
    "sfx.read_interview": (InterviewView,),
    "sfx.preview_specification": (SpecificationPreviewView,),
    "sfx.read_statement_sources": (StatementSourceListView,),
    "sfx.model_configuration": (ModelConfigurationView,),
    "sfx.model_configure": (ModelConfigurationRecord,),
    "sfx.model_test": (ModelTestView,),
    # The scenario register and integration reuse.
    "sfx.deployment_suspend": (IncidentRecord,),
    "sfx.incident_assess": (IncidentRecord,),
    "sfx.deploy": (DeploymentRecord,),
    "sfx.deployment_resume": (IncidentRecord,),
    "sfx.handover_publish": (ScenarioResult,),
    "sfx.handover_withdraw": (WithdrawalView,),
    "sfx.handover_read_result": (ScenarioResult,),
    "sfx.handover_receipts": (ReceiptPageView,),
    "sfx.customer_model_read": (CustomerModelView,),
    "sfx.customer_model_decide": (CustomerDomainModel,),
    "sfx.regeneration_freeze": (RegenerationComparisonRecord,),
    "sfx.regeneration_read": (RegenerationComparisonRecord,),
    "sfx.regeneration_judge": (RegenerationComparisonRecord,),
    "sfx.takeover_take": (ScenarioTakeoverRecord,),
    "sfx.takeover_read": (ScenarioTakeoverRecord,),
    "sfx.family_instantiate": (FamilyInstantiation,),
    "sfx.family_reuse_measure": (FamilyReuseRecord,),
    "sfx.family_reuse_read": (FamilyReuseRecord,),
    "sfx.data_holding_read": (DataHoldingRecord,),
    "sfx.data_processing_delete": (DataDeletionProof,),
    "sfx.data_deletion_verify": (DataDeletionProof,),
    "sfx.links_propose": (LinkProposalsView,),
    "sfx.links_read": (LinkDeclarationView,),
    "sfx.links_confirm": (ScenarioLinkDeclaration,),
    # Opening and closing a customer, and the audit export of one tenant.
    "sfx.customer_open": (CustomerProfile,),
    "sfx.customer_request_closure": (CustomerClosureRequest,),
    "sfx.customer_approve_closure": (CustomerClosureApprovalRef,),
    "sfx.customer_close": (CustomerClosingView,),
    "sfx.audit_export_prepare": (CustomerAuditManifest,),
    "sfx.audit_export_approve": (AuditExportApprovalRef,),
    "sfx.audit_export_package": (AuditExportPackageView,),
    "sfx.register_read": (RegisterPageView,),
    "sfx.register_declare_owner": (ScenarioOwnerDeclaration,),
    "sfx.register_declare_use": (IntegrationUse,),
    "sfx.register_read_use": (IntegrationUseView,),
    "sfx.register_approve_use": (IntegrationUseApproval,),
    "sfx.store_specification": (BusinessScenarioSpecification,),
    "sfx.store_blueprint": (ScenarioBlueprint,),
    "sfx.store_mission": (MissionRecord,),
    "sfx.store_integration_plan": (IntegrationSetupPlan,),
    "sfx.record_qualification": (ScenarioQualificationRecord,),
    "sfx.certify_sandbox": (ScenarioQualificationRecord,),
    "sfx.verify_delivery": (DeliveryView,),
    "sfx.list_scenarios": (ScenarioListView,),
    "sfx.list_artifacts": (ArtifactListView,),
    "sfx.list_versions": (VersionListView,),
    "sfx.list_approvals": (ApprovalListView,),
    "sfx.list_rejections": (RejectionListView,),
    "sfx.list_pending_approvals": (PendingApprovalListView,),
    "sfx.read_approval_package": (ApprovalPackageView,),
    "sfx.diff_blueprint": (BlueprintDiff,),
    "sfx.read_version": VERSIONED_TYPES,
    "sfx.list_sandbox_runs": (SandboxRunListView,),
    "sfx.list_missions": (MissionListView,),
    "sfx.list_candidates": (CandidateListView,),
    "sfx.list_metric_declarations": (MetricDeclarationListView,),
    "sfx.list_comparisons": (ComparisonListView,),
    "sfx.read_comparison": (ComparisonView,),
    "sfx.read_evidence": (EvidenceView,),
    "sfx.read_rule_checks": (RuleCheckListView,),
    "sfx.compare_versions": (VersionComparisonView,),
    "sfx.read_steps": (StepListView,),
    "sfx.list_opportunities": (OpportunityPageView,),
    "sfx.decide_opportunity": (OpportunityDecision,),
    "sfx.open_opportunity_scenario": (OpportunityBuildEntry,),
    "sfx.compose_proposal": (ProposalPackage,),
    "sfx.read_proposal": (ProposalView,),
    "sfx.approve_proposal": (ProposalApprovalRef,),
    "sfx.export_proposal": (ProposalExportView,),
    "sfx.propose_measurement_plan": (MeasurementPlan,),
    "sfx.change_measurement_plan": (MeasurementPlan,),
    "sfx.read_measurement_plans": (MeasurementPlanPageView,),
    "sfx.approve_measurement_plan": (ScenarioApprovalRef,),
    "sfx.read_customer_map": (CustomerMapPageView,),
    "sfx.request_rediagnosis": (RediagnosisRequest,),
    "sfx.compare_rediagnosis": (DiagnosisDelta,),
    "sfx.read_rediagnosis": (RediagnosisView,),
    "sfx.list_next_steps": (NextStepPageView,),
    "sfx.choose_next_step": (OpportunityDecision,),
    "sfx.declare_indicator_plan": (ProductionIndicatorPlan,),
    "sfx.schedule_diagnosis": (DiagnosisSchedule,),
    "sfx.stop_diagnosis": (IncidentRecord,),
    "sfx.read_schedule_approval": (ScheduleApprovalView,),
    "sfx.list_runs": (RunListView,),
    "sfx.read_deployment": (DeploymentView,),
}
