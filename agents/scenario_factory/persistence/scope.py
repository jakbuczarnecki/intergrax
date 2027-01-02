# © Artur Czarnecki. All rights reserved.

"""Tenant/workspace scope of every persistence call and the SFX artifact id convention."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import SfxScopeViolation

#: The one work item of a workspace that holds catalog entries and nothing else (ADR-SFX-005).
CATALOG_WORK_ITEM = "sfx-catalog"
#: The family assets of a workspace (SFP-S12-01): their own work item, so scenario listing stays as it is.
FAMILY_ASSET_WORK_ITEM = "sfx-family-assets"
FAMILY_ASSET_SCHEMA_ID = "sfx.family_asset_entry.v1"
FAMILY_ASSET_KIND = "family-asset"
#: The one work item of a workspace that holds its model choices and nothing else.
MODEL_CONFIGURATION_WORK_ITEM = "sfx-model-configuration"
MODEL_CONFIGURATION_KIND = "model-configuration"
#: The one work item of a workspace that holds the customer domain model and nothing else (SFP-S16-03).
CUSTOMER_MODEL_WORK_ITEM = "sfx-customer-model"
CUSTOMER_MODEL_KIND = "customer-domain-model"
LIFECYCLE_KIND = "lifecycle"
SESSION_STATE_KIND = "session-state"
MISSION_KIND = "mission"
ITERATION_KIND = "candidate-iteration"
# Written only by a trusted component through its own path, never through the generic append.
AUTONOMY_GRANT_KIND = "autonomy-grant"
SAFETY_REPORT_KIND = "safety-report"
EVALUATION_REPORT_KIND = "evaluation-report"
EVALUATION_VERDICT_KIND = "evaluation-verdict"
ENGINEERING_JOB_KIND = "engineering-job"
METRIC_DECLARATION_KIND = "metric-declaration"
CANDIDATE_COMPARISON_KIND = "candidate-comparison"
CANDIDATE_COMPARISON_REPORT_KIND = "candidate-comparison-report"
SANDBOX_RUN_KIND = "sandbox-run"
CATALOG_ENTRY_KIND = "catalog-entry"
CLONE_LINEAGE_KIND = "clone-lineage"
#: A scenario started from a family and the reuse counted for it (SFP-S12-03).
FAMILY_INSTANTIATION_KIND = "family-instantiation"
FAMILY_REUSE_KIND = "family-reuse"
TAKEOVER_KIND = "takeover"
ADMISSION_DOSSIER_KIND = "admission-dossier"
RUN_REPORT_KIND = "run-report"
VALUE_REPORT_KIND = "value-report"
ACTION_OUTCOME_KIND = "action-outcome"
SPECIFICATION_VALIDATION_KIND = "specification-validation"
ROOT_CAUSE_KIND = "root-cause"
OPPORTUNITY_CRITERIA_KIND = "opportunity-criteria"
OPPORTUNITY_ASSESSMENT_KIND = "opportunity-assessment"
STRATEGY_CRITERIA_KIND = "strategy-criteria"
STRATEGY_COMPARISON_KIND = "strategy-comparison"
STRATEGY_DECISION_KIND = "strategy-decision"
REGENERATION_COMPARISON_KIND = "regeneration-comparison"
PROCESSING_RECORD_KIND = "data-processing"
DATA_HOLDING_KIND = "data-holding"
DELETION_PROOF_KIND = "data-deletion-proof"
#: One composed version of a scenario in one environment (SFP-S11-02).
DEPLOYMENT_RECORD_KIND = "deployment-record"
INCIDENT_RECORD_KIND = "incident-record"
#: A finding of a diagnostic run (SFP-S8-02); written only by its service, which recomputes it.
DIAGNOSTIC_FINDING_KIND = "diagnostic-finding"
#: What the customer scenario register is built from besides catalog, lifecycle and deployment (SFP-S16-01).
SCENARIO_OWNER_KIND = "scenario-owner"
INTEGRATION_USE_KIND = "integration-use"
INTEGRATION_USE_APPROVAL_KIND = "integration-use-approval"
#: Production monitoring (SFP-S11-04).
INDICATOR_PLAN_KIND = "indicator-plan"
PRODUCTION_EVALUATION_KIND = "production-evaluation"
PRODUCTION_ALERT_KIND = "production-alert"
#: The measurement plan of a scenario (SFP-S10-04); written only by its service.
MEASUREMENT_PLAN_KIND = "measurement-plan"
#: One back-test run (SFP-S10-01); written only by the harness.
BACK_TEST_RUN_KIND = "back-test"
#: The proposal package of a scenario (SFP-S8-08); written only by its service.
PROPOSAL_PACKAGE_KIND = "proposal-package"
#: A passed qualification of a connection (SFP-S9-03); written only by its service, which runs it.
CONNECTION_QUALIFICATION_KIND = "connection-qualification"
OPPORTUNITY_SIGHTING_KIND = "opportunity-sighting"
OPPORTUNITY_DECISION_KIND = "opportunity-decision"
OPPORTUNITY_BUILD_KIND = "opportunity-build"
DIAGNOSIS_SCHEDULE_KIND = "diagnosis-schedule"
#: What a scenario uses from and offers to other scenarios (SFP-S16-02); written only by its service.
LINK_DECLARATION_KIND = "link-declaration"
#: A diagnosis repeated after a measured effect and its result (SFP-S16-06).
REDIAGNOSIS_REQUEST_KIND = "rediagnosis-request"
DIAGNOSIS_DELTA_KIND = "diagnosis-delta"
#: The confirmed links of one customer as one record, so two confirmations cannot both pass (SFP-S16-02).
LINK_GRAPH_WORK_ITEM = "sfx-link-graph"
LINK_GRAPH_KIND = "link-graph"
#: A handed-over result and what one receiver did with it (SFP-S16-04).
SCENARIO_RESULT_KIND = "scenario-result"
RESULT_RECEIPT_KIND = "result-receipt"
#: Opening and closing a customer (SFP-S13-08); written only by their services.
CUSTOMER_PROFILE_KIND = "customer-profile"
CUSTOMER_CLOSURE_REQUEST_KIND = "customer-closure-request"
CUSTOMER_CLOSURE_PROGRESS_KIND = "customer-closure-progress"
CUSTOMER_CLOSURE_PROOF_KIND = "customer-closure-proof"
RESERVED_KINDS = frozenset(
    {
        CONNECTION_QUALIFICATION_KIND,
        LIFECYCLE_KIND,
        SESSION_STATE_KIND,
        MISSION_KIND,
        ITERATION_KIND,
        AUTONOMY_GRANT_KIND,
        SAFETY_REPORT_KIND,
        EVALUATION_REPORT_KIND,
        EVALUATION_VERDICT_KIND,
        ENGINEERING_JOB_KIND,
        METRIC_DECLARATION_KIND,
        CANDIDATE_COMPARISON_KIND,
        CANDIDATE_COMPARISON_REPORT_KIND,
        SANDBOX_RUN_KIND,
        CATALOG_ENTRY_KIND,
        CLONE_LINEAGE_KIND,
        ADMISSION_DOSSIER_KIND,
        RUN_REPORT_KIND,
        VALUE_REPORT_KIND,
        ACTION_OUTCOME_KIND,
        SPECIFICATION_VALIDATION_KIND,
        ROOT_CAUSE_KIND,
        OPPORTUNITY_CRITERIA_KIND,
        OPPORTUNITY_ASSESSMENT_KIND,
        STRATEGY_CRITERIA_KIND,
        STRATEGY_COMPARISON_KIND,
        STRATEGY_DECISION_KIND,
        REGENERATION_COMPARISON_KIND,
        FAMILY_ASSET_KIND,
        FAMILY_INSTANTIATION_KIND,
        FAMILY_REUSE_KIND,
        PROCESSING_RECORD_KIND,
        "customer-audit",
        DATA_HOLDING_KIND,
        DELETION_PROOF_KIND,
        MODEL_CONFIGURATION_KIND,
        DEPLOYMENT_RECORD_KIND,
        INCIDENT_RECORD_KIND,
        DIAGNOSTIC_FINDING_KIND,
        SCENARIO_OWNER_KIND,
        INTEGRATION_USE_KIND,
        INTEGRATION_USE_APPROVAL_KIND,
        INDICATOR_PLAN_KIND,
        PRODUCTION_EVALUATION_KIND,
        PRODUCTION_ALERT_KIND,
        MEASUREMENT_PLAN_KIND,
        OPPORTUNITY_SIGHTING_KIND,
        OPPORTUNITY_DECISION_KIND,
        OPPORTUNITY_BUILD_KIND,
        DIAGNOSIS_SCHEDULE_KIND,
        LINK_DECLARATION_KIND,
        REDIAGNOSIS_REQUEST_KIND,
        DIAGNOSIS_DELTA_KIND,
        LINK_GRAPH_KIND,
        SCENARIO_RESULT_KIND,
        RESULT_RECEIPT_KIND,
        CUSTOMER_MODEL_KIND,
        BACK_TEST_RUN_KIND,
        PROPOSAL_PACKAGE_KIND,
        CUSTOMER_PROFILE_KIND,
        CUSTOMER_CLOSURE_REQUEST_KIND,
        CUSTOMER_CLOSURE_PROGRESS_KIND,
        CUSTOMER_CLOSURE_PROOF_KIND,
    }
)


@dataclass(frozen=True, slots=True)
class SfxScope:
    """Authenticated scope of the caller; supplied by the service layer, never by a record."""

    tenant_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        for name, value in (("tenant_id", self.tenant_id), ("workspace_id", self.workspace_id)):
            # The platform stores strip identifiers; refusing padding keeps scopes distinct.
            if not isinstance(value, str) or not value or value != value.strip():
                raise SfxScopeViolation(f"{name} must be a non-empty, unpadded string")

    def require(self, *, tenant_id: str, workspace_id: str) -> None:
        """Fail closed when a record claims another tenant or workspace."""
        if tenant_id != self.tenant_id or workspace_id != self.workspace_id:
            raise SfxScopeViolation("record scope does not match the caller scope")


def sfx_artifact_id(scenario_id: str, kind: str, *parts: str) -> str:
    """Deterministic ``work_artifact_id`` ``sfx:<scenario>:<kind>[:<part>]`` (ADR-SFX-002 D6)."""
    for value in (scenario_id, kind, *parts):
        if not value or ":" in value:
            raise SfxScopeViolation("artifact id segments must be non-empty and contain no ':'")
    return ":".join(("sfx", scenario_id, kind, *parts))


def require_scenario_artifact(scenario_id: str, artifact_id: str) -> str:
    """Return the kind segment of an artifact id that must belong to ``scenario_id``."""
    prefix = sfx_artifact_id(scenario_id, "x")[: -len("x")]
    if not artifact_id.startswith(prefix) or len(artifact_id) == len(prefix):
        raise SfxScopeViolation("artifact id does not belong to the scenario")
    return artifact_id[len(prefix) :].split(":", 1)[0]
