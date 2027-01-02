# © Artur Czarnecki. All rights reserved.

"""Deterministic JSON Schema export of the SFX contracts and drift checks.

One schema set (PC-1): the design contracts of this package and the records their owners declare
elsewhere in the factory. Only the design contracts have accepted design schemas to agree with.

Write the committed schemas::

    python -m agents.scenario_factory.contracts.schema_export

Verify them (and optionally their agreement with the accepted design schemas)::

    python -m agents.scenario_factory.contracts.schema_export --check --design-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from ..audit_export.records import AuditExportApprovalRef, CustomerAuditManifest
from ..autonomy.contracts import (
    AutonomyEnvelope,
    GrantQuery,
    GrantRequest,
    GrantRevocation,
    GrantStatus,
    SfxGrantRecord,
)
from ..backtest.contracts import BackTestRecord
from ..candidates.contracts import CandidateComparison, CandidateComparisonReport, MetricDeclaration
from ..catalog.family_records import FamilyAssetEntry
from ..catalog.instantiation_records import FamilyInstantiation, FamilyReuseRecord
from ..catalog.operations import (
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    ScenarioCloneRequest,
)
from ..catalog.reuse import ScenarioCloneLineage
from ..customer.contracts import (
    CustomerClosureApprovalRef,
    CustomerClosureProgress,
    CustomerClosureProof,
    CustomerClosureRequest,
    CustomerProfile,
)
from ..customer_map.contracts import CustomerMap, DiagnosisDelta, NextStepProposal, RediagnosisRequest
from ..customer_model.contracts import CustomerDomainModel
from ..deployment.contracts import DeploymentRecord
from ..deployment.incident_contracts import IncidentRecord
from ..discovery.finding_report import DiagnosticFindingsReport
from ..discovery.findings import DiagnosticFinding
from ..discovery.root_cause import RootCauseRecord
from ..dossier.models import DossierRequest
from ..dossier.operations import DossierExportRequest
from ..evaluation.contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from ..execution.action_records import ActionApprovalRef, ActionOutcome, ActionProposal
from ..execution.connection_records import ConnectionQualification
from ..execution.models import SandboxRunResult
from ..execution.recorded import SandboxRunRecord
from ..handover.contracts import ResultReceipt, ScenarioResult
from ..intake.classification import FieldClassificationRecord
from ..intake.manifest import SourceIntakeManifest
from ..intake.processing_contracts import CustomerDataProcessingRecord, DataDeletionProof, DataHoldingRecord
from ..intake.quality_contracts import DataQualityProfile
from ..intake.replica_contracts import SyntheticReplicaRecord
from ..links.contracts import LinkGraph, ScenarioLinkDeclaration
from ..measurement.contracts import MeasurementPlan
from ..metering.contracts import UsageCostStatement
from ..metering.reconcile import UsageReconciliation
from ..mission.operations import MissionCommand, MissionStatusView
from ..mission.receipts import MissionRunReceipt
from ..mission.step_job import MissionStepView
from ..model_configuration.contracts import ModelConfigurationRecord
from ..monitoring.contracts import ProductionAlert, ProductionEvaluationRecord, ProductionIndicatorPlan
from ..persistence.contracts import CandidateIteration, MissionRecord
from ..portfolio.contracts import OpportunityBuildEntry, OpportunityDecision, OpportunityPortfolio, OpportunitySighting
from ..proposal.contracts import ProposalApprovalRef, ProposalPackage
from ..regeneration.records import RegenerationComparisonRecord
from ..register.contracts import (
    CustomerScenarioRegister,
    IntegrationUse,
    IntegrationUseApproval,
    ScenarioOwnerDeclaration,
)
from ..resolution.inventory import SystemInventory
from ..resolution.strategy import SolutionStrategyComparison, StrategyCriteria
from ..resolution.strategy_decision import StrategyDecision
from ..safety.recorded import SafetyReportRecord
from ..scheduling.contracts import DiagnosisSchedule
from ..services.lifecycle_read import LifecycleQuery, LifecycleStreamView
from ..specification.domain_model import FamilyDomainModel
from ..specification.semantic_mapping import SemanticMapping
from ..specification.validation_record import SpecificationValidationRecord
from ..takeover.records import ScenarioTakeoverRecord
from ..value.contracts import CommercialHandoff, HandoffRequest, ValueRequest
from ..value.opportunity import OpportunityAssessment, OpportunityCriteria
from . import CONTRACTS, SfxRecord

SCHEMA_DIR: Final = Path(__file__).parent / "schemas"
_DIALECT = "https://json-schema.org/draft/2020-12/schema"
_ANNOTATIONS = frozenset({"$schema", "$id", "$defs", "$comment", "title", "description", "default"})
_NAMED_SUBSCHEMAS = frozenset({"properties", "patternProperties"})

#: Records declared by their owners outside this package: R2, request and handoff contracts.
OWNER_CONTRACTS: Final[tuple[type[SfxRecord], ...]] = (
    ActionApprovalRef,
    ActionOutcome,
    ActionProposal,
    AuditExportApprovalRef,
    AutonomyEnvelope,
    CandidateComparison,
    CandidateComparisonReport,
    CandidateIteration,
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    BackTestRecord,
    CommercialHandoff,
    CustomerAuditManifest,
    CustomerClosureApprovalRef,
    CustomerClosureProgress,
    CustomerClosureProof,
    CustomerClosureRequest,
    CustomerProfile,
    CustomerDataProcessingRecord,
    UsageCostStatement,
    UsageReconciliation,
    DataDeletionProof,
    DataHoldingRecord,
    DeploymentRecord,
    DiagnosisSchedule,
    IncidentRecord,
    DiagnosticFinding,
    DiagnosticFindingsReport,
    MeasurementPlan,
    DossierExportRequest,
    DataQualityProfile,
    DossierRequest,
    FamilyAssetEntry,
    FamilyInstantiation,
    FamilyReuseRecord,
    FamilyDomainModel,
    FieldClassificationRecord,
    GrantQuery,
    GrantRequest,
    GrantRevocation,
    GrantStatus,
    HandoffRequest,
    MetricDeclaration,
    LifecycleQuery,
    LifecycleStreamView,
    MissionCommand,
    MissionRecord,
    MissionRunReceipt,
    MissionStatusView,
    MissionStepView,
    OpportunityAssessment,
    OpportunityBuildEntry,
    OpportunityDecision,
    OpportunityPortfolio,
    OpportunitySighting,
    OpportunityCriteria,
    RootCauseRecord,
    RegenerationComparisonRecord,
    ModelConfigurationRecord,
    SafetyReportRecord,
    SpecificationValidationRecord,
    SandboxRunRecord,
    SandboxRunResult,
    ScenarioCloneLineage,
    ScenarioCloneRequest,
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
    ScenarioTakeoverRecord,
    SemanticMapping,
    SfxGrantRecord,
    SolutionStrategyComparison,
    SourceIntakeManifest,
    StrategyCriteria,
    StrategyDecision,
    SyntheticReplicaRecord,
    SystemInventory,
    ConnectionQualification,
    CustomerScenarioRegister,
    IntegrationUse,
    IntegrationUseApproval,
    ScenarioOwnerDeclaration,
    ScenarioLinkDeclaration,
    LinkGraph,
    ScenarioResult,
    ResultReceipt,
    CustomerDomainModel,
    CustomerMap,
    DiagnosisDelta,
    NextStepProposal,
    RediagnosisRequest,
    ProductionAlert,
    ProductionEvaluationRecord,
    ProductionIndicatorPlan,
    ProposalApprovalRef,
    ProposalPackage,
    ValueRequest,
)
SCHEMA_CONTRACTS: Final = CONTRACTS + OWNER_CONTRACTS

#: Deliberate differences from the design schemas: (schema_id, JSON path) -> reason.
DESIGN_DIFFERENCES: Final[Mapping[tuple[str, str], str]] = {
    ("sfx.scenario_approval_ref.v1", "/properties/approval_kind/enum"): (
        "Release 2 SFP-S7-05, SFP-S10-04: mappings and measurement plans use the same approval reference"
    ),
    **{
        ("sfx.discovery_record.v1", f"/properties/turns/items/properties/model_use/anyOf/0/properties/{name}"): (
            "Release 2 SFP-S13-09: a run record names the model configuration version and the cause of a failure"
        )
        for name in ("configuration_version", "failure")
    },
    **{
        (
            f"sfx.{name}.v1",
            "/properties/scenario_type",
        ): "Release 2 SFP-S8-01, SFP-S10-04: the diagnostic and measuring scenario types"
        for name in ("business_scenario_specification", "scenario_blueprint", "scenario_test_plan")
    },
    ("sfx.scenario_blueprint.v1", "/properties/link_declaration_ref"): (
        "Release 2 SFP-S16-02: the blueprint names the link declaration it was created under"
    ),
}


def schema_file_name(contract: type[SfxRecord]) -> str:
    return f"{contract.SCHEMA_ID}.schema.json"


def contract_schema(contract: type[SfxRecord]) -> dict[str, Any]:
    """JSON Schema of one contract, identified by its ``schema_version``."""
    schema = contract.model_json_schema(by_alias=True, mode="validation")
    return {"$schema": _DIALECT, "$id": contract.SCHEMA_ID, **schema}


def render_schema(contract: type[SfxRecord]) -> str:
    """Byte-stable text of one exported schema."""
    text = json.dumps(contract_schema(contract), indent=2, sort_keys=True, ensure_ascii=False)
    return text + "\n"


def export_schemas(directory: Path = SCHEMA_DIR) -> list[Path]:
    """Write every contract schema into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for contract in SCHEMA_CONTRACTS:
        path = directory / schema_file_name(contract)
        path.write_text(render_schema(contract), encoding="utf-8", newline="\n")
        written.append(path)
    return written


def drifted_schemas(directory: Path = SCHEMA_DIR) -> list[str]:
    """File names that are missing, stale or unexpected in ``directory``."""
    expected = {schema_file_name(contract): render_schema(contract) for contract in SCHEMA_CONTRACTS}
    actual = {path.name: path.read_text(encoding="utf-8") for path in directory.glob("*.schema.json")}
    return sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))


def _sort_key(node: Any) -> str:
    return json.dumps(node, sort_keys=True)


def _normalize(node: Any, definitions: Mapping[str, Any]) -> Any:
    """Reduce a schema to its validation meaning so that two spellings compare equal."""
    if isinstance(node, list):
        return [_normalize(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        siblings = {key: value for key, value in node.items() if key != "$ref"}
        node = {**definitions[node["$ref"].rsplit("/", 1)[-1]], **siblings}
    if isinstance(node.get("type"), list):
        rest = {key: value for key, value in node.items() if key != "type"}
        node = {"anyOf": [{"type": "null"} if name == "null" else {"type": name, **rest} for name in node["type"]]}
    result: dict[str, Any] = {}
    for key, value in node.items():
        if key in _ANNOTATIONS:
            continue
        if key in _NAMED_SUBSCHEMAS:
            result[key] = {name: _normalize(sub, definitions) for name, sub in value.items()}
        elif key in ("required", "enum"):
            result[key] = sorted(value, key=_sort_key)
        elif key in ("anyOf", "oneOf"):
            result["anyOf"] = sorted(_normalize(value, definitions), key=_sort_key)
        else:
            result[key] = _normalize(value, definitions)
    if "const" in result or "enum" in result:
        result.pop("type", None)
    return result


def normalized_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize(dict(schema), schema.get("$defs", {}))


def _differences(left: Any, right: Any, path: str) -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                found.append(f"{path}/{key}")
            else:
                found.extend(_differences(left[key], right[key], f"{path}/{key}"))
        return found
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [
            item
            for index, (a, b) in enumerate(zip(left, right, strict=True))
            for item in _differences(a, b, f"{path}/{index}")
        ]
    return [] if left == right and type(left) is type(right) else [path]


def design_differences(design_dir: Path) -> list[tuple[str, str]]:
    """Unlisted differences between the contracts and the accepted design schemas."""
    found: list[tuple[str, str]] = []
    for contract in CONTRACTS:
        design = json.loads((design_dir / schema_file_name(contract)).read_text(encoding="utf-8"))
        for path in _differences(normalized_schema(design), normalized_schema(contract_schema(contract)), ""):
            if (contract.SCHEMA_ID, path) not in DESIGN_DIFFERENCES:
                found.append((contract.SCHEMA_ID, path))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or check the SFX contract schemas.")
    parser.add_argument("--check", action="store_true", help="fail on drift; write nothing")
    parser.add_argument("--design-dir", type=Path, help="accepted design schemas to compare")
    args = parser.parse_args(argv)
    problems: list[str] = []
    if args.check:
        problems += [f"drift: {name}" for name in drifted_schemas()]
    else:
        print(f"wrote {len(export_schemas())} schemas to {SCHEMA_DIR}")
    if args.design_dir:
        problems += [
            f"design difference: {schema_id} {path}" for schema_id, path in design_differences(args.design_dir)
        ]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
