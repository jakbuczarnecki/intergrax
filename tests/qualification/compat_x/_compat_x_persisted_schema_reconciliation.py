# © Artur Czarnecki. All rights reserved.

"""COMPAT-X: reconciliation of the persisted-schema detector findings (AFS-W3-22-P27).

The detector (``_compat_x_closed_world``) flags a class when its module has a ``model_dump`` call and a persistence
marker and the class has no ``schema_version`` field. It does not look at what is stored. This table assesses every
live finding by the exact ``(module_path, class_name)``: the record that really carries the content, its store and
that record's version status. The detector and the product names stay as they are; the pinned count is derived from
the table (``PERSISTED_WITHOUT_VERSION_FINDING_COUNT``). A class that is itself a durable unversioned schema is an
open blocker (``OPEN_BLOCKER``) and is never a reconciled row.

Evidence is ``EvidenceRef(path, line, anchor)``: the anchor text must be on that line, so a moved line is red.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.qualification.compat_x._compat_x_types import DiscoveryCandidate

_REPO_ROOT = Path(__file__).resolve().parents[3]

NOT_A_PERSISTED_SCHEMA: Final = "not_a_persisted_schema"
OPEN_BLOCKER: Final = "durable_unversioned_open_blocker"
_ASSESSMENTS: Final = frozenset({NOT_A_PERSISTED_SCHEMA, OPEN_BLOCKER})

# value_class: the class itself is checked for serialization; service_or_store: the carrier evidence is checked.
_VALUE: Final = "value_class"
_SERVICE: Final = "service_or_store"

_SERIALIZER_NAMES: Final = frozenset(
    {"model_dump", "model_dump_json", "asdict", "to_dict", "to_json", "dumps", "dump", "pickle"}
)


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    path: str
    line: int
    anchor: str


@dataclass(frozen=True, slots=True)
class PersistedSchemaFindingAssessment:
    module_path: str
    class_name: str
    kind: str
    reason: str
    evidence: tuple[EvidenceRef, ...]
    carrier_record: str
    carrier_store: str
    carrier_version_status: str
    assessment: str = NOT_A_PERSISTED_SCHEMA

    @property
    def key(self) -> tuple[str, str]:
        return (self.module_path, self.class_name)


_OWNER_ACCOUNTING_ONLY = (
    "versioned for the owner accounting only: payload key schema_version = "
    "aggregate_accounting_event.v1; the injectable store "
    "agent_design_search/sqlite_aggregate_accounting.py (adas_budget_scopes, "
    "adas_budget_executions) carries no schema version and is handled as "
    "product item AFS-W3-22-P69"
)

PERSISTED_SCHEMA_FINDING_RECONCILIATION: Final[tuple[PersistedSchemaFindingAssessment, ...]] = (
    PersistedSchemaFindingAssessment(
        "intergrax/agent_distribution/agent_contract_authority.py",
        "AgentPackageContractAuthorityService",
        _SERVICE,
        ("Service class: it validates and hands a record to its store and declares no stored field of its own."),
        (
            EvidenceRef(
                "intergrax/agent_distribution/agent_contract_authority.py",
                115,
                "class AgentPackageContractAuthorityService",
            ),
            EvidenceRef(
                "intergrax/agent_distribution/agent_contract_authority.py",
                53,
                "schema_version: str = SCHEMA_PACKAGE_AGENT_CONTRACT_AUTHORITY_V1",
            ),
        ),
        "PackageAgentContractAuthorityRecord",
        ("store.persist_package_contract_authority (sqlite_stores.py, in_memory_stores.py)"),
        "versioned: field schema_version = package_agent_contract_authority.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/agent_distribution/agent_contract_authority.py",
        "PackageAgentContractAuthorityError",
        _VALUE,
        "Exception class; an exception is raised, never stored.",
        (
            EvidenceRef(
                "intergrax/agent_distribution/agent_contract_authority.py",
                44,
                "class PackageAgentContractAuthorityError",
            ),
        ),
        "none: nothing is stored",
        "none",
        "not applicable",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/agent_distribution/runtime_revision_service.py",
        "RuntimeRevisionService",
        _SERVICE,
        (
            "Lifecycle service over the revision store; its model_dump calls "
            "compare two revisions in memory and write nothing."
        ),
        (
            EvidenceRef("intergrax/agent_distribution/runtime_revision_service.py", 36, "class RuntimeRevisionService"),
            EvidenceRef(
                "intergrax/agent_distribution/runtime_revision.py",
                93,
                "schema_version: str = SCHEMA_RUNTIME_REVISION_V1",
            ),
        ),
        "RuntimeRevision",
        "SqliteRuntimeRevisionStore (sqlite_stores.py)",
        "versioned: field schema_version = runtime_revision.v1",
    ),
    PersistedSchemaFindingAssessment(
        ("intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py"),
        "SQLiteProviderInvocationStore",
        _SERVICE,
        ("The store itself, not a stored schema; it versions its payloads and its table meta row."),
        (
            EvidenceRef(
                ("intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py"),
                114,
                "class SQLiteProviderInvocationStore",
            ),
            EvidenceRef(
                ("intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py"),
                77,
                'if data.get("schema_version") != SCHEMA_PROVIDER_INVOCATION_V1:',
            ),
            EvidenceRef(
                ("intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py"),
                40,
                '_SCHEMA_VERSION = "2"',
            ),
        ),
        "ProviderInvocation and ProviderInvocationOutcome payloads",
        ("provider_invocation_intents and provider_invocation_outcomes tables of this store"),
        (
            "versioned: payload schema_version (provider invocation v1, outcome v1) "
            "and a meta row schema_version 2 with a legacy 1 migration"
        ),
    ),
    PersistedSchemaFindingAssessment(
        ("intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py"),
        "DocumentStoreSuspendedExecutionOperationStore",
        _SERVICE,
        ("The store itself; the value it writes is the versioned backing envelope."),
        (
            EvidenceRef(
                ("intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py"),
                54,
                "class DocumentStoreSuspendedExecutionOperationStore",
            ),
            EvidenceRef(
                ("intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py"),
                49,
                '_DURABLE_SCHEMA_V1 = "suspended_operation_backing.v1"',
            ),
            EvidenceRef(
                ("intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py"),
                107,
                '"schema_version": _DURABLE_SCHEMA_V1,',
            ),
        ),
        "backing envelope holding the suspended operation descriptors",
        "the conditional document store behind this class",
        ("versioned: envelope schema_version = suspended_operation_backing.v1, a read of another version is refused"),
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/nexus/orchestration/long_running_bridge.py",
        "RuntimeEventPublisher",
        _VALUE,
        (
            "Callback protocol that publishes an event; it declares no field. The "
            "persist_checkpoint call in the module stores the task checkpoint, a "
            "different record."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/nexus/orchestration/long_running_bridge.py", 45, "class RuntimeEventPublisher"
            ),
            EvidenceRef(
                "intergrax/contracts/runtime_event.py", 66, "schema_version: str = RUNTIME_EVENT_SCHEMA_VERSION"
            ),
            EvidenceRef(
                "intergrax/runtime/long_running/checkpoint_resume_validation.py",
                42,
                "CANONICAL_TASK_CHECKPOINT_SCHEMA_VERSION",
            ),
        ),
        "RuntimeEvent (published) and the task checkpoint (persist_checkpoint)",
        "the event stream and the task checkpoint store",
        ("versioned: RuntimeEvent.schema_version and the canonical task checkpoint schema_version"),
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "ArmMeasurement",
        _VALUE,
        (
            "not a persisted schema: in-memory result of one arm measurement; its "
            "two numbers are passed to settle() and stored as fields of the "
            "accounting record."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 134, "class ArmMeasurement"
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                1394,
                "wall_seconds=measurement.wall_seconds,",
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 426, '"wall_seconds": record.wall_seconds'
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        ("ConsumptionRecord payload of the 'record' accounting event (wall_seconds, parallel_work)"),
        ("aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        "versioned: payload key schema_version = aggregate_accounting_event.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "_ArmMeter",
        _VALUE,
        ("not a persisted schema: private in-memory stopwatch whose only output is an ArmMeasurement."),
        (
            EvidenceRef("intergrax/runtime/adaptive/agent_design_search/search_controller.py", 154, "class _ArmMeter"),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                177,
                "def finish(self, token: int, started: float | None) -> ArmMeasurement:",
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 426, '"wall_seconds": record.wall_seconds'
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        ("ConsumptionRecord payload of the 'record' accounting event (wall_seconds, parallel_work)"),
        ("aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        "versioned: payload key schema_version = aggregate_accounting_event.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasAccountingSettings",
        _VALUE,
        (
            "not a persisted schema: construction-time bounds that are reserved "
            "through the accounting port; the reservation is the stored fact."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                298,
                "class AdasAccountingSettings",
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py",
                599,
                'self._emit(AccountingEvent(scope, "reserved", execution_id, payload))',
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        "'reserved' accounting event payload",
        ("owner accounting: aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        _OWNER_ACCOUNTING_ONLY,
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasEconomicsSettings",
        _VALUE,
        (
            "not a persisted schema: injection settings (model reference, sink, "
            "overhead); the sink receives an AdasEconomicReport and stores it."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                239,
                "class AdasEconomicsSettings",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
                203,
                (
                    "def record_economics(self, scope: AdasExperimentScope, search_run_id: "
                    "str, report: AdasEconomicReport) -> None:"
                ),
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
                81,
                'SCHEMA_ADAS_TRIAL_JOURNAL_V1 = "adas_trial_journal.v1"',
            ),
        ),
        "AdasEconomicReport payload",
        ("adas_economic_reports table, SQLiteAdasTrialJournal (sqlite_trial_journal.py)"),
        "versioned: payload key schema_version = adas_trial_journal.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasAdmissionContext",
        _VALUE,
        (
            "not a persisted schema: tenant and workspace of the admitted run, "
            "carried in memory; the stored rows hold the two ids as scope columns "
            "and as bundle fields."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 208, "class AdasAdmissionContext"
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py", 29, "tenant_id TEXT NOT NULL,"
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/contracts.py",
                2014,
                "schema_version: str = ADAS_CONTRACT_SCHEMA_VERSION",
            ),
        ),
        ("tenant_id and workspace_id columns of the accounting event row and fields of AgentCandidateEvidenceBundle"),
        ("aggregate_accounting_events table and adas_evidence_bundles table (sqlite_archive.py)"),
        (
            "versioned: event payload aggregate_accounting_event.v1 and bundle "
            "schema_version 1.0 (ADAS_CONTRACT_SCHEMA_VERSION)"
        ),
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasSelectionSettings",
        _VALUE,
        (
            "not a persisted schema: injection settings (policy, blinding salt, "
            "assessor, sink); the salt is never recorded. Content reaches storage "
            "as the selection report and as the bundle selection_policy record."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                216,
                "class AdasSelectionSettings",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                367,
                "# The blinding salt is a secret of the run and is never recorded.",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/selection_report.py",
                439,
                'SCHEMA_SELECTION_REPORT_V1 = "adas_selection_report.v1"',
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/contracts.py",
                2014,
                "schema_version: str = ADAS_CONTRACT_SCHEMA_VERSION",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/contracts.py",
                2037,
                "selection_policy: Mapping[str, AdasJsonValue] | None = None",
            ),
        ),
        ("SelectionReport (sink) and AgentCandidateEvidenceBundle.selection_policy"),
        ("SQLiteSelectionReportStore (selection_report.py) and adas_evidence_bundles table (sqlite_archive.py)"),
        ("versioned: report schema_version = adas_selection_report.v1 and bundle schema_version 1.0"),
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasPublicationSettings",
        _VALUE,
        (
            "not a persisted schema: publisher, identity, retention and a consent "
            "grant held in memory; publication creates a procedure record in the "
            "experience store."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                330,
                "class AdasPublicationSettings",
            ),
            EvidenceRef(
                ("intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py"),
                49,
                'SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1 = "adas_experience_procedure.v1"',
            ),
        ),
        "ProcedureRecord published through AdasExperienceMemory",
        ("procedural memory store; SQLiteAdasExperienceStore (sqlite_experience_store.py) is the durable one"),
        "versioned: payload key schema_version = adas_experience_procedure.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasTrialHistoryPort",
        _VALUE,
        ("Protocol of two methods; it declares no field. The stored value is the observation it is given."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 228, "class AdasTrialHistoryPort"
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
                194,
                ("def record(self, scope: AdasExperimentScope, observation: AdasTrialObservation) -> None:"),
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
                81,
                'SCHEMA_ADAS_TRIAL_JOURNAL_V1 = "adas_trial_journal.v1"',
            ),
        ),
        "AdasTrialObservation",
        "adas_trials table, SQLiteAdasTrialJournal (sqlite_trial_journal.py)",
        "versioned: payload key schema_version = adas_trial_journal.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasBudgetAccountingPort",
        _VALUE,
        ("Protocol of reserve and settle; it declares no field. The stored values are accounting events."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                249,
                "class AdasBudgetAccountingPort",
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py",
                599,
                'self._emit(AccountingEvent(scope, "reserved", execution_id, payload))',
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        "accounting event payloads (reserved, record)",
        ("owner accounting: aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        _OWNER_ACCOUNTING_ONLY,
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AdasExperiencePublisher",
        _VALUE,
        ("Protocol of one publish method; it declares no field. The stored value is the procedure record."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                316,
                "class AdasExperiencePublisher",
            ),
            EvidenceRef(
                ("intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py"),
                49,
                'SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1 = "adas_experience_procedure.v1"',
            ),
        ),
        "ProcedureRecord",
        "SQLiteAdasExperienceStore (sqlite_experience_store.py)",
        "versioned: payload key schema_version = adas_experience_procedure.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AgentDesignSearchController",
        _SERVICE,
        (
            "Orchestrating service. Its model_dump calls build the evidence records "
            "of other types, and _persist_report only hands a SelectionReport to "
            "the report sink; the class stores no schema of its own."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                429,
                "class AgentDesignSearchController",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
                1247,
                ("def _persist_report(self, search_run_id: str, report: SelectionReport | None) -> str | None:"),
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/selection_report.py",
                439,
                'SCHEMA_SELECTION_REPORT_V1 = "adas_selection_report.v1"',
            ),
        ),
        ("SelectionReport, AgentCandidateEvidenceBundle and the accounting events"),
        ("SQLiteSelectionReportStore, adas_evidence_bundles table, aggregate_accounting_events table"),
        ("versioned: adas_selection_report.v1, bundle schema_version 1.0, aggregate_accounting_event.v1"),
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "_ModelUsageDrain",
        _VALUE,
        (
            "Private Protocol of one method; it declares no field. Model usages are "
            "stored as the usages of the accounting record."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 273, "class _ModelUsageDrain"
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 165, "usages: tuple[ModelUsage, ...]"
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 426, '"wall_seconds": record.wall_seconds'
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        ("ConsumptionRecord payload of the 'record' accounting event (wall_seconds, parallel_work)"),
        ("aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        "versioned: payload key schema_version = aggregate_accounting_event.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "_ModelCallTiming",
        _VALUE,
        (
            "Private Protocol of one method; it declares no field. The measured "
            "seconds are stored as wall_seconds of the accounting record."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 280, "class _ModelCallTiming"
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 426, '"wall_seconds": record.wall_seconds'
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        ("ConsumptionRecord payload of the 'record' accounting event (wall_seconds, parallel_work)"),
        ("aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        "versioned: payload key schema_version = aggregate_accounting_event.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "_ModelCallRecorder",
        _VALUE,
        (
            "Private Protocol of one method; it declares no field. The recorded "
            "call is stored as the accounting 'record' event."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/search_controller.py", 287, "class _ModelCallRecorder"
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py",
                807,
                ('self._emit(AccountingEvent(scope, "record", call_id, _record_payload(record)))'),
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/aggregate_accounting.py", 426, '"wall_seconds": record.wall_seconds'
            ),
            EvidenceRef(
                "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
                18,
                'SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"',
            ),
        ),
        ("ConsumptionRecord payload of the 'record' accounting event (wall_seconds, parallel_work)"),
        ("aggregate_accounting_events table, SqliteAccountingEventLog (sqlite_accounting_store.py)"),
        "versioned: payload key schema_version = aggregate_accounting_event.v1",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "W2DesignSearchController",
        _SERVICE,
        (
            "Orchestrating service. It persists only the records of other types: "
            "trial records, the search result and the run report go to their versioned stores."
        ),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                234,
                "class W2DesignSearchController",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "W2ProposalStrategy",
        _VALUE,
        ("Protocol of the proposal strategy; it declares a method and no stored field."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                166,
                "class W2ProposalStrategy",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "W2RecallingStrategy",
        _VALUE,
        ("Protocol extension for strategies that recall experience; no stored field."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                179,
                "class W2RecallingStrategy",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "_StageStopped",
        _VALUE,
        ("Process-local control-flow exception; it is never written."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                193,
                "class _StageStopped",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "_ArmRuns",
        _VALUE,
        ("Process-local holder of the execution outcomes of one arm while a search runs."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                199,
                "class _ArmRuns",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
    PersistedSchemaFindingAssessment(
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "_Search",
        _VALUE,
        ("Process-local mutable state of one running search; only records of other types are stored."),
        (
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
                212,
                "class _Search:",
            ),
            EvidenceRef(
                "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
                34,
                'SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"',
            ),
        ),
        "W2SearchResult, W2TrialRecord and SearchRunReport",
        "adas_w2_records table (SQLiteW2Store), adas_search_run_reports table (SQLiteSelectionReportStore)",
        "versioned: adas_w2_record.v1 and the run report schema version",
    ),
)

PERSISTED_WITHOUT_VERSION_FINDING_COUNT: Final = len(PERSISTED_SCHEMA_FINDING_RECONCILIATION)
OPEN_BLOCKER_KEYS: Final = tuple(
    row.key for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION if row.assessment == OPEN_BLOCKER
)
RECONCILED_KEYS: Final = tuple(
    row.key for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION if row.assessment == NOT_A_PERSISTED_SCHEMA
)
# Keys that are open blockers by an explicit decision; a new open blocker needs this list to change.
EXPECTED_OPEN_BLOCKER_KEYS: Final[tuple[tuple[str, str], ...]] = ()

_SIGNAL_PREFIX: Final = "missing_schema_version:"


def live_finding_keys(candidates: Iterable[DiscoveryCandidate]) -> tuple[tuple[str, str], ...]:
    """The ``(module_path, class_name)`` of every ``defect.persisted_without_version`` candidate."""
    keys: list[tuple[str, str]] = []
    for candidate in candidates:
        if candidate.discovery_kind != "defect.persisted_without_version":
            continue
        signal = candidate.discovered_signal
        keys.append((candidate.path, signal.removeprefix(_SIGNAL_PREFIX)))
    return tuple(sorted(keys))


def _read_repo_source(path: str) -> str:
    return (_REPO_ROOT / path).read_text(encoding="utf-8")


def _is_serializer_call(node: ast.Call) -> bool:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    return name in _SERIALIZER_NAMES


def serialization_of_class(source: str, class_name: str) -> list[str]:
    """How a value class is serialized in its own module: a serializer in its body or around one of its names."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for inner in ast.walk(node):
                if isinstance(inner, ast.FunctionDef) and inner.name in _SERIALIZER_NAMES:
                    found.append(f"method:{inner.name}")
                if isinstance(inner, ast.Call) and _is_serializer_call(inner):
                    found.append("call_in_body")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_serializer_call(node):
            names = {
                n.id
                for arg in (*node.args, *(k.value for k in node.keywords))
                for n in ast.walk(arg)
                if isinstance(n, ast.Name)
            }
            if class_name in names:
                found.append("serializer_over_class_name")
    return found


def reconciliation_violations(
    live_keys: Iterable[tuple[str, str]],
    table: tuple[PersistedSchemaFindingAssessment, ...] = PERSISTED_SCHEMA_FINDING_RECONCILIATION,
    *,
    read_source: Callable[[str], str] = _read_repo_source,
) -> list[str]:
    """Every way the live findings and the table disagree; empty means reconciled."""
    found: list[str] = []
    live = tuple(live_keys)
    table_keys = [row.key for row in table]
    for key in sorted({k for k in table_keys if table_keys.count(k) > 1}):
        found.append(f"duplicate_row:{key[0]}::{key[1]}")
    for key in sorted(set(live) - set(table_keys)):
        found.append(f"unreconciled_finding:{key[0]}::{key[1]}")
    for key in sorted(set(table_keys) - set(live)):
        found.append(f"stale_row:{key[0]}::{key[1]}")
    if len(live) != len(set(live)):
        found.append("duplicate_live_finding")
    for row in table:
        tag = f"{row.module_path}::{row.class_name}"
        if row.assessment not in _ASSESSMENTS:
            found.append(f"bad_assessment:{tag}")
        if row.kind not in {_VALUE, _SERVICE}:
            found.append(f"bad_kind:{tag}")
        if not row.reason.strip() or not row.evidence:
            found.append(f"missing_reason_or_evidence:{tag}")
        if not (row.carrier_record.strip() and row.carrier_store.strip() and row.carrier_version_status.strip()):
            found.append(f"missing_carrier:{tag}")
        if row.assessment == OPEN_BLOCKER and row.key not in EXPECTED_OPEN_BLOCKER_KEYS:
            found.append(f"open_blocker:{tag}")
        for ref in row.evidence:
            try:
                lines = read_source(ref.path).splitlines()
            except OSError:
                found.append(f"evidence_file_missing:{tag}:{ref.path}")
                continue
            if not 1 <= ref.line <= len(lines) or ref.anchor not in lines[ref.line - 1]:
                found.append(f"evidence_moved:{tag}:{ref.path}:{ref.line}")
        if row.assessment == NOT_A_PERSISTED_SCHEMA and row.kind == _VALUE:
            try:
                serialized = serialization_of_class(read_source(row.module_path), row.class_name)
            except (OSError, SyntaxError):
                serialized = ["unreadable_module"]
            if serialized:
                found.append(f"reconciled_class_serialized:{tag}:{','.join(sorted(set(serialized)))}")
    return found
