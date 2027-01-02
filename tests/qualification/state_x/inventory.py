# © Artur Czarnecki. All rights reserved.

"""STATE-X canonical state-family inventory (SSOT; historical SX-F01..F15 + current F16+)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

STATE_X_P0_AUDITED_HEAD: Final[str] = "658cf95864970d7c8bde1c7005cf178747c68b55"

MANDATORY_FAMILY_IDS: Final[tuple[str, ...]] = tuple(f"SX-F{i:02d}" for i in range(1, 16))

HISTORICAL_BASE_FAMILY_IDS: Final[tuple[str, ...]] = MANDATORY_FAMILY_IDS


class ProjectionOrTruth(StrEnum):
    CANONICAL_TRUTH = "CANONICAL_TRUTH"
    DURABLE_COMPONENT_OF_CANONICAL_TRUTH = "DURABLE_COMPONENT_OF_CANONICAL_TRUTH"
    DERIVED_PROJECTION = "DERIVED_PROJECTION"
    READ_MODEL = "READ_MODEL"
    COORDINATION_ONLY = "COORDINATION_ONLY"
    CONFIGURATION_INPUT = "CONFIGURATION_INPUT"
    EPHEMERAL_RUNTIME_STATE = "EPHEMERAL_RUNTIME_STATE"
    BLOCKED_ARCHITECTURE_DECISION = "BLOCKED_ARCHITECTURE_DECISION"


class SemanticOwnershipRole(StrEnum):
    CANONICAL_OWNER = "CANONICAL_OWNER"
    COMPONENT_OWNER = "COMPONENT_OWNER"
    NO_TRUTH_OWNERSHIP = "NO_TRUTH_OWNERSHIP"


class AuthorityRole(StrEnum):
    MINT_AUTHORITY = "MINT_AUTHORITY"
    CONSTRAIN_CURRENT_AUTHORITY = "CONSTRAIN_CURRENT_AUTHORITY"
    HISTORICAL_EVIDENCE_ONLY = "HISTORICAL_EVIDENCE_ONLY"
    NOT_AUTHORITY_BEARING = "NOT_AUTHORITY_BEARING"


class IdentityRole(StrEnum):
    MINT_IDENTITY = "MINT_IDENTITY"
    PRESERVE_ON_RESTORE = "PRESERVE_ON_RESTORE"
    REFERENCE_ONLY = "REFERENCE_ONLY"
    NOT_IDENTITY_OWNER = "NOT_IDENTITY_OWNER"


class BackupRestoreResponsibility(StrEnum):
    PLATFORM_SUPPORTED_BACKUP_RESTORE = "PLATFORM-SUPPORTED BACKUP/RESTORE"
    BACKEND_OPERATOR_WITH_CONSISTENCY = (
        "BACKEND/OPERATOR RESPONSIBILITY WITH EXPLICIT PLATFORM CONSISTENCY REQUIREMENTS"
    )
    NOT_DURABLE_REBUILDABLE = "NOT DURABLE / REBUILDABLE PROJECTION"
    NOT_APPLICABLE = "NOT APPLICABLE"


class TenantAuditDisposition(StrEnum):
    PASS = "PASS"
    BLOCKED = "BLOCKED"
    NA_WITH_EVIDENCE = "N/A-WITH-EVIDENCE"


class StateFamilyP0Status(StrEnum):
    BASELINE_INVENTORIED = "BASELINE_INVENTORIED"
    READY_FOR_CHILD_CERTIFICATION = "READY_FOR_CHILD_CERTIFICATION"


class BlockerClassification(StrEnum):
    IN_SCOPE_BLOCKER = "IN-SCOPE BLOCKER"
    TRACKED_FREEZE_DEBT = "TRACKED FREEZE DEBT"
    ENVIRONMENT_TEST_ISSUE = "ENVIRONMENT/TEST ISSUE \u2014 EVIDENCE REQUIRED"
    SUPERSEDED = "SUPERSEDED WITH CURRENT-HEAD EVIDENCE"


@dataclass(frozen=True, slots=True)
class ContractReference:
    symbol: str
    path: str


def _cref(symbol: str, path: str) -> ContractReference:
    return ContractReference(symbol=symbol, path=path)


@dataclass(frozen=True, slots=True)
class StateFamilyInventoryEntry:
    family_id: str
    semantic_name: str
    semantic_owner: str
    semantic_ownership_role: SemanticOwnershipRole
    contract_references: tuple[ContractReference, ...]
    composition_owner: str
    production_paths: tuple[str, ...]
    implementation_symbols: tuple[str, ...]
    underlying_family_ids: tuple[str, ...]
    writers: tuple[str, ...]
    readers: tuple[str, ...]
    restore_consumers: tuple[str, ...]
    tenant_scope: str
    concurrency_control: str
    stale_state_rule: str
    authority_role: AuthorityRole
    identity_role: IdentityRole
    projection_or_truth: ProjectionOrTruth
    current_status: StateFamilyP0Status
    applicable_frz: tuple[str, ...]
    backup_restore_responsibility: BackupRestoreResponsibility
    tenant_audit_disposition: TenantAuditDisposition
    corrupt_partial_handling: str
    fork_retry_resume_notes: str
    external_effect_uncertainty_notes: str


@dataclass(frozen=True, slots=True)
class StateXKnownBlocker:
    blocker_id: str
    title: str
    owner_child: str
    classification: BlockerClassification
    evidence: str


STATE_X_KNOWN_BLOCKERS: Final[tuple[StateXKnownBlocker, ...]] = (
    StateXKnownBlocker(
        "SX-B01",
        "NexusLoop checkpoint_store typing vs wire_execution_terminal_store "
        "(GOV-X2 Q2-D1 / ExecutionTerminalPersistenceCapability)",
        "STATE-X-FINAL",
        BlockerClassification.SUPERSEDED,
        "STATE-X-R4 Q2-D1 PASS @ 61faf8f317125b996526ceceaf5754b9c28073d6: "
        "terminal_capability_from_task_checkpoint_store() in execution_terminal/persistence.py; "
        "reconciled STATE-X-FINAL @ 3e1c82f224a9f7d5a87555836c5fd80a3fdf22f7",
    ),
    StateXKnownBlocker(
        "SX-B02",
        "Checkpoint historical authority / missing task_snapshot semantics",
        "STATE-X-FINAL",
        BlockerClassification.SUPERSEDED,
        "STATE-X-R4-R1 validated_task_snapshot_from_checkpoint() + consumer convergence; "
        "R4 behavioral Q05 empty snapshot rejected; "
        "reconciled STATE-X-FINAL @ 3e1c82f224a9f7d5a87555836c5fd80a3fdf22f7",
    ),
    StateXKnownBlocker(
        "SX-B03",
        "R1-SQLITE-ENV-01 collaborative-work SQLite bootstrap",
        "STATE-X-FINAL",
        BlockerClassification.ENVIRONMENT_TEST_ISSUE,
        "CLASSIFIED @ 3e1c82f224a9f7d5a87555836c5fd80a3fdf22f7: default build/intergrax.db "
        "polluted (non-SQLite bytes); fresh INTERGRAX_RELATIONAL_DB isolates bootstrap; "
        "STATE-X semantic impact = NONE; PROD-Q/QUAL-X debt preserved",
    ),
)


_FRZ_STA_REC: Final[tuple[str, ...]] = (
    "FRZ-STA-01",
    "FRZ-STA-02",
    "FRZ-STA-03",
    "FRZ-STA-04",
    "FRZ-STA-05",
    "FRZ-STA-06",
    "FRZ-STA-07",
    "FRZ-STA-08",
    "FRZ-REC-01",
    "FRZ-REC-02",
    "FRZ-REC-03",
    "FRZ-REC-04",
    "FRZ-REC-05",
    "FRZ-REC-06",
    "FRZ-REC-07",
    "FRZ-REC-08",
    "FRZ-REC-09",
    "FRZ-REC-10",
    "FRZ-TEN-04",
    "FRZ-TEN-08",
)


def _frz(*codes: str) -> tuple[str, ...]:
    return codes


STATE_X_FAMILY_INVENTORY: Final[tuple[StateFamilyInventoryEntry, ...]] = (
    StateFamilyInventoryEntry(
        "SX-F01",
        "Task / Runtime Checkpoint State",
        "Long-running checkpoint subsystem (TaskCheckpoint + RuntimeCheckpoint semantics)",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "TaskCheckpointPersistence",
                "intergrax/runtime/long_running/persistence_contract.py",
            ),
        ),
        "Host/Nexus composition wires store; semantic owner remains long-running checkpoint",
        (
            "intergrax/runtime/long_running/store.py",
            "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        ),
        ("SQLiteTaskCheckpointStore", "PostgreSQLTaskCheckpointStore"),
        (),
        ("LongRunningCoordinator", "NexusLoop checkpoint save path", "Scheduler resume writer"),
        (
            "LongRunningCoordinator",
            "NexusLoop",
            "Debug/read surfaces via TaskCheckpointReader",
            "Scheduler",
        ),
        ("LongRunningCoordinator", "NexusLoop resume", "Background reentry admission"),
        "tenant_id on TaskCheckpoint; required on reader APIs",
        "expected_revision CAS on save; scheduler claim/fence tables colocated optional",
        "Stale revision → write rejection; resume validation rejects terminal/lineage mismatch",
        AuthorityRole.HISTORICAL_EVIDENCE_ONLY,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz(
            "FRZ-STA-01",
            "FRZ-STA-03",
            "FRZ-STA-05",
            "FRZ-STA-08",
            "FRZ-REC-01",
            "FRZ-REC-02",
            "FRZ-TEN-04",
            "FRZ-TEN-08",
        ),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Schema columns + JSON validation on load; CAS; malformed checkpoint resume paths",
        "Resume continues stream; retry/fork validated via lineage + attempt lifecycle (not checkpoint alone)",
        "Terminal/lineage/idempotency consulted before retry semantics",
    ),
    StateFamilyInventoryEntry(
        "SX-F02",
        "Runtime Execution Tree Snapshot",
        "Long-running checkpoint subsystem (component of RuntimeCheckpoint)",
        SemanticOwnershipRole.COMPONENT_OWNER,
        (
            _cref(
                "RuntimeCheckpoint",
                "intergrax/runtime/long_running/runtime_checkpoint.py",
            ),
            _cref(
                "ExecutionTreeSnapshot",
                "intergrax/runtime/long_running/execution_tree_checkpoint.py",
            ),
        ),
        "Embedded in TaskCheckpointPersistence payloads; not independent Nexus tree truth",
        ("intergrax/runtime/long_running/store.py",),
        ("ExecutionTreeSnapshot",),
        (),
        ("NexusLoop orchestration", "CheckpointBuilder"),
        ("Resume validation", "Nexus execution tree restore"),
        ("NexusLoop", "checkpoint_resume_validation"),
        "Scoped via parent TaskCheckpoint tenant/task",
        "Revision CAS on parent checkpoint stream",
        "Superseded tree via new checkpoint revision",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.DURABLE_COMPONENT_OF_CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-02", "FRZ-STA-08", "FRZ-REC-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Validated as part of checkpoint parse/resume",
        "Moves with checkpoint resume; no independent fork store",
        "N/A \u2014 structure not external-effect authority",
    ),
    StateFamilyInventoryEntry(
        "SX-F03",
        "Decision Durable Checkpoint State",
        "Decision orchestration / decision recovery plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "DecisionCheckpointPersistence",
                "intergrax/runtime/execution/decision_checkpoint_persistence.py",
            ),
            _cref(
                "DecisionCheckpointState",
                "intergrax/contracts/decision_checkpoint.py",
            ),
        ),
        "Execution host composition (Nexus/decision runtime bindings)",
        (
            "intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",
            "intergrax/runtime/execution/in_memory_decision_checkpoint_persistence.py",
            "intergrax/runtime/execution/postgresql_decision_checkpoint_persistence.py",
        ),
        (
            "SQLiteDecisionCheckpointPersistence",
            "InMemoryDecisionCheckpointPersistence",
            "PostgreSQLDecisionCheckpointPersistence",
        ),
        (),
        ("Decision recovery orchestration", "Active decision checkpoint binding"),
        ("Decision recovery", "Governance/decision resume consumers"),
        ("Decision recovery", "Decision orchestration resume"),
        "DecisionFinalizationKey.tenant_id in primary key",
        "snapshot_revision + expected_revision CAS (SQLite BEGIN IMMEDIATE)",
        "StaleDecisionCheckpointWriteError on revision mismatch",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-STA-03", "FRZ-STA-05", "FRZ-REC-04", "FRZ-REC-06", "FRZ-TEN-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Blob codec + restore_decision_checkpoint_state; CAS stale detection",
        "Distinct from task checkpoint; replay semantics owned by STATE-X-R2",
        "Paired with idempotency/terminal for effect certainty (R2)",
    ),
    StateFamilyInventoryEntry(
        "SX-F04",
        "Attempt Lifecycle State",
        "AttemptLifecycleService",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (_cref("AttemptLifecycleStore", "intergrax/contracts/attempt_lifecycle.py"),),
        "NexusLoop / queue workers / background execution composition",
        (
            "intergrax/runtime/execution/attempt_lifecycle/persistence.py",
            "intergrax/runtime/execution/attempt_lifecycle/service.py",
        ),
        (
            "InMemoryAttemptLifecycleStore",
            "KvAttemptLifecycleStore",
            "DocumentStoreAttemptLifecycleStore",
            "AttemptLifecycleService",
        ),
        (),
        ("AttemptLifecycleService",),
        ("NexusLoop", "Queue workers", "Background admission"),
        ("Resume/retry admission", "reentry_admission"),
        "tenant via run binding / store partition where durable",
        "generation + CAS on durable providers",
        "Must not re-derive from task checkpoint when store present",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-STA-05", "FRZ-REC-03", "FRZ-REC-05", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Schema version in encoded state; transition guards in service",
        "transition_to_next_attempt vs resume \u2014 R2 certification",
        "Terminal store consulted for retry authority",
    ),
    StateFamilyInventoryEntry(
        "SX-F05",
        "Execution Terminal State",
        "Execution terminal semantic plane (ExecutionTerminalService owner)",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref("ExecutionTerminalStore", "intergrax/contracts/execution_terminal.py"),
            _cref("ExecutionTerminalRecord", "intergrax/contracts/execution_terminal.py"),
        ),
        "wire_execution_terminal_store composition; not TaskCheckpointPersistence semantics",
        ("intergrax/runtime/execution/execution_terminal/persistence.py",),
        (
            "InMemoryExecutionTerminalStore",
            "KvExecutionTerminalStore",
            "DocumentStoreExecutionTerminalStore",
            "CheckpointStoreExecutionTerminalStore",
        ),
        (),
        ("ExecutionTerminalService", "Admission paths recording terminal outcomes"),
        ("Resume admission", "Background execution", "NexusLoop"),
        ("checkpoint_resume_validation", "reentry_admission"),
        "tenant_id on ExecutionTerminalRecord",
        "Provider-specific; normalize_terminal_record fail-closed",
        "Terminal denial on resume when sealed",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-STA-08", "FRZ-REC-02", "FRZ-REC-06", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "normalize_terminal_record; provider preconditions",
        "Terminal records persist; retry requires new attempt semantics",
        "Unknown external outcome must not bypass terminal/idempotency (R3/R2)",
    ),
    StateFamilyInventoryEntry(
        "SX-F06",
        "Execution Lineage Durable State",
        "Execution lineage subsystem",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "ExecutionLineagePersistence",
                "intergrax/contracts/execution_lineage.py",
            ),
        ),
        "Active lineage binding + host persistence wiring",
        (
            "intergrax/runtime/execution/lineage/persistence.py",
            "intergrax/runtime/execution/lineage/document_store_persistence.py",
        ),
        (
            "InMemoryExecutionLineagePersistence",
            "DocumentStoreExecutionLineagePersistence",
        ),
        (),
        ("Lineage persistence adapters", "Seal/segment writers"),
        ("checkpoint_resume_validation", "Resume orchestration"),
        ("checkpoint_resume_validation", "Long-running resume"),
        "tenant-scoped lineage keys",
        "Provider CAS / revision semantics per implementation",
        "Checkpoint cannot overwrite lineage truth",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-REC-04", "FRZ-REC-09", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Validation on load; segment seal checks",
        "Segment root vs checkpoint root matching on resume",
        "Lineage seal informs retry eligibility",
    ),
    StateFamilyInventoryEntry(
        "SX-F07",
        "Runtime Event / Evidence Persistence",
        "Runtime events / evidence plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "RuntimeEventPersistence",
                "intergrax/runtime/events/persistence_contract.py",
            ),
        ),
        "Observability composition; not recovery command source",
        (
            "intergrax/runtime/events/stores/sqlite_runtime_event_store.py",
            "intergrax/runtime/events/stores/memory_runtime_event_store.py",
            "intergrax/runtime/events/stores/document_backed_runtime_event_store.py",
            "intergrax/runtime/events/stores/validating_runtime_event_store.py",
        ),
        (
            "SQLiteRuntimeEventStore",
            "InMemoryRuntimeEventStore",
            "DocumentBackedRuntimeEventStore",
            "ValidatingRuntimeEventPersistence",
        ),
        (),
        ("Runtime event emitters", "Evidence adapters"),
        ("Observability", "Diagnostics", "Audit readers"),
        ("Not authoritative for resume commands",),
        "tenant on persisted events where required",
        "Append-oriented; integrity errors surfaced",
        "Not canonical execution authority",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.NOT_IDENTITY_OWNER,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-02", "FRZ-STA-07", "FRZ-REC-04", "FRZ-TEN-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.NA_WITH_EVIDENCE,
        "RuntimeEventPersistenceIntegrityError; schema validation",
        "Events do not fork execution truth",
        "Evidence does not prove external effect outcome alone",
    ),
    StateFamilyInventoryEntry(
        "SX-F08",
        "Run Trace / Read Projection",
        "Nexus tracing read plane",
        SemanticOwnershipRole.NO_TRUTH_OWNERSHIP,
        (
            _cref("RunTraceStore", "intergrax/contracts/run_trace_store.py"),
            _cref("RunTraceReader", "intergrax/contracts/run_trace_store.py"),
        ),
        "open_run_trace_store composition; debug/task event readers",
        (
            "intergrax/runtime/nexus/tracing/sqlite_run_trace_store.py",
            "intergrax/runtime/nexus/tracing/store.py",
        ),
        ("SQLiteRunTraceStore", "open_run_trace_store"),
        (),
        ("Nexus tracing writers", "Task event projection"),
        ("RunTraceReader", "Debug router", "Tool registry bindings"),
        ("Not used as resume truth",),
        "tenant on persisted runs where modeled",
        "Append/read model",
        "Stale trace does not override checkpoint",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.READ_MODEL,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-02", "FRZ-REC-04"),
        BackupRestoreResponsibility.NOT_DURABLE_REBUILDABLE,
        TenantAuditDisposition.NA_WITH_EVIDENCE,
        "Reader validation; not recovery gate",
        "Projection may rebuild from events/checkpoints",
        "N/A",
    ),
    StateFamilyInventoryEntry(
        "SX-F09",
        "Execution Budget Durable State",
        "Execution budget / cost plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "RunBudgetPersistence",
                "intergrax/runtime/execution/budget/persistence.py",
            ),
            _cref(
                "ExecutionBudgetLedger",
                "intergrax/runtime/execution/budget/ledger.py",
            ),
        ),
        "DurableRunBudgetLedgerFactory + host budget wiring",
        ("intergrax/runtime/execution/budget/persistence.py",),
        (
            "KvRunBudgetPersistence",
            "DocumentStoreRunBudgetPersistence",
            "DurableRunBudgetLedgerFactory",
        ),
        (),
        ("DurableRunBudgetLedgerFactory", "Budget enforcement hooks"),
        ("Budget enforcement", "Restore on resume hosts"),
        ("Resume budget restore",),
        "tenant partition on document/KV backends",
        "Persisted ledger snapshots; reservation semantics in ledger",
        "Configured RunBudget != persisted ledger (FRZ-STA-06)",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-06", "FRZ-STA-03", "FRZ-REC-09"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "RunBudgetPersistenceError on corrupt snapshots",
        "Restore reloads reservations/consumption \u2014 R3",
        "Budget does not gate external effect certainty",
    ),
    StateFamilyInventoryEntry(
        "SX-F10",
        "Idempotency State",
        "Side-effect deduplication plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (_cref("IdempotencyStore", "intergrax/contracts/idempotency_store.py"),),
        "Host/Nexus composition separate from checkpoint store",
        (
            "intergrax/runtime/tools/in_memory_idempotency_store.py",
            "intergrax/runtime/tools/sqlite_idempotency_store.py",
            "intergrax/distributed/providers/redis_idempotency_store.py",
            "intergrax/runtime/persistence/sqlite_composition.py",
        ),
        (
            "InMemoryIdempotencyStore",
            "SQLiteIdempotencyStore",
            "RedisIdempotencyStore",
            "create_sqlite_idempotency_store",
        ),
        (),
        ("Tool runtime", "Effect executors"),
        ("Replay/retry guards",),
        ("Recovery/replay eligibility",),
        "tenant-scoped keys per contract",
        "Key-level record CAS / upsert semantics per provider",
        "Must not heuristically rebuild from events if store exists",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.NOT_IDENTITY_OWNER,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-REC-04", "FRZ-REC-07", "FRZ-TEN-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Provider-specific record validation",
        "Shared across retries; fork may require new keys \u2014 R3",
        "Unknown outcome requires idempotency read \u2014 FRZ-REC-07",
    ),
    StateFamilyInventoryEntry(
        "SX-F11",
        "Compensation Queue State",
        "Compensation queue semantic owner",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "CompensationQueueStore",
                "intergrax/agents/persistence/compensation_queue_store.py",
            ),
        ),
        "Host composition (separate from Nexus checkpoint_store)",
        ("intergrax/agents/persistence/compensation_queue_store.py",),
        (
            "InMemoryCompensationQueueStore",
            "SQLiteCompensationQueueStore",
        ),
        (),
        ("Compensation processors",),
        ("Compensation workers",),
        ("Recovery compensation flows",),
        "tenant on queue records",
        "Claim/processing semantics per store",
        "Not a shadow scheduler",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.NOT_IDENTITY_OWNER,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-REC-07", "FRZ-REC-05"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "SQLite/queue validation",
        "Queue items terminal independently of checkpoint",
        "Compensation pairs with idempotency/terminal",
    ),
    StateFamilyInventoryEntry(
        "SX-F12",
        "Human Decision / HITL Persistence",
        "Human decision persistence plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "HumanDecisionPersistence",
                "intergrax/runtime/human/persistence_contract.py",
            ),
        ),
        "Human governance composition",
        (
            "intergrax/runtime/human/store.py",
            "intergrax/runtime/persistence/sqlite_composition.py",
        ),
        (
            "SQLiteHumanDecisionStore",
            "create_sqlite_human_decision_store",
        ),
        (),
        ("HITL flows", "Agent governance grant lifecycle"),
        ("Governance admission", "Audit"),
        ("Governance re-admission on resume \u2014 not authority reuse",),
        "tenant on human decision records",
        "Durable append/update per contract",
        "persisted human decision != reusable execution authority",
        AuthorityRole.HISTORICAL_EVIDENCE_ONLY,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-07", "FRZ-REC-02", "FRZ-TEN-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Contract validation on load",
        "Resume requires fresh governance admission",
        "Human evidence does not prove external effect",
    ),
    StateFamilyInventoryEntry(
        "SX-F13",
        "Scheduler Durable State",
        "Long-running scheduler (WHEN to resume)",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "ScheduledResumePersistence",
                "intergrax/runtime/long_running/scheduled_resume.py",
            ),
            _cref(
                "SchedulerLedger",
                "intergrax/runtime/long_running/persistence_contract.py",
            ),
        ),
        "Colocated in TaskCheckpointPersistence implementations; semantic scheduler owner",
        ("intergrax/runtime/long_running/store.py",),
        ("SQLiteTaskCheckpointStore",),
        (),
        ("Scheduler service", "claim_action writers"),
        ("Scheduler", "Resume dispatcher"),
        ("Scheduled resume consumer",),
        "ledger keys; tenant via scheduled resume rows",
        "claim_action lease/fence; has_action completion",
        "Scheduler does not mint execution authority",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.NOT_IDENTITY_OWNER,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-REC-01", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Claim lease expiry; action ledger",
        "Resume trigger only",
        "N/A",
    ),
    StateFamilyInventoryEntry(
        "SX-F14",
        "Agent Checkpoint State (ACP)",
        "Agent persistence / ACP step checkpoint plane",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "AgentCheckpointStore",
                "intergrax/agents/persistence/checkpoint_store.py",
            ),
        ),
        "Host resolve_host_agent_checkpoint_store; NexusLoop.agent_checkpoint_store surface",
        ("intergrax/agents/persistence/checkpoint_store.py",),
        (
            "InMemoryAgentCheckpointStore",
            "SQLiteAgentCheckpointStore",
        ),
        (),
        ("ACP agent steps",),
        ("Agent resume", "Host harness"),
        ("Agent-local resume",),
        "tenant_id on AgentRunCheckpoint",
        "expected_revision CAS on save",
        "Independent semantic family from TaskCheckpoint (agent-local durable state)",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-STA-01", "FRZ-STA-02", "FRZ-REC-03"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "CheckpointRevisionConflictError; step regression guards",
        "Agent run scoped \u2014 not task checkpoint fork",
        "SideEffectRecord coordination \u2014 SX-F15",
    ),
    StateFamilyInventoryEntry(
        "SX-F15",
        "Execution / Compensation / Side-Effect Recovery State",
        "Cross-family recovery coordination (underlying families retain semantic ownership)",
        SemanticOwnershipRole.NO_TRUTH_OWNERSHIP,
        (),
        "Nexus/host composition coordinates; each family retains semantic owner",
        ("intergrax/runtime/execution/decision_recovery.py",),
        (
            "resume_decision_from_durable_state",
            "reconcile_checkpoint_with_durable_finalization",
        ),
        ("SX-F01", "SX-F05", "SX-F10", "SX-F11"),
        ("Effect executors", "Compensation workers", "Recovery orchestration"),
        ("Recovery orchestration", "Admission"),
        ("Unified recovery admission",),
        "tenant continuity enforced in underlying families; F15 coordinates only",
        "Family-specific CAS/fencing in underlying stores",
        "No duplicated semantic truth across families",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.COORDINATION_ONLY,
        StateFamilyP0Status.BASELINE_INVENTORIED,
        _frz("FRZ-REC-04", "FRZ-REC-07", "FRZ-STA-02"),
        BackupRestoreResponsibility.NOT_APPLICABLE,
        TenantAuditDisposition.NA_WITH_EVIDENCE,
        "Per-family corrupt handling; R3/R2 certification",
        "resume != retry != fork \u2014 family-specific",
        "FRZ-REC-07 matrix \u2014 R2/R3",
    ),
    StateFamilyInventoryEntry(
        "SX-F16",
        "Background Transport→Canonical Execution Identity",
        "BackgroundExecutionIdentityPersistence",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "BackgroundExecutionIdentityPersistence",
                "intergrax/runtime/background_execution/identity_persistence.py",
            ),
        ),
        "wire_background_execution_identity_persistence + background admission wiring",
        ("intergrax/runtime/background_execution/identity_persistence.py",),
        (
            "BackgroundExecutionIdentityPersistence",
            "KvBackgroundExecutionIdentityPersistence",
            "DocumentStoreBackgroundExecutionIdentityPersistence",
        ),
        (),
        ("Background admission", "Queue/RabbitMQ workers"),
        ("reentry_admission", "Dispatcher identity resolution"),
        ("Background worker restart/redelivery",),
        "tenant_id + provider + transport_task_id partition",
        "store_if_absent / compare-and-set; dual-read v1/v2 reconciliation",
        "Conflicting identity records → fail closed; stale CAS rejected",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.READY_FOR_CHILD_CERTIFICATION,
        _frz("FRZ-STA-01", "FRZ-STA-05", "FRZ-REC-02", "FRZ-REC-03", "FRZ-TEN-04", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Invalid v1/v2 codec; conflict → BackgroundExecutionIdentityConflictError",
        "Same transport ref after restart → same canonical TaskId/RunId/AttemptId/ExecutionId",
        "Mapping resolves identity only; does not grant execution permission",
    ),
    StateFamilyInventoryEntry(
        "SX-F17",
        "Execution Continuation Lifecycle State",
        "ExecutionContinuationStateStore",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "ExecutionContinuationStateStore",
                "intergrax/contracts/execution_continuation_state_store.py",
            ),
        ),
        "wire_execution_continuation_state_store / wire_execution_engine_continuation_dependencies",
        (
            "intergrax/runtime/execution/continuation/persistence.py",
            "intergrax/runtime/execution/continuation/durable_state_file.py",
            "intergrax/runtime/execution/continuation/durable_serialized_seal_store.py",
        ),
        (
            "ExecutionContinuationStateStore",
            "InMemoryExecutionContinuationStateStore",
            "ExecutionContinuationDurableBacking",
            "ExecutionContinuationDurableStateFilePersistence",
            "SerializedSealExecutionContinuationStateStore",
        ),
        (),
        ("ExecutionContinuationService", "Continuation progress gate"),
        ("Pause/resume hosts", "Governed continuation correlation consumers"),
        ("GR-5 restart qualification", "Execution host resume"),
        "tenant via ExecutionContinuationIdentity / execution context binding",
        "CAS transitions; single current episode per four-ID identity",
        "Stale CAS rejected; ambiguous identity → fail closed",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.READY_FOR_CHILD_CERTIFICATION,
        _frz("FRZ-STA-01", "FRZ-STA-03", "FRZ-STA-05", "FRZ-REC-02", "FRZ-REC-03", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Corrupt durable continuation bytes → explicit rejection",
        "Restart preserves exact four-ID binding; no second active episode",
        "Continuation state ≠ Governance permission; resume still gated by admission",
    ),
    StateFamilyInventoryEntry(
        "SX-F18",
        "Execution Deadline Authority Snapshot",
        "ExecutionDeadlineAuthorityPersistencePort",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "ExecutionDeadlineAuthorityPersistencePort",
                "intergrax/contracts/execution_deadline/persistence_port.py",
            ),
        ),
        "wire_execution_deadline_persistence + deadline resolver composition",
        ("intergrax/runtime/execution/deadline_authority/persistence.py",),
        (
            "InMemoryExecutionDeadlinePersistence",
            "KvExecutionDeadlinePersistence",
            "DocumentStoreExecutionDeadlinePersistence",
        ),
        (),
        ("Execution deadline resolver", "Run-bound enforcement hooks"),
        ("Deadline enforcement", "Resume/reentry deadline checks"),
        ("Restart reload of deadline authority",),
        "tenant_id + run_id canonical key",
        "compare_and_create / CAS; one authority snapshot per run",
        "Conflict/stale expected revision rejected; corrupt document fail-closed",
        AuthorityRole.CONSTRAIN_CURRENT_AUTHORITY,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.READY_FOR_CHILD_CERTIFICATION,
        _frz("FRZ-STA-06", "FRZ-STA-07", "FRZ-REC-02", "FRZ-TEN-04"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Codec/validation errors on load; missing cannot silently widen deadline",
        "Absence → safe default or fail-closed per resolver (no unlimited execution)",
        "Deadline constrains time authority; does not mint Governance permission",
    ),
    StateFamilyInventoryEntry(
        "SX-F19",
        "Delegated Invocation Correlation",
        "DelegatedInvocationCorrelationStore",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "DelegatedInvocationCorrelationStore",
                "intergrax/contracts/delegated_invocation_correlation.py",
            ),
        ),
        "Delegated execution provider composition + correlation persistence wiring",
        (
            "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
            "intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py",
        ),
        (
            "DelegatedInvocationCorrelationStore",
            "InMemoryDelegatedInvocationCorrelationStore",
            "DocumentStoreDelegatedInvocationCorrelationStore",
        ),
        (),
        ("Delegated execution services", "Correlation service"),
        ("Status/query/control/continuation delegated paths",),
        ("Restart recovery of delegated bindings",),
        "tenant_id on DelegatedInvocationCorrelationRecord",
        "put-if-absent; same record idempotent; conflicting record fail closed",
        "DurabilityMode.REQUIRED cannot silently use process-local store",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.PRESERVE_ON_RESTORE,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.READY_FOR_CHILD_CERTIFICATION,
        _frz("FRZ-STA-01", "FRZ-STA-05", "FRZ-REC-02", "FRZ-REC-07", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Corrupt correlation document → DelegatedInvocationCorrelationPersistenceError",
        "execution_id → exact delegated invocation binding survives restart",
        "Correlation identifies delegation record; does not expand child/parent authority",
    ),
    StateFamilyInventoryEntry(
        "SX-F20",
        "Suspended Execution Operation Descriptor State",
        "SuspendedExecutionOperationStore",
        SemanticOwnershipRole.CANONICAL_OWNER,
        (
            _cref(
                "SuspendedExecutionOperationStore",
                "intergrax/contracts/execution/suspended_operation/store.py",
            ),
        ),
        "wire_suspended_execution_operation_store + suspended work reentry composition",
        (
            "intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py",
            "intergrax/runtime/execution/suspended_operation/in_memory_store.py",
            "intergrax/runtime/execution/suspended_operation/store_engine.py",
        ),
        (
            "SuspendedExecutionOperationStore",
            "DocumentStoreSuspendedExecutionOperationStore",
            "InMemorySuspendedExecutionOperationStore",
            "SuspendedOperationBackingStore",
        ),
        (),
        ("Suspended operation claim lifecycle", "Reentry coordinator"),
        ("Governed resume reentry", "HITL pause materialization"),
        ("Authorized resume reentry",),
        "tenant via descriptor / governed correlation binding",
        "Claim lease + materialization state; active descriptor uniqueness",
        "Conflict → SuspendedOperationPersistenceConflictError; invariant violation fail closed",
        AuthorityRole.NOT_AUTHORITY_BEARING,
        IdentityRole.REFERENCE_ONLY,
        ProjectionOrTruth.CANONICAL_TRUTH,
        StateFamilyP0Status.READY_FOR_CHILD_CERTIFICATION,
        _frz("FRZ-STA-01", "FRZ-STA-05", "FRZ-REC-02", "FRZ-TEN-08"),
        BackupRestoreResponsibility.BACKEND_OPERATOR_WITH_CONSISTENCY,
        TenantAuditDisposition.BLOCKED,
        "Corrupt descriptor payload rejected on load",
        "Durable document mode required on production continuation path",
        "Descriptor state does not replace Governance admission for resume",
    ),
)

CURRENT_STATE_X_FAMILY_IDS: Final[tuple[str, ...]] = tuple(entry.family_id for entry in STATE_X_FAMILY_INVENTORY)


STATE_X_P0_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "docs/project/maintainers/qualification/STATE_X_P0_STATE_TRUTH_OWNERSHIP_RECOVERY_BASELINE.md",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/qualification/state_x/__init__.py",
    },
)

STATE_X_R1_PRE_AUDIT_HEAD: Final[str] = "c094d2dbdc9fd89755cddaf557332151696e4f01"

STATE_X_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/nexus/nexus_loop.py",
        "intergrax/runtime/long_running/models.py",
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        "docs/project/maintainers/qualification/STATE_X_R1_TASK_CHECKPOINT_RESUME_TERMINAL_AUTHORITY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_R2_PRE_AUDIT_HEAD: Final[str] = "272f0af9c0c348febb22b3aaef5769989d454e5b"

STATE_X_R2_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/execution/decision_checkpoint_persistence.py",
        "intergrax/runtime/execution/decision_recovery.py",
        "docs/project/maintainers/qualification/STATE_X_R2_DECISION_ATTEMPT_LINEAGE_CONCURRENCY_REPLAY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r2_decision_attempt_lineage.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_R2_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/execution/decision_checkpoint_persistence.py",
        "intergrax/runtime/execution/in_memory_decision_checkpoint_persistence.py",
        "intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",
        "intergrax/runtime/execution/decision_recovery.py",
        "docs/project/maintainers/qualification/STATE_X_R2_DECISION_ATTEMPT_LINEAGE_CONCURRENCY_REPLAY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r2_decision_attempt_lineage.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/runtime/execution/test_decision_event_append_and_snapshot_cas.py",
        "tests/unit/runtime/execution/test_decision_durable_recovery.py",
        "tests/integration/decision_system/test_real_single_model.py",
        "tests/integration/decision_system/test_docker_crash_resume.py",
        "testing_support/decision_e2e/docker_worker.py",
    },
)

STATE_X_R3_R1_PRE_AUDIT_HEAD: Final[str] = "5c9375f13b3623f3ee21309c09748f85b44da1b0"

STATE_X_R3_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/execution/budget/persistence.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/runtime/execution/budget/test_ue_9ar1_preserve_run_budget_across_redelivery.py",
    },
)

STATE_X_R3_R2_PRE_AUDIT_HEAD: Final[str] = "b04327dd5dac4d47059a995e9aea61266a360c2e"

STATE_X_R3_R2_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/applications/_shared/compensation_side_effect_wiring.py",
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/_r3_r2_support.py",
        "tests/qualification/state_x/_r3_r2_qualification_tests.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/runtime/execution/test_compensation_side_effect_admission.py",
        "tests/unit/applications/shared/test_reliability_idempotency_declarative_invoker_wiring.py",
    },
)

STATE_X_R3_R3_PRE_AUDIT_HEAD: Final[str] = "91385b07ae1566f9f9ecff0d5705f1b141675da8"

STATE_X_R3_R3_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/human/persistence_contract.py",
        "intergrax/runtime/human/persistence_errors.py",
        "intergrax/runtime/human/models.py",
        "intergrax/runtime/human/store.py",
        "intergrax/runtime/nexus/orchestration/human_response.py",
        "intergrax/runtime/nexus/orchestration/intake_runner.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/_r3_r3_support.py",
        "tests/qualification/state_x/_r3_r3_qualification_tests.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_R3_R3_A1_PRE_AUDIT_HEAD: Final[str] = "37b3e5e6d6e57601ca0289b94589d4d2d970d250"

STATE_X_R3_R3_A1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/human/persistence_validation.py",
        "intergrax/runtime/codecraft/ownership.py",
        "intergrax/runtime/codecraft/wiring_bound_capability_execution.py",
        "intergrax/runtime/human/persistence_contract.py",
        "intergrax/runtime/human/persistence_errors.py",
        "intergrax/runtime/human/store.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/_r3_r3_a1_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/qualification/state_x/_r3_r3_qualification_tests.py",
        "tests/unit/runtime/codecraft/test_orchestrator.py",
        "tests/unit/runtime/codecraft/test_identity_governance.py",
        "tests/unit/runtime/codecraft/test_autonomous_work_adapter.py",
        "tests/unit/runtime/codecraft/test_uca6_orchestrator_gap_synthesis_port.py",
        "tests/unit/runtime/human/test_mp4r6_human_decision_store_provenance.py",
    },
)

STATE_X_R3_R3_A1_R1_PRE_AUDIT_HEAD: Final[str] = "02ffbd9fc74676775d075de712d96e5a3d9699d7"

STATE_X_R3_R4_PRE_AUDIT_HEAD: Final[str] = "e05b5b8eb3a60e8f46b5502083440e2e863e7204"

STATE_X_R3_R4_R1_PRE_AUDIT_HEAD: Final[str] = "71562caa919bf7d237d0b492d049f5dce8f903f9"

STATE_X_R3_R4_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/long_running/scheduled_resume.py",
        "intergrax/runtime/long_running/store.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/_r3_r4_r1_qualification_tests.py",
        "tests/qualification/state_x/_r3_r4_r1_support.py",
        "tests/qualification/state_x/_r3_r4_support.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/qualification/sched_01/test_sched_01_gates.py",
    },
)

STATE_X_R3_R5_PRE_AUDIT_HEAD: Final[str] = "0413a3f68f19faeee404b73986748e6fd583dec3"

STATE_X_R3_R5_R1_R1_PRE_AUDIT_HEAD: Final[str] = "941f2c3bfab0e546031b7ad033efddfc69da41f5"

STATE_X_R3_R5_R1_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/agents/authoring/acp_session_host.py",
        "intergrax/agents/authoring/acp_run.py",
        "intergrax/agents/persistence/checkpoint_wiring.py",
        "intergrax/agents/persistence/session_persistence.py",
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "intergrax/runtime/nexus/nexus_loop.py",
        "intergrax/applications/_shared/acp_checkpoint_host_wiring.py",
        "intergrax/applications/_shared/acp_session_host_wiring.py",
        "testing_support/acp_checkpoint_test_wiring.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/_r3_r5_r1_r1_qualification_tests.py",
        "tests/qualification/state_x/_r3_r5_r1_r1_support.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "intergrax/agents/persistence/__init__.py",
        "tests/unit/agents/persistence/test_acp_checkpoint_resume.py",
        "tests/unit/agents/persistence/test_checkpoint_wiring.py",
        "tests/acceptance/agent_os/test_acp_checkpoint_resume.py",
        "tests/acceptance/agent_os/test_acp_declarative_mutating_resume.py",
        "tests/qualification/governance/strategy/test_gr10_a3_uaep_canonical_agentic_execution_decoupling_qualification.py",
        "tests/qualification/state_x/_r3_r5_r1_qualification_tests.py",
    },
)

STATE_X_R3_R5_R1_PRE_AUDIT_HEAD: Final[str] = "70ddff7e9d087b79d148be78c22344586af0744f"

STATE_X_R3_R5_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/agents/authoring/acp_session_host.py",
        "intergrax/agents/authoring/acp_run.py",
        "intergrax/agents/persistence/checkpoint_wiring.py",
        "intergrax/agents/persistence/session_persistence.py",
        "intergrax/applications/_shared/acp_checkpoint_host_wiring.py",
        "intergrax/applications/_shared/acp_checkpoint_task_enricher.py",
        "intergrax/applications/_shared/acp_session_host_wiring.py",
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/governance/strategy/test_gr10_a3_uaep_canonical_agentic_execution_decoupling_qualification.py",
        "tests/qualification/governance/strategy/test_gr10_a3_r1_uaep_checkpoint_persistence_resume_qualification.py",
        "tests/qualification/state_x/_r3_r5_r1_qualification_tests.py",
        "tests/qualification/state_x/_r3_r5_r1_support.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/agents/persistence/test_checkpoint_wiring.py",
    },
)

STATE_X_R4_PRE_AUDIT_HEAD: Final[str] = "716ed746f8b463681db536804235cedc86adc162"

STATE_X_R4_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        "intergrax/runtime/long_running/resume_planner.py",
        "intergrax/runtime/long_running/coordinator.py",
        "intergrax/runtime/long_running/scheduler.py",
        "intergrax/runtime/long_running/models.py",
        "intergrax/runtime/long_running/persistence_contract.py",
        "intergrax/applications/_shared/task_control.py",
        "intergrax/runtime/task/nexus_worker_execution.py",
        "intergrax/runtime/execution/host_task.py",
        "intergrax/runtime/execution/harness_task_execution_port.py",
        "intergrax/runtime/execution/effective_profile_revision_admission.py",
        "intergrax/runtime/execution/execution_terminal/persistence.py",
        "intergrax/runtime/nexus/nexus_loop.py",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
        "docs/project/maintainers/qualification/STATE_X_R4_TASK_CHECKPOINT_RESTORE_INTEGRITY_CERTIFICATION.md",
        "tests/qualification/state_x/_r4_task_checkpoint_restore_qualification_tests.py",
        "tests/qualification/state_x/_r4_task_checkpoint_restore_support.py",
        "tests/qualification/state_x/test_state_x_r4_task_checkpoint_restore.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/runtime/long_running/test_resume_planner.py",
        "tests/unit/autonomous_work/test_uca6c_r6_r5_9_r1_true_restart_worker_governed_e2e.py",
        "tests/unit/runtime/execution/suspended_operation/test_uca6c_r6_r5_9_r4_final_distributed_recovery_e2e.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/_r3_r4_qualification_tests.py",
    },
)

STATE_X_R4_R1_PRE_AUDIT_HEAD: Final[str] = "6a8252548a8fb81830afac8534acbd5183f9df95"

STATE_X_R4_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        "intergrax/runtime/execution/suspended_operation/reentry_coordinator.py",
        "intergrax/runtime/human/agent_governance_pause_projection.py",
        "intergrax/runtime/human/agent_governance_grant_lifecycle.py",
        "intergrax/applications/_shared/task_control_governance.py",
        "intergrax/applications/_shared/task_control.py",
        "intergrax/debug/hitl_service.py",
        "docs/project/maintainers/qualification/STATE_X_R4_TASK_CHECKPOINT_RESTORE_INTEGRITY_CERTIFICATION.md",
        "tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py",
        "tests/qualification/state_x/_r4_r1_restore_consumer_support.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/applications/test_task_control_governed_resume.py",
    },
)

STATE_X_R3_R5_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/agents/persistence/checkpoint_store.py",
        "intergrax/agents/persistence/checkpoint_wiring.py",
        "intergrax/agents/persistence/session_persistence.py",
        "intergrax/contracts/checkpoint_revision.py",
        "intergrax/agents/authoring/acp_run.py",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/governance/strategy/test_gr10_a3_r1_uaep_checkpoint_persistence_resume_qualification.py",
        "tests/qualification/state_x/_r3_r5_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/qualification/state_x/_r3_r5_support.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/unit/agents/persistence/test_pcm_checkpoint_cas_integrity.py",
        "tests/unit/agents/persistence/test_checkpoint_wiring.py",
    },
)

STATE_X_R3_R4_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/long_running/scheduled_resume.py",
        "intergrax/runtime/long_running/scheduled_resume_metadata.py",
        "intergrax/runtime/long_running/resume_planner.py",
        "intergrax/runtime/long_running/store.py",
        "intergrax/runtime/long_running/scheduler_claim.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
        "tests/qualification/state_x/_r3_r4_support.py",
        "tests/qualification/state_x/_r3_r4_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py",
        "tests/integration/runtime/long_running/test_long_running_scheduler_j4.py",
    },
)

STATE_X_R3_R3_A1_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "intergrax/runtime/codecraft/ownership.py",
        "intergrax/runtime/codecraft/wiring_bound_capability_execution.py",
        "docs/project/maintainers/qualification/STATE_X_R3_AUXILIARY_DURABLE_STATE_CONSISTENCY_CLOSURE.md",
        "tests/qualification/state_x/_r3_r3_a1_r1_qualification_tests.py",
        "tests/qualification/state_x/_r3_r3_a1_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_R5_PRE_AUDIT_HEAD: Final[str] = "61faf8f317125b996526ceceaf5754b9c28073d6"

STATE_X_R5_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
        "docs/project/maintainers/qualification/STATE_X_R4_TASK_CHECKPOINT_RESTORE_INTEGRITY_CERTIFICATION.md",
        "docs/project/maintainers/qualification/STATE_X_R5_BACKUP_RESTORE_RESPONSIBILITY_CERTIFICATION.md",
        "tests/qualification/state_x/_r5_backup_restore_support.py",
        "tests/qualification/state_x/_r5_backup_restore_qualification_tests.py",
        "tests/qualification/state_x/_r5_q1_cross_store_restore_tests.py",
        "tests/qualification/state_x/test_state_x_r5_backup_restore.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_R6_PRE_AUDIT_HEAD: Final[str] = "bcd8157065cc649412b64e9d6ada34be92d4b6a3"

STATE_X_R6_ACCEPTED_CLOSURE_SHA: Final[str] = "4ed4c01d3ce5417fc902ace213d3a4f53c9064bc"

STATE_X_R6_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
        "docs/project/maintainers/qualification/STATE_X_R5_BACKUP_RESTORE_RESPONSIBILITY_CERTIFICATION.md",
        "docs/project/maintainers/qualification/STATE_X_R6_RECOVERY_BRANCHING_SEMANTICS_CERTIFICATION.md",
        "tests/qualification/state_x/_r6_recovery_branching_support.py",
        "tests/qualification/state_x/_r6_recovery_branching_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_r6_recovery_branching.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
    },
)

STATE_X_FINAL_R1_R1_START_HEAD: Final[str] = "5f57b3df1ac400d3676f376c218be148b3481bc8"

STATE_X_FINAL_START_HEAD: Final[str] = "5f57b3df1ac400d3676f376c218be148b3481bc8"

STATE_X_FINAL_R1_START_HEAD: Final[str] = STATE_X_FINAL_START_HEAD

from tests.qualification.roadmap_replay_x._prod_delta_disposition import (  # noqa: E402
    REPLAY_X_L2_QUALIFICATION_HEAD as STATE_X_REPLAY_X_L2_QUALIFICATION_HEAD,
)

STATE_X_FINAL_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        ".cursor/rules/intergrax-env-vendor-qualification.mdc",
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        ".githooks/pre-commit",
        ".githooks/pre-commit.ps1",
        ".githooks/pre-push",
        ".githooks/pre-push.ps1",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
        "docs/project/maintainers/qualification/STATE_X_R6_RECOVERY_BRANCHING_SEMANTICS_CERTIFICATION.md",
        "docs/project/maintainers/qualification/STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md",
        "tests/qualification/state_x/_state_x_closed_world_durable_state_support.py",
        "tests/qualification/state_x/_state_x_final_r1_closed_world_tests.py",
        "tests/qualification/state_x/_state_x_final_support.py",
        "tests/qualification/state_x/_state_x_final_parent_qualification_tests.py",
        "tests/qualification/state_x/test_state_x_final_parent.py",
        "tests/qualification/state_x/test_state_x_final_r1_closed_world.py",
        "tests/qualification/state_x/inventory.py",
        "tests/qualification/state_x/test_state_x_p0_baseline.py",
        "tests/qualification/state_x/_r5_backup_restore_support.py",
    },
)

STATE_X_FINAL_R1_R1_ALLOWLIST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py",
        "tests/qualification/state_x/_state_x_final_r1_r1_soundness_tests.py",
        "tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py",
        "tests/unit/runtime/execution/deadline_authority/test_harness_02_r1a_qualification.py",
        "tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py",
    },
)

STATE_X_REPLAY_X_WORKING_TREE_QUAL_PREFIXES: Final[tuple[str, ...]] = (
    "docs/project/maintainers/",
    "tests/qualification/",
    "tests/fixtures/",
    ".cursor/rules/",
    ".githooks/",
    ".github/workflows/",
)


def _git_is_ancestor(ancestor: str, descendant: str) -> bool:
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=root,
        capture_output=True,
    )
    return result.returncode == 0


def state_x_replay_x_l2_head_active() -> bool:
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    head = proc.stdout.strip()
    if head == STATE_X_REPLAY_X_L2_QUALIFICATION_HEAD:
        return True
    return _git_is_ancestor(STATE_X_REPLAY_X_L2_QUALIFICATION_HEAD, head)
