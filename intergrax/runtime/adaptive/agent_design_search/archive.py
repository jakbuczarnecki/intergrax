# © Artur Czarnecki. All rights reserved.

"""Append-only in-memory ADAS candidate archive (AHI-ADAS-10)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from intergrax.runtime.adaptive.agent_design_search.contracts import (
    ADAS_CONTRACT_SCHEMA_VERSION,
    AdasJsonValue,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    SearchSelectionOutcome,
    _evidence_values_compatible,
    adas_json_to_plain,
    adas_static_gate_verdict,
    compute_evidence_bundle_digest,
    validate_evaluation_mapping_for_record,
    validate_sealed_terminal_evidence_bundle,
    validate_w1_candidate_record_state,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAction,
    AdasDataAuthorization,
    require_data_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.secret_rule import find_secret_locations

_W1_STATUS_TRANSITIONS: dict[AgentCandidateStatus, frozenset[AgentCandidateStatus]] = {
    AgentCandidateStatus.DRAFT: frozenset(
        {
            AgentCandidateStatus.STATIC_GATE_PASSED,
            AgentCandidateStatus.STATIC_GATE_FAILED,
            AgentCandidateStatus.REJECTED,
        }
    ),
    AgentCandidateStatus.STATIC_GATE_PASSED: frozenset({AgentCandidateStatus.EVALUATED, AgentCandidateStatus.REJECTED}),
    AgentCandidateStatus.EVALUATED: frozenset({AgentCandidateStatus.REJECTED, AgentCandidateStatus.ARCHIVED}),
    AgentCandidateStatus.STATIC_GATE_FAILED: frozenset({AgentCandidateStatus.ARCHIVED}),
    AgentCandidateStatus.REJECTED: frozenset({AgentCandidateStatus.ARCHIVED}),
}

_FORBIDDEN_W1_TARGETS = frozenset(
    {
        AgentCandidateStatus.SCAFFOLDED,
        AgentCandidateStatus.SHADOW,
        AgentCandidateStatus.CANARY,
        AgentCandidateStatus.PROMOTED,
        AgentCandidateStatus.RETIRED,
    }
)


class AgentDesignArchiveError(Exception):
    """Archive operation rejected."""


class AgentDesignArchiveScopeError(AgentDesignArchiveError):
    """Scope or access violation without foreign detail."""


class AgentCandidateDeploymentState(BaseModel):
    """Post-selection state of a candidate. Candidate snapshots and sealed bundles stay unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    status: AgentCandidateStatus
    operation_id: str = Field(min_length=1)
    recorded_at: AwareDatetime


_DEPLOYMENT_TRANSITIONS: dict[AgentCandidateStatus | None, frozenset[AgentCandidateStatus]] = {
    None: frozenset({AgentCandidateStatus.SHADOW}),
    AgentCandidateStatus.SHADOW: frozenset(
        {AgentCandidateStatus.SHADOW, AgentCandidateStatus.CANARY, AgentCandidateStatus.RETIRED}
    ),
    AgentCandidateStatus.CANARY: frozenset(
        {AgentCandidateStatus.SHADOW, AgentCandidateStatus.PROMOTED, AgentCandidateStatus.RETIRED}
    ),
    AgentCandidateStatus.PROMOTED: frozenset({AgentCandidateStatus.SHADOW, AgentCandidateStatus.RETIRED}),
    # A new shadow restarts the cycle; the profile version lifecycle decides whether it may run.
    AgentCandidateStatus.RETIRED: frozenset({AgentCandidateStatus.SHADOW}),
}


def replayed_deployment_state(
    history: list[AgentCandidateDeploymentState],
    incoming: AgentCandidateDeploymentState,
    latest_snapshot: AgentCandidateRecord | None,
) -> AgentCandidateDeploymentState | None:
    """Return the stored entry of a replayed operation, ``None`` when ``incoming`` may be appended."""
    for item in history:
        if item.operation_id == incoming.operation_id:
            if item.status is not incoming.status:
                raise AgentDesignArchiveError("operation already recorded a different deployment state")
            return item
    if latest_snapshot is None or latest_snapshot.status is not AgentCandidateStatus.EVALUATED:
        raise AgentDesignArchiveError("deployment state requires an evaluated candidate in this scope")
    prior = history[-1].status if history else None
    if incoming.status not in _DEPLOYMENT_TRANSITIONS.get(prior, frozenset()):
        raise AgentDesignArchiveError("invalid deployment state transition")
    return None


def require_secret_free(entry: BaseModel, what: str) -> None:
    """Refuse an archive write that carries a secret-like value; the error names locations only."""
    locations = sorted(set(find_secret_locations(entry.model_dump(mode="json", warnings=False))))
    if locations:
        raise AgentDesignArchiveError(f"{what} carries a secret-like value at {', '.join(locations)}")


_ACTIVE_DEPLOYMENT = frozenset(
    {AgentCandidateStatus.SHADOW.value, AgentCandidateStatus.CANARY.value, AgentCandidateStatus.PROMOTED.value}
)


@dataclass(frozen=True, slots=True)
class AdasRetentionPolicy:
    """What the envelope's ``retention_policy`` means to the archive.

    The value names a rule; the rule is the longest time a candidate's evidence is kept after its
    last write. A name with no entry here is unknown, and its evidence is kept.
    """

    maximum_age: Mapping[str, timedelta] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(age <= timedelta(0) for age in self.maximum_age.values()):
            raise AgentDesignArchiveError("retention limits must be positive")


@dataclass(frozen=True, slots=True)
class AdasArchiveRemovalReport:
    """Outcome of a compaction or purge of one tenant and workspace."""

    removed_ids: tuple[str, ...] = ()
    #: Candidates that were due for removal and stay because of a legal hold (on them or a descendant).
    held_ids: tuple[str, ...] = ()
    #: Search runs of the held candidates: other stores must not purge their evidence either.
    held_search_run_ids: tuple[str, ...] = ()
    #: Candidates kept because a deployment is active (on them or a descendant), or cannot be read.
    #: They are not legal holds: withdraw the deployment and repeat the purge.
    active_candidate_ids: tuple[str, ...] = ()
    #: Search runs of those candidates: other stores keep their evidence too.
    active_deployment_search_run_ids: tuple[str, ...] = ()
    #: (candidate, search run) of the candidates removed now; the archive keeps them with the tombstone.
    removed_candidate_runs: tuple[tuple[str, str], ...] = ()
    #: Search runs that still have a candidate in the archive.
    retained_search_run_ids: tuple[str, ...] = ()
    #: Below: derived from the tombstones too, so a repeat after a crash reports the same.
    #: Every candidate ever removed from this scope.
    expired_candidate_ids: tuple[str, ...] = ()
    #: Runs with removed candidates and no retained one.
    expired_search_run_ids: tuple[str, ...] = ()
    #: Candidates, removed ones included, of held, deployed or protected runs.
    held_run_candidate_ids: tuple[str, ...] = ()


def with_removal_history(
    report: AdasArchiveRemovalReport,
    *,
    removed_ids: Iterable[str],
    removed_runs: Iterable[tuple[str, str]],
    protected_search_run_ids: frozenset[str],
) -> AdasArchiveRemovalReport:
    """Complete a removal report with everything the tombstones of the scope still know."""
    history = set(removed_runs)
    kept_runs = set(report.held_search_run_ids) | set(report.active_deployment_search_run_ids)
    kept_runs |= protected_search_run_ids
    return replace(
        report,
        expired_candidate_ids=tuple(sorted(set(removed_ids))),
        expired_search_run_ids=tuple(sorted({run for _, run in history} - set(report.retained_search_run_ids))),
        held_run_candidate_ids=tuple(
            sorted(set(report.held_run_candidate_ids) | {item for item, run in history if run in kept_runs})
        ),
    )


def purge_selects(search_run_id: str, held: frozenset[str], only: frozenset[str] | None) -> bool:
    """Whether a purge of another ADAS store removes the rows of this run; a held run stays whole."""
    return search_run_id not in held and (only is None or search_run_id in only)


class AgentDesignArchiveRetention(Protocol):
    def place_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool: ...

    def release_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool: ...

    def compact(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        policy: AdasRetentionPolicy,
        now: datetime,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport: ...

    def purge_scope(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport: ...


@dataclass(slots=True)
class _CandidateFacts:
    """What removal needs to know about one candidate, read from the stored JSON of its entries."""

    parents: set[str] = field(default_factory=set)
    policies: set[str] = field(default_factory=set)
    search_run_ids: set[str] = field(default_factory=set)
    last_written: datetime | None = None
    deployment_status: str | None = None
    #: Set when the latest deployment entry cannot be read: it then counts as active.
    deployment_unreadable: bool = False
    #: Set when an entry cannot be interpreted: such a candidate never expires.
    unreadable: bool = False

    @property
    def active_deployment(self) -> bool:
        return self.deployment_unreadable or self.deployment_status in _ACTIVE_DEPLOYMENT

    def wrote(self, stamp: object) -> None:
        try:
            moment = datetime.fromisoformat(str(stamp))
        except ValueError:
            self.unreadable = True
            return
        if moment.utcoffset() is None:
            self.unreadable = True
        elif self.last_written is None or moment > self.last_written:
            self.last_written = moment

    def expired(self, policy: AdasRetentionPolicy, now: datetime) -> bool:
        if self.unreadable or self.last_written is None or not self.policies:
            return False
        if self.active_deployment:
            return False
        if any(name not in policy.maximum_age for name in self.policies):
            return False
        return now - self.last_written >= max(policy.maximum_age[name] for name in self.policies)


def _record_facts(facts: _CandidateFacts, record: Mapping[str, Any]) -> None:
    envelope = record.get("envelope") or {}
    if envelope.get("schema_version") != ADAS_CONTRACT_SCHEMA_VERSION:
        facts.unreadable = True
    if envelope.get("retention_policy"):
        facts.policies.add(envelope["retention_policy"])
    delta = record.get("configuration_delta") or {}
    facts.parents.update(delta.get("parent_candidate_ids") or ())
    if record.get("parent_candidate_id"):
        facts.parents.add(record["parent_candidate_id"])
    if record.get("search_run_id"):
        facts.search_run_ids.add(record["search_run_id"])
    facts.wrote(record.get("created_at"))


def _readable_deployment(state: Mapping[str, Any]) -> bool:
    try:
        AgentCandidateDeploymentState.model_validate(dict(state))
    except ValueError:
        return False
    return True


def plan_archive_removal(
    *,
    records: Iterable[Mapping[str, Any]],
    bundles: Iterable[Mapping[str, Any]],
    deployments: Iterable[Mapping[str, Any]],
    held: Iterable[str],
    policy: AdasRetentionPolicy | None,
    now: datetime | None,
    protected_search_run_ids: frozenset[str] = frozenset(),
    unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
) -> AdasArchiveRemovalReport:
    """Which candidates of one scope leave the archive. ``policy`` ``None`` is a purge of all of them.

    Entries are the stored JSON of one scope, deployment states in their append order. A candidate
    that stays keeps every ancestor, so the lineage of retained records is never broken. Candidates of
    a protected run (one in progress) stay without being reported as held. A candidate with an active
    or unreadable latest deployment entry stays under a purge too, and is reported apart from holds.
    So does a candidate the caller names as still needed by an unfinished promotion.
    """
    candidates: dict[str, _CandidateFacts] = {}
    for record in records:
        _record_facts(candidates.setdefault(record["candidate_id"], _CandidateFacts()), record)
    for bundle in bundles:
        facts = candidates.setdefault(bundle["candidate_id"], _CandidateFacts())
        if bundle.get("schema_version") != ADAS_CONTRACT_SCHEMA_VERSION:
            facts.unreadable = True
        if bundle.get("retention_policy"):
            facts.policies.add(bundle["retention_policy"])
        facts.wrote(bundle.get("created_at"))
    for state in deployments:
        facts = candidates.setdefault(state["candidate_id"], _CandidateFacts())
        facts.deployment_status = state.get("status")
        facts.deployment_unreadable = not _readable_deployment(state)
        facts.wrote(state.get("recorded_at"))

    def closure(ids: Iterable[str]) -> set[str]:
        seen: set[str] = set()
        pending = list(ids)
        while pending:
            current = pending.pop()
            if current in candidates and current not in seen:
                seen.add(current)
                pending.extend(candidates[current].parents)
        return seen

    if policy is None:
        due = set(candidates)
    elif now is None or now.utcoffset() is None:
        raise AgentDesignArchiveError("compaction needs a timezone-aware time")
    else:
        due = {candidate_id for candidate_id, facts in candidates.items() if facts.expired(policy, now)}
    held_closure = closure(held)
    running = closure(
        item for item, facts in candidates.items() if not facts.search_run_ids.isdisjoint(protected_search_run_ids)
    )
    active_closure = closure(
        item
        for item, facts in candidates.items()
        if facts.active_deployment or item in unfinished_promotion_candidate_ids
    )
    removed = due - held_closure - running - active_closure - closure(set(candidates) - due)
    blocked = due & held_closure
    held_runs = {run for item in held_closure for run in candidates[item].search_run_ids}
    active_runs = {run for item in active_closure for run in candidates[item].search_run_ids}
    kept_runs = held_runs | active_runs | protected_search_run_ids
    return AdasArchiveRemovalReport(
        removed_ids=tuple(sorted(removed)),
        held_ids=tuple(sorted(blocked)),
        held_search_run_ids=tuple(sorted(held_runs)),
        active_candidate_ids=tuple(sorted(active_closure)),
        active_deployment_search_run_ids=tuple(sorted(active_runs)),
        removed_candidate_runs=tuple(
            sorted((item, run) for item in removed for run in candidates[item].search_run_ids)
        ),
        retained_search_run_ids=tuple(
            sorted({run for item, facts in candidates.items() if item not in removed for run in facts.search_run_ids})
        ),
        held_run_candidate_ids=tuple(
            sorted(
                held_closure
                | running
                | active_closure
                | {item for item, facts in candidates.items() if not facts.search_run_ids.isdisjoint(kept_runs)}
            )
        ),
    )


REMOVED_CANDIDATE_MESSAGE = "candidate was removed by retention or purge and cannot be written again"


class AgentDesignArchive(Protocol):
    def append_deployment_state(self, state: AgentCandidateDeploymentState) -> AgentCandidateDeploymentState: ...

    def get_deployment_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateDeploymentState]: ...

    def append_candidate_snapshot(
        self,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord: ...

    def get_latest_candidate_snapshot(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None: ...

    def get_candidate_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]: ...

    def list_candidates_for_objective(
        self,
        objective_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
        status: AgentCandidateStatus | None = None,
    ) -> list[AgentCandidateRecord]: ...

    def get_child_candidates(
        self,
        parent_candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]: ...

    def get_parent_candidate(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None: ...

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle: ...

    def get_sealed_evidence_bundle(
        self,
        bundle_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle | None: ...


def require_archive_read_scope(*, tenant_id: str, workspace_id: str) -> None:
    if not tenant_id.strip() or not workspace_id.strip():
        raise AgentDesignArchiveScopeError("tenant and workspace scope required")


def freeze_candidate_record(record: AgentCandidateRecord) -> AgentCandidateRecord:
    payload = json.loads(record.model_dump_json())
    detached = AgentCandidateRecord.model_validate(payload)
    return detached


def _assert_record_write_scope(record: AgentCandidateRecord, *, tenant_id: str, workspace_id: str) -> None:
    if record.tenant_id != tenant_id or record.workspace_id != workspace_id:
        raise AgentDesignArchiveScopeError("record scope mismatch")
    if record.envelope.tenant_id != tenant_id or record.envelope.workspace_id != workspace_id:
        raise AgentDesignArchiveScopeError("record scope mismatch")


def _identity_tuple(record: AgentCandidateRecord) -> tuple[str, str, str, str, str, str, str]:
    return (
        record.candidate_id,
        record.objective_id,
        record.search_run_id,
        record.tenant_id,
        record.workspace_id,
        record.lineage_id,
        record.parent_candidate_id or "",
    )


def _immutable_provenance_tuple(record: AgentCandidateRecord) -> tuple[object, ...]:
    return (
        record.baseline.model_dump(mode="json"),
        record.candidate_configuration_digest,
        record.configuration_delta.model_dump(mode="json"),
        record.created_by,
        record.created_at.isoformat(),
        adas_json_to_plain(record.agent_contract_snapshot),
    )


def validate_parent_link(
    records_by_candidate: dict[str, list[AgentCandidateRecord]],
    record: AgentCandidateRecord,
) -> None:
    parent_id = record.parent_candidate_id
    if parent_id is None:
        return
    if parent_id == record.candidate_id:
        raise AgentDesignArchiveError("candidate cannot be its own parent")
    history = records_by_candidate.get(parent_id)
    if not history:
        raise AgentDesignArchiveError("parent candidate unavailable")
    parent = history[-1]
    if parent.tenant_id != record.tenant_id or parent.workspace_id != record.workspace_id:
        raise AgentDesignArchiveError("parent candidate unavailable")
    if parent.objective_id != record.objective_id:
        raise AgentDesignArchiveError("cross-objective lineage rejected")
    if would_create_lineage_cycle(records_by_candidate, record.candidate_id, parent_id):
        raise AgentDesignArchiveError("cyclic lineage rejected")


def would_create_lineage_cycle(
    records_by_candidate: dict[str, list[AgentCandidateRecord]],
    candidate_id: str,
    parent_id: str,
) -> bool:
    seen: set[str] = {candidate_id}
    current: str | None = parent_id
    while current is not None:
        if current in seen:
            return True
        seen.add(current)
        history = records_by_candidate.get(current)
        if not history:
            break
        current = history[-1].parent_candidate_id
    return False


def _gate_passed_payload(record: AgentCandidateRecord) -> bool:
    payload = record.static_gate_result
    if payload is None:
        return False
    plain = adas_json_to_plain(payload)
    try:
        return adas_static_gate_verdict(plain) is True
    except ValueError:
        return False


def _gate_failed_payload(record: AgentCandidateRecord) -> bool:
    payload = record.static_gate_result
    if payload is None:
        return False
    plain = adas_json_to_plain(payload)
    try:
        return adas_static_gate_verdict(plain) is False
    except ValueError:
        return False


def _has_rejection_evidence(record: AgentCandidateRecord) -> bool:
    if record.rejection_reason and record.rejection_reason.strip():
        return True
    plain = adas_json_to_plain(record.static_gate_result) if record.static_gate_result is not None else {}
    reason = plain.get("reason") or plain.get("rejection_reason")
    return isinstance(reason, str) and bool(reason.strip())


def _has_evaluation_evidence(record: AgentCandidateRecord) -> bool:
    if record.evaluation_result is None:
        return False
    try:
        result = validate_evaluation_mapping_for_record(
            record.evaluation_result,
            candidate_id=record.candidate_id,
        )
    except (ValueError, ValidationError):
        return False
    return bool(result.execution_ref or result.evaluation_ref or result.failure_reasons)


def _validate_accumulated_evidence(
    *,
    prior: dict[str, AdasJsonValue] | None,
    incoming: dict[str, AdasJsonValue] | None,
    label: str,
) -> None:
    if prior is None:
        return
    if incoming is None:
        raise AgentDesignArchiveError(f"successor must preserve {label}")
    for key, value in prior.items():
        if key not in incoming:
            raise AgentDesignArchiveError(f"successor removed established {label} field")
        if not _evidence_values_compatible(value, incoming[key]):
            raise AgentDesignArchiveError(f"contradictory {label} evidence")


def validate_status_evidence(record: AgentCandidateRecord) -> None:
    try:
        validate_w1_candidate_record_state(record)
    except ValueError as exc:
        raise AgentDesignArchiveError(str(exc)) from exc


def _frozen_evidence_plain(value: Mapping[str, AdasJsonValue] | None) -> dict[str, AdasJsonValue] | None:
    if value is None:
        return None
    return adas_json_to_plain(value)


def validate_transition(
    prior: AgentCandidateRecord | None,
    incoming: AgentCandidateRecord,
) -> None:
    if incoming.status in _FORBIDDEN_W1_TARGETS:
        raise AgentDesignArchiveError("W1 archive profile forbids this status transition target")
    if prior is not None and incoming.status is AgentCandidateStatus.ARCHIVED:
        for before, after in (
            (prior.static_gate_result, incoming.static_gate_result),
            (prior.evaluation_result, incoming.evaluation_result),
            (prior.w1_lab_stop_evidence, incoming.w1_lab_stop_evidence),
            (prior.rejection_reason, incoming.rejection_reason),
        ):
            if before is None and after is not None:
                raise AgentDesignArchiveError("archival must not fabricate terminal evidence")
    if prior is not None and prior.static_gate_result is not None:
        if incoming.static_gate_result is None:
            raise AgentDesignArchiveError("successor must preserve static gate evidence")
        _validate_accumulated_evidence(
            prior=_frozen_evidence_plain(prior.static_gate_result),
            incoming=_frozen_evidence_plain(incoming.static_gate_result),
            label="static gate",
        )
    if prior is not None and prior.evaluation_result is not None:
        if incoming.evaluation_result is None:
            if prior.status is AgentCandidateStatus.EVALUATED and incoming.status is AgentCandidateStatus.REJECTED:
                raise AgentDesignArchiveError("rejected successor must preserve evaluation evidence")
            raise AgentDesignArchiveError("successor must preserve evaluation evidence")
        _validate_accumulated_evidence(
            prior=_frozen_evidence_plain(prior.evaluation_result),
            incoming=_frozen_evidence_plain(incoming.evaluation_result),
            label="evaluation",
        )
    if prior is not None and prior.w1_lab_stop_evidence is not None:
        if incoming.w1_lab_stop_evidence is None:
            raise AgentDesignArchiveError("successor must preserve terminal stop evidence")
        if prior.w1_lab_stop_evidence.model_dump(mode="json") != incoming.w1_lab_stop_evidence.model_dump(mode="json"):
            raise AgentDesignArchiveError("contradictory terminal stop evidence")
    if incoming.evaluation_result is not None and prior is not None:
        if (
            prior.status not in {AgentCandidateStatus.EVALUATED, AgentCandidateStatus.REJECTED}
            and incoming.status is AgentCandidateStatus.REJECTED
        ):
            raise AgentDesignArchiveError("rejection must not fabricate evaluation results")
    if incoming.status is AgentCandidateStatus.REJECTED and prior is not None:
        if prior.status is AgentCandidateStatus.DRAFT:
            if incoming.static_gate_result is not None:
                raise AgentDesignArchiveError("pre-execution rejection must not fabricate static gate results")
            if incoming.evaluation_result is not None:
                raise AgentDesignArchiveError("pre-execution rejection must not fabricate evaluation results")
        if prior.status is AgentCandidateStatus.STATIC_GATE_PASSED and incoming.evaluation_result is not None:
            raise AgentDesignArchiveError("execution rejection must not fabricate evaluation results")
    if prior is not None and prior.rejection_reason is not None:
        if incoming.rejection_reason != prior.rejection_reason:
            raise AgentDesignArchiveError("successor must preserve rejection evidence")
    if prior is None:
        if incoming.status is not AgentCandidateStatus.DRAFT or incoming.sequence != 0:
            raise AgentDesignArchiveError("first snapshot must be DRAFT at sequence 0")
        validate_status_evidence(incoming)
        return
    if _identity_tuple(prior) != _identity_tuple(incoming):
        raise AgentDesignArchiveError("immutable candidate identity violation")
    if _immutable_provenance_tuple(prior) != _immutable_provenance_tuple(incoming):
        raise AgentDesignArchiveError("immutable configuration lineage violation")
    if incoming.sequence != prior.sequence + 1:
        raise AgentDesignArchiveError("snapshot sequence must increase by one")
    allowed = _W1_STATUS_TRANSITIONS.get(prior.status, frozenset())
    if incoming.status not in allowed:
        raise AgentDesignArchiveError("invalid lifecycle transition")
    validate_status_evidence(incoming)


def validate_evidence_bundle_against_archive(
    bundle: AgentCandidateEvidenceBundle,
    record: AgentCandidateRecord | None,
) -> None:
    if record is None:
        raise AgentDesignArchiveError("orphan evidence bundle rejected")
    if (
        record.candidate_id != bundle.candidate_id
        or record.objective_id != bundle.objective_id
        or record.tenant_id != bundle.tenant_id
        or record.workspace_id != bundle.workspace_id
    ):
        raise AgentDesignArchiveError("evidence bundle candidate mismatch")
    if record.model_dump(mode="json") != bundle.candidate_record.model_dump(mode="json"):
        raise AgentDesignArchiveError("evidence bundle must bind to archived candidate snapshot")
    if bundle.search_run_id is not None and bundle.search_run_id != record.search_run_id:
        raise AgentDesignArchiveError("evidence bundle search run mismatch")
    terminal = record.status in {
        AgentCandidateStatus.STATIC_GATE_FAILED,
        AgentCandidateStatus.REJECTED,
        AgentCandidateStatus.EVALUATED,
        AgentCandidateStatus.ARCHIVED,
    }
    if bundle.sealed and not terminal:
        raise AgentDesignArchiveError("sealed bundle requires terminal candidate status")
    if bundle.sealed:
        try:
            validate_sealed_terminal_evidence_bundle(bundle)
        except ValueError as exc:
            raise AgentDesignArchiveError(str(exc)) from exc
        if bundle.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE:
            if record.status in {
                AgentCandidateStatus.STATIC_GATE_FAILED,
                AgentCandidateStatus.REJECTED,
                AgentCandidateStatus.ARCHIVED,
            }:
                raise AgentDesignArchiveError("failed or rejected candidates cannot be selected")


def validate_new_selection(
    bundle: AgentCandidateEvidenceBundle,
    latest: AgentCandidateRecord | None,
) -> None:
    if bundle.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE and (
        latest is None
        or latest.status is not AgentCandidateStatus.EVALUATED
        or latest.snapshot_id != bundle.candidate_record.snapshot_id
    ):
        raise AgentDesignArchiveError("new selection requires current evaluated snapshot")


def freeze_evidence_bundle(bundle: AgentCandidateEvidenceBundle) -> AgentCandidateEvidenceBundle:
    payload = json.loads(bundle.model_dump_json())
    return AgentCandidateEvidenceBundle.model_validate(payload)


def _ensure_global_candidate_scope(
    history: dict[str, list[AgentCandidateRecord]],
    record: AgentCandidateRecord,
    *,
    tenant_id: str,
    workspace_id: str,
) -> None:
    existing = history.get(record.candidate_id)
    if not existing:
        return
    anchor = existing[0]
    if anchor.tenant_id != tenant_id or anchor.workspace_id != workspace_id:
        raise AgentDesignArchiveScopeError("candidate identity scope mismatch")


class InMemoryAgentDesignArchive:
    """Process-local append-only archive."""

    is_durable = False

    def __init__(self) -> None:
        self._history: dict[str, list[AgentCandidateRecord]] = {}
        self._snapshots: dict[str, AgentCandidateRecord] = {}
        self._bundles: dict[str, AgentCandidateEvidenceBundle] = {}
        self._deployments: dict[tuple[str, str, str], list[AgentCandidateDeploymentState]] = {}
        self._holds: set[tuple[str, str, str]] = set()
        self._removed: set[tuple[str, str, str]] = set()
        self._removed_runs: set[tuple[str, str, str, str]] = set()

    def place_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool:
        require_data_authorization(
            authorization,
            AdasDataAction.PLACE_LEGAL_HOLD,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            candidate_id=candidate_id,
        )
        if not self.get_candidate_history(candidate_id, tenant_id=tenant_id, workspace_id=workspace_id):
            return False
        self._holds.add((tenant_id, workspace_id, candidate_id))
        return True

    def release_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_data_authorization(
            authorization,
            AdasDataAction.RELEASE_LEGAL_HOLD,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            candidate_id=candidate_id,
        )
        key = (tenant_id, workspace_id, candidate_id)
        held = key in self._holds
        self._holds.discard(key)
        return held

    def compact(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        policy: AdasRetentionPolicy,
        now: datetime,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport:
        require_data_authorization(
            authorization,
            AdasDataAction.COMPACT,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        return self._remove(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            policy=policy,
            now=now,
            protected=protected_search_run_ids,
            unfinished=unfinished_promotion_candidate_ids,
        )

    def purge_scope(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport:
        require_data_authorization(
            authorization,
            AdasDataAction.PURGE,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        return self._remove(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            policy=None,
            now=None,
            protected=protected_search_run_ids,
            unfinished=unfinished_promotion_candidate_ids,
        )

    def _remove(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        policy: AdasRetentionPolicy | None,
        now: datetime | None,
        protected: frozenset[str],
        unfinished: frozenset[str],
    ) -> AdasArchiveRemovalReport:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        scope = (tenant_id, workspace_id)
        report = plan_archive_removal(
            records=[
                item.model_dump(mode="json")
                for item in self._snapshots.values()
                if (item.tenant_id, item.workspace_id) == scope
            ],
            bundles=[
                item.model_dump(mode="json")
                for item in self._bundles.values()
                if (item.tenant_id, item.workspace_id) == scope
            ],
            deployments=[
                item.model_dump(mode="json")
                for key, history in self._deployments.items()
                if key[:2] == scope
                for item in history
            ],
            held={key[2] for key in self._holds if key[:2] == scope},
            policy=policy,
            now=now,
            protected_search_run_ids=protected,
            unfinished_promotion_candidate_ids=unfinished,
        )
        removed = set(report.removed_ids)
        self._removed_runs.update((*scope, item, run) for item, run in report.removed_candidate_runs)
        for candidate_id in removed:
            self._removed.add((*scope, candidate_id))
            self._deployments.pop((*scope, candidate_id), None)
            history = self._history.get(candidate_id)
            if history and (history[0].tenant_id, history[0].workspace_id) == scope:
                del self._history[candidate_id]
        self._snapshots = {
            key: item
            for key, item in self._snapshots.items()
            if (item.tenant_id, item.workspace_id) != scope or item.candidate_id not in removed
        }
        self._bundles = {
            key: item
            for key, item in self._bundles.items()
            if (item.tenant_id, item.workspace_id) != scope or item.candidate_id not in removed
        }
        return with_removal_history(
            report,
            removed_ids=(key[2] for key in self._removed if key[:2] == scope),
            removed_runs=((key[2], key[3]) for key in self._removed_runs if key[:2] == scope),
            protected_search_run_ids=protected,
        )

    def append_deployment_state(self, state: AgentCandidateDeploymentState) -> AgentCandidateDeploymentState:
        require_secret_free(state, "deployment state")
        scope = {"tenant_id": state.tenant_id, "workspace_id": state.workspace_id}
        history = self.get_deployment_history(state.candidate_id, **scope)
        latest = self.get_latest_candidate_snapshot(state.candidate_id, **scope)
        replayed = replayed_deployment_state(history, state, latest)
        if replayed is not None:
            return replayed
        key = (state.tenant_id, state.workspace_id, state.candidate_id)
        self._deployments.setdefault(key, []).append(state)
        return state

    def get_deployment_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateDeploymentState]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        return list(self._deployments.get((tenant_id, workspace_id, candidate_id), ()))

    def _get_scoped_snapshot(
        self,
        snapshot_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        record = self._snapshots.get(snapshot_id)
        if record is None:
            return None
        if record.tenant_id != tenant_id or record.workspace_id != workspace_id:
            return None
        return record

    def append_candidate_snapshot(
        self,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        _assert_record_write_scope(record, tenant_id=tenant_id, workspace_id=workspace_id)
        require_secret_free(record, "candidate snapshot")
        frozen = freeze_candidate_record(record)
        _ensure_global_candidate_scope(self._history, frozen, tenant_id=tenant_id, workspace_id=workspace_id)
        if (tenant_id, workspace_id, frozen.candidate_id) in self._removed:
            raise AgentDesignArchiveError(REMOVED_CANDIDATE_MESSAGE)
        prior = self._history.get(frozen.candidate_id, [None])[-1]  # type: ignore[list-item]
        if frozen.snapshot_id in self._snapshots:
            existing = self._snapshots[frozen.snapshot_id]
            if existing.tenant_id != tenant_id or existing.workspace_id != workspace_id:
                raise AgentDesignArchiveScopeError("candidate identity scope mismatch")
            if existing.model_dump(mode="json") == frozen.model_dump(mode="json"):
                return existing
            raise AgentDesignArchiveError("conflicting snapshot identity")
        validate_parent_link(self._history, frozen)
        validate_transition(prior, frozen)
        self._snapshots[frozen.snapshot_id] = frozen
        self._history.setdefault(frozen.candidate_id, []).append(frozen)
        return frozen

    def get_latest_candidate_snapshot(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        history = self._history.get(candidate_id)
        if not history:
            return None
        latest = history[-1]
        if latest.tenant_id != tenant_id or latest.workspace_id != workspace_id:
            return None
        return latest

    def get_candidate_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        history = self._history.get(candidate_id, [])
        if not history:
            return []
        if history[0].tenant_id != tenant_id or history[0].workspace_id != workspace_id:
            return []
        return list(history)

    def list_candidates_for_objective(
        self,
        objective_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
        status: AgentCandidateStatus | None = None,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        latest: dict[str, AgentCandidateRecord] = {}
        for records in self._history.values():
            for record in records:
                if record.tenant_id != tenant_id or record.workspace_id != workspace_id:
                    continue
                if record.objective_id != objective_id:
                    continue
                prior = latest.get(record.candidate_id)
                if prior is None or record.sequence > prior.sequence:
                    latest[record.candidate_id] = record
        values = sorted(latest.values(), key=lambda item: (item.created_at, item.candidate_id, item.sequence))
        if status is None:
            return values
        return [item for item in values if item.status is status]

    def get_child_candidates(
        self,
        parent_candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        parent = self.get_latest_candidate_snapshot(parent_candidate_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if parent is None:
            return []
        children: list[AgentCandidateRecord] = []
        for records in self._history.values():
            latest = records[-1]
            if latest.parent_candidate_id != parent_candidate_id:
                continue
            if latest.tenant_id != tenant_id or latest.workspace_id != workspace_id:
                continue
            children.append(latest)
        return sorted(children, key=lambda item: item.candidate_id)

    def get_parent_candidate(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        latest = self.get_latest_candidate_snapshot(candidate_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if latest is None or latest.parent_candidate_id is None:
            return None
        return self.get_latest_candidate_snapshot(
            latest.parent_candidate_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        if bundle.tenant_id != tenant_id or bundle.workspace_id != workspace_id:
            raise AgentDesignArchiveScopeError("bundle scope mismatch")
        if not bundle.sealed:
            raise AgentDesignArchiveError("bundle must be sealed before append")
        require_secret_free(bundle, "evidence bundle")
        archived = self._get_scoped_snapshot(
            bundle.candidate_record.snapshot_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        validate_evidence_bundle_against_archive(bundle, archived)
        digest = bundle.bundle_digest or compute_evidence_bundle_digest(bundle)
        payload = bundle.model_dump(mode="python")
        payload["bundle_digest"] = digest
        frozen = freeze_evidence_bundle(AgentCandidateEvidenceBundle.model_validate(payload))
        verify_evidence_bundle_digest(frozen)
        if bundle.bundle_id in self._bundles:
            existing = self._bundles[bundle.bundle_id]
            if existing.tenant_id != tenant_id or existing.workspace_id != workspace_id:
                raise AgentDesignArchiveScopeError("bundle identity scope mismatch")
            if existing.model_dump(mode="json") == frozen.model_dump(mode="json"):
                return existing
            raise AgentDesignArchiveError("conflicting evidence bundle identity")
        validate_new_selection(
            frozen,
            self.get_latest_candidate_snapshot(
                frozen.candidate_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            ),
        )
        self._bundles[bundle.bundle_id] = frozen
        return frozen

    def get_sealed_evidence_bundle(
        self,
        bundle_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        bundle = self._bundles.get(bundle_id)
        if bundle is None:
            return None
        if bundle.tenant_id != tenant_id or bundle.workspace_id != workspace_id:
            return None
        if bundle.bundle_digest is not None:
            verify_evidence_bundle_digest(bundle)
        return bundle
