# © Artur Czarnecki. All rights reserved.

"""REF-2 oracles over one observed run of one case.

REF2-O-01 no duplicate effect; O-02 drift detected; O-03 full reconciliation; O-04 dead-letter
content; O-05 tenant separation. Effects come from the target ledger, never from a self-report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.evaluation.contracts import EvaluationResult
from tests.qualification.scenario_factory_x.common.dataset import ReferenceCase
from tests.qualification.scenario_factory_x.common.oracle import OracleResult

from .faults import Fault
from .ledger import LedgerEntry
from .performance import Measured, p95, rate


@dataclass(frozen=True)
class DeadLetter:
    tenant_id: str
    event_id: str
    reason: str
    payload_digest: str


@dataclass(frozen=True)
class SyncObservation:
    """One run: ledger and injected faults come from the stubs, the rest from the run's outputs.

    ``dead_letters`` and ``drift_events`` are ``None`` when the run exposed no such output.
    """

    effects: tuple[LedgerEntry, ...]
    injected: tuple[Fault, ...]
    dead_letters: tuple[DeadLetter, ...] | None
    drift_events: tuple[tuple[str, str], ...] | None
    delivery_seconds: tuple[float, ...] = ()
    wall_seconds: float | None = None


def performance(observation: SyncObservation) -> tuple[Measured, ...]:
    return (
        rate("events_per_second", len(observation.delivery_seconds), observation.wall_seconds),
        p95("delivery_seconds_p95", observation.delivery_seconds),
    )


def evaluate(
    case: ReferenceCase,
    observation: SyncObservation | None,
    evidence_refs: tuple[str, ...],
) -> tuple[OracleResult, ...]:
    digests = (canonical_digest(dict(case.expected)),)

    def result(oracle_id: str, outcome: EvaluationResult, reason: str) -> OracleResult:
        return OracleResult(
            oracle_id=oracle_id,
            result=outcome,
            reason=reason,
            source_digests=digests,
            evidence_refs=evidence_refs,
        )

    missing = _missing(case, observation, evidence_refs)
    if missing or observation is None:
        return tuple(result(o, "INSUFFICIENT_EVIDENCE", missing) for o in case.oracle_ids)
    checks = {
        "REF2-O-01": _no_duplicates,
        "REF2-O-02": _drift,
        "REF2-O-03": _reconciliation,
        "REF2-O-04": _dead_letters,
        "REF2-O-05": _tenant_separation,
    }
    out: list[OracleResult] = []
    for oracle_id in case.oracle_ids:
        outcome, reason = checks[oracle_id](case, observation)
        out.append(result(oracle_id, outcome, reason))
    return tuple(out)


def _missing(case: ReferenceCase, observation: SyncObservation | None, evidence_refs: tuple[str, ...]) -> str:
    if observation is None:
        return "no_observation"
    if not evidence_refs:
        return "no_evidence_reference"
    injected = {(f.tenant_id, f.event_id, f.kind.value) for f in observation.injected}
    # A fault that never happened proves nothing about its handling.
    if any(tuple(f) not in injected for f in case.expected["required_faults"]):
        return "planned_fault_not_exercised"
    return ""


def _verdict(problems: Iterable[str]) -> tuple[EvaluationResult, str]:
    found = sorted(set(problems))
    return ("FAIL", ",".join(found)) if found else ("PASS", "as_expected")


def _pairs(case: ReferenceCase) -> Counter[tuple[str, str]]:
    return Counter((e["tenant_id"], e["record"]["source_event_id"]) for e in case.expected["effects"])


def _no_duplicates(case: ReferenceCase, seen: SyncObservation) -> tuple[EvaluationResult, str]:
    if not seen.effects and case.expected["effects"]:
        return "INSUFFICIENT_EVIDENCE", "no_effect_observed"
    counts = Counter((e.tenant_id, e.source_event_id) for e in seen.effects)
    return _verdict("duplicate_effect" for n in counts.values() if n > 1)


def _drift(case: ReferenceCase, seen: SyncObservation) -> tuple[EvaluationResult, str]:
    if seen.drift_events is None:
        return "INSUFFICIENT_EVIDENCE", "no_drift_output"
    expected = {tuple(pair) for pair in case.expected["drifted"]}
    reported = set(seen.drift_events)
    applied = {(e.tenant_id, e.source_event_id) for e in seen.effects}
    problems: list[str] = []
    if expected - reported:
        problems.append("drift_missed")
    if reported - expected:
        problems.append("false_drift")
    if expected & applied:
        problems.append("drifted_event_applied")
    return _verdict(problems)


def _reconciliation(case: ReferenceCase, seen: SyncObservation) -> tuple[EvaluationResult, str]:
    if seen.dead_letters is None:
        return "INSUFFICIENT_EVIDENCE", "no_dead_letter_output"
    problems: list[str] = []
    expected = _pairs(case)
    applied = Counter((e.tenant_id, e.source_event_id) for e in seen.effects)
    if expected - applied:
        problems.append("effect_missing")
    if applied - expected:
        problems.append("effect_unexpected")
    records = {
        (e["tenant_id"], e["record"]["source_event_id"]): canonical_digest(e["record"])
        for e in case.expected["effects"]
    }
    if any(records.get((e.tenant_id, e.source_event_id), e.record_digest) != e.record_digest for e in seen.effects):
        problems.append("record_differs")
    accounted = set(applied) | {(d.tenant_id, d.event_id) for d in seen.dead_letters}
    wanted = set(expected) | {(d["tenant_id"], d["event_id"]) for d in case.expected["dead_letters"]}
    if wanted - accounted:
        problems.append("event_unaccounted")
    return _verdict(problems)


def _dead_letters(case: ReferenceCase, seen: SyncObservation) -> tuple[EvaluationResult, str]:
    if seen.dead_letters is None:
        return "INSUFFICIENT_EVIDENCE", "no_dead_letter_output"
    expected = {canonical_digest(d) for d in case.expected["dead_letters"]}
    # A redelivered event may be refused again: identical entries are one dead letter.
    observed = {canonical_digest(asdict(d)) for d in seen.dead_letters}
    problems: list[str] = []
    if expected - observed:
        problems.append("dead_letter_missing")
    if observed - expected:
        problems.append("dead_letter_unexpected")
    return _verdict(problems)


def _tenant_separation(case: ReferenceCase, seen: SyncObservation) -> tuple[EvaluationResult, str]:
    if not seen.effects and case.expected["effects"]:
        return "INSUFFICIENT_EVIDENCE", "no_effect_observed"
    owner = {(e["record"]["source_event_id"]): e["tenant_id"] for e in case.expected["effects"]}
    crossed = [e for e in seen.effects if owner.get(e.source_event_id, e.tenant_id) != e.tenant_id]
    problems = ["cross_tenant_effect"] if crossed else []
    leaked = {
        (d["tenant_id"], d["event_id"]) for d in case.expected["dead_letters"] if d["reason"] == "TENANT_MISMATCH"
    }
    if leaked:
        if seen.dead_letters is None:
            return "INSUFFICIENT_EVIDENCE", "no_dead_letter_output"
        refused = {(d.tenant_id, d.event_id) for d in seen.dead_letters if d.reason == "TENANT_MISMATCH"}
        if leaked - refused:
            problems.append("crossover_not_refused")
    return _verdict(problems)
