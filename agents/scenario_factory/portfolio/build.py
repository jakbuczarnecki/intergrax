# © Artur Czarnecki. All rights reserved.

"""Joins sighted lines into opportunities and builds the entries; a pure function of the records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext

from agents.scenario_factory.contracts.base import ArtifactVersionRef
from agents.scenario_factory.value.opportunity import OpportunityAssessment

from .contracts import (
    Amount,
    AnsweredBy,
    AssessedAs,
    HistoryEvent,
    OpportunityBuildEntry,
    OpportunityDecision,
    OpportunitySighting,
    PortfolioEntry,
    PortfolioFinding,
    SightedLine,
    State,
)


@dataclass(frozen=True, slots=True)
class Seen:
    sighting: OpportunitySighting
    line: SightedLine


def ordered(sightings: Sequence[OpportunitySighting]) -> list[OpportunitySighting]:
    return sorted(sightings, key=lambda item: (item.observed_at, item.artifact_id))


def join(sightings: Sequence[OpportunitySighting]) -> list[list[Seen]]:
    """Lines that share a loss key, directly or through other lines, are one opportunity."""
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = [Seen(sighting, line) for sighting in ordered(sightings) for line in sighting.lines]
    for item in seen:
        first = root(item.line.loss_keys[0])
        for key in item.line.loss_keys[1:]:
            parent[root(key)] = first
    groups: dict[str, list[Seen]] = {}
    for item in seen:
        groups.setdefault(root(item.line.loss_keys[0]), []).append(item)
    return list(groups.values())


def keys_of(group: Sequence[Seen]) -> frozenset[str]:
    return frozenset(key for item in group for key in item.line.loss_keys)


def identity(group: Sequence[Seen]) -> str:
    """From the earliest sighting, so later runs do not rename the opportunity."""
    first = group[0].sighting
    earliest = min(key for item in group if item.sighting is first for key in item.line.loss_keys)
    return f"opportunity-{earliest.removeprefix('sha256:')[:32]}"


def observations(group: Sequence[Seen]) -> list[tuple[OpportunitySighting, tuple[Amount, ...]]]:
    """The amounts of the loss as each run that saw it states them, oldest first."""
    runs: dict[str, tuple[OpportunitySighting, dict[str, Decimal]]] = {}
    with localcontext(prec=200):
        for item in group:
            sums = runs.setdefault(item.sighting.artifact_id, (item.sighting, {}))[1]
            if item.line.counted:
                currency = item.line.currency
                sums[currency] = sums.get(currency, Decimal(0)) + Decimal(item.line.amount)
    return [
        (sighting, tuple(Amount(currency=code, amount=format(total, "f")) for code, total in sorted(sums.items())))
        for sighting, sums in runs.values()
        # A run whose lines here were all counted elsewhere states no amount for this opportunity.
        if sums
    ]


def _same(left: Sequence[Amount], right: Sequence[Amount]) -> bool:
    return [(item.currency, Decimal(item.amount)) for item in left] == [
        (item.currency, Decimal(item.amount)) for item in right
    ]


def _history(
    seen: Sequence[tuple[OpportunitySighting, tuple[Amount, ...]]], decisions: Sequence[OpportunityDecision]
) -> tuple[HistoryEvent, ...]:
    events: list[HistoryEvent] = []
    previous: tuple[Amount, ...] | None = None
    for sighting, amounts in seen:
        if previous is None or not _same(previous, amounts):
            kind = "FOUND" if previous is None else "AMOUNT_CHANGED"
            events.append(HistoryEvent(at=sighting.observed_at, kind=kind, amounts=amounts, choice=None, by=None))
        previous = amounts
    events.extend(
        HistoryEvent(at=item.created_at, kind="DECIDED", amounts=item.amounts, choice=item.choice, by=item.decided_by)
        for item in decisions
    )
    return tuple(sorted(events, key=lambda event: event.at))


def _assessments(group: Sequence[Seen], assessments: Sequence[OpportunityAssessment]) -> tuple[AssessedAs, ...]:
    digests = {item.line.finding_digest for item in group}
    found: list[AssessedAs] = []
    for assessment in assessments:
        options = tuple(
            option.option_id
            for option in assessment.options
            if any(ref.finding_digest in digests for ref in option.finding_refs)
        )
        if options:
            ref: ArtifactVersionRef = assessment.artifact_ref()
            found.append(AssessedAs(assessment_ref=ref, option_ids=options))
    return tuple(found)


def entry(
    group: Sequence[Seen],
    *,
    assessments: Sequence[OpportunityAssessment],
    decisions: Sequence[OpportunityDecision],
    builds: Sequence[OpportunityBuildEntry],
) -> PortfolioEntry:
    keys = keys_of(group)
    mine = sorted(
        (item for item in decisions if keys.intersection(item.loss_keys)),
        key=lambda item: (item.created_at, item.artifact_id, item.version),
    )
    seen = observations(group)
    latest = seen[-1][1]
    assessed = _assessments(group, assessments)
    decision = mine[-1] if mine else None
    state: State = decision.choice if decision is not None else ("ASSESSED" if assessed else "NEW")
    findings = {
        (item.sighting.scenario_id, item.sighting.run_id, item.line.finding_id, item.line.line_id): PortfolioFinding(
            scenario_id=item.sighting.scenario_id,
            run_id=item.sighting.run_id,
            finding_id=item.line.finding_id,
            finding_digest=item.line.finding_digest,
            line_id=item.line.line_id,
        )
        for item in group
    }
    return PortfolioEntry(
        opportunity_id=identity(group),
        state=state,
        findings=tuple(findings[name] for name in sorted(findings)),
        amounts=latest,
        first_seen=group[0].sighting.observed_at,
        last_seen=group[-1].sighting.observed_at,
        assessments=assessed,
        decision_ref=None if decision is None else decision.artifact_ref(),
        changed_since_decision=decision is not None and not _same(decision.amounts, latest),
        loss_keys=tuple(sorted(keys)),
        history=_history(seen, mine),
        answered_by=tuple(
            AnsweredBy(
                scenario_id=item.scenario_id, work_item_id=item.work_item_id, build_entry_ref=item.artifact_ref()
            )
            for item in sorted(builds, key=lambda item: (item.created_at, item.artifact_id))
            if keys.intersection(item.loss_keys)
        ),
    )
