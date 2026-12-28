# © Artur Czarnecki. All rights reserved.

"""Read helpers over the lifecycle stream and the versioned records."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.specification.validation_record import SpecificationValidationRecord

from .records import ScenarioRecords

REUSE_RESOLUTIONS = frozenset({"REUSE_AS_IS", "REUSE_WITH_CONFIGURATION"})


def seconds_between(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def events(records: ScenarioRecords) -> list[c.ScenarioLifecycleRecord] | None:
    """The stream in order, or ``None`` when it is empty or has a gap or a broken chain."""
    stream = sorted(records.of(c.ScenarioLifecycleRecord), key=lambda event: event.sequence)
    if not stream or [event.sequence for event in stream] != list(range(1, len(stream) + 1)):
        return None
    for previous, current in zip(stream, stream[1:]):
        if current.previous_record_digest != previous.canonical_digest:
            return None
    return stream


def transitions(records: ScenarioRecords) -> list[c.ScenarioLifecycleRecord] | None:
    stream = events(records)
    return None if stream is None else [e for e in stream if e.event_kind == "TRANSITION"]


def first_transition_to(records: ScenarioRecords, state: str) -> c.ScenarioLifecycleRecord | None:
    return next((e for e in transitions(records) or () if e.to == state), None)


def first_version(records: ScenarioRecords, record_type: type[Any]) -> Any | None:
    found = [record for record in records.of(record_type) if record.version == 1]
    return min(found, key=lambda record: record.created_at) if found else None


def jobs(records: ScenarioRecords) -> list[list[c.EngineeringJobRecord]]:
    """Jobs by creation time, each as its versions in order."""
    grouped: dict[str, list[c.EngineeringJobRecord]] = {}
    for record in records.of(c.EngineeringJobRecord):
        grouped.setdefault(record.artifact_id, []).append(record)
    for versions in grouped.values():
        versions.sort(key=lambda record: record.version)
    return sorted(grouped.values(), key=lambda versions: versions[0].created_at)


def approved_blueprint(records: ScenarioRecords) -> c.ScenarioBlueprint | None:
    """The blueprint version named by the latest BLUEPRINTED to APPROVED transition."""
    approvals = [e for e in transitions(records) or () if (e.from_state, e.to) == ("BLUEPRINTED", "APPROVED")]
    if not approvals or approvals[-1].subject_artifact_ref is None:
        return None
    digest = approvals[-1].subject_artifact_ref.canonical_digest
    return next((b for b in records.of(c.ScenarioBlueprint) if b.canonical_digest == digest), None)


def first_passing_specification(records: ScenarioRecords) -> c.BusinessScenarioSpecification | None:
    passed = {
        verdict.specification_digest
        for verdict in records.of(SpecificationValidationRecord)
        if verdict.result == "VALID"
    }
    ordered = sorted(records.of(c.BusinessScenarioSpecification), key=lambda s: s.version)
    # Only a valid draft is stored, so an earliest stored version without its verdict is unknown.
    if ordered and ordered[0].canonical_digest in passed:
        return ordered[0]
    return None
