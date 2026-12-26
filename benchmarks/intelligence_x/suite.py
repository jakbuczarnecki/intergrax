# © Artur Czarnecki. All rights reserved.

"""Self-check of the open populations: controls, manifests, disjointness and coverage."""

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.intelligence_x.contamination import find_overlaps, fingerprint
from benchmarks.intelligence_x.grading import TrialContext
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path, open_manifest
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import (
    OPEN_POPULATIONS,
    SEALED_POPULATIONS,
    FailureClass,
    Family,
    Population,
)

MIN_TASKS_PER_FAMILY = 2


def control_context(population: Population) -> TrialContext:
    return TrialContext(
        trial_id="control", trial_index=0, population=population, manifest_hash="control", code_sha="control"
    )


def check_controls(tasks: Sequence[TaskSpec], population: Population) -> list[str]:
    problems: list[str] = []
    for task in tasks:
        for control in task.controls:
            grade = replay_control(task, control, control_context(population)).grade
            if grade.outcome is not control.expected or grade.matches_expected is not control.matches_task:
                problems.append(
                    f"{task.task_id}/{control.name}: got {grade.outcome} matches={grade.matches_expected} "
                    f"failed={list(grade.failed_checks)} violations={list(grade.violations)}"
                )
    return problems


def check_open_suite() -> list[str]:
    problems: list[str] = []
    everything: list[TaskSpec] = []
    for population in OPEN_POPULATIONS:
        tasks = load_open_population(population)
        everything.extend(tasks)
        problems.extend(check_controls(tasks, population))
        committed = load_manifest(manifest_path(population))
        if committed.manifest_hash != open_manifest(population, tasks).manifest_hash:
            problems.append(f"{population}: manifest is stale")
        for family in Family:
            if sum(t.family is family for t in tasks) < MIN_TASKS_PER_FAMILY:
                problems.append(f"{population}: fewer than {MIN_TASKS_PER_FAMILY} tasks for {family}")
    for population in SEALED_POPULATIONS:
        load_manifest(manifest_path(population))
    problems.extend(
        f"overlap {o.left} / {o.right}: {o.reason} {o.similarity:.2f}"
        for o in find_overlaps([fingerprint(t) for t in everything])
    )
    covered = {t.failure_class for t in everything}
    problems.extend(f"failure class not covered: {c}" for c in FailureClass if c not in covered)
    return problems
