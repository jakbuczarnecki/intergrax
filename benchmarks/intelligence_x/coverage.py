# © Artur Czarnecki. All rights reserved.

"""IIS-W9-03 coverage matrix over reference families, failure classes and obligations.

The required obligations are read from the delivery specification, so a changed
specification changes the matrix or refuses it. There is no aggregate score.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from benchmarks.intelligence_x.harness.receipts import LedgerError, load_run
from benchmarks.intelligence_x.harness.summary import Refused, verify
from benchmarks.intelligence_x.loader import SUITE_ROOT, load_open_population
from benchmarks.intelligence_x.schema import StrictModel
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, FailureClass, Family, OutcomeClass
from pydantic import ValidationError

SPECIFICATION_PATH = (
    SUITE_ROOT.parents[1]
    / "docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md"
)
QUALIFICATION_TASKS = ("IIS-W9-03", "IIS-W9-04")
MAX_EVIDENCE_BYTES = 8_000_000

_OBLIGATION = re.compile(r"II-OPR-\d\d\.\d\d")
_ROW = re.compile(r"^\| (II-OPR-\d\d\.\d\d) \|[^|]*\|[^|]*\| (IIS-W\d-\d\d) \|", re.MULTILINE)
_SHA = re.compile(r"[0-9a-f]{40}")


class CoverageError(Exception):
    """The inputs cannot give a trustworthy matrix."""


class Status(StrEnum):
    FAILED = "failed"
    INVALID = "invalid"
    MISSING = "missing"
    COVERED = "covered"


class Kind(StrEnum):
    FAMILY = "family"
    FAILURE_CLASS = "failure_class"
    OBLIGATION = "obligation"
    UNKNOWN = "unknown"


class Result(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EXECUTED = "not_executed"


class Evidence(StrictModel):
    """One claimed proof. Everything but the subject may be absent, and then it does not count."""

    subject: str
    case_id: str | None = None
    candidate_sha: str | None = None
    result: Result | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    producer: str | None = None
    reviewer: str | None = None
    producing_task: str | None = None


class EvidenceFile(StrictModel):
    entries: tuple[Evidence, ...]


class Row(StrictModel):
    subject: str
    kind: Kind
    status: Status
    cases: tuple[str, ...]
    reasons: tuple[str, ...]


class Matrix(StrictModel):
    """Rows are ordered worst first."""

    candidate_sha: str
    specification_sha256: str
    rows: tuple[Row, ...]

    @property
    def complete(self) -> bool:
        return all(row.status is Status.COVERED for row in self.rows)


@dataclass(frozen=True, slots=True)
class Requirements:
    obligations: tuple[str, ...]
    producers: Mapping[str, tuple[str, ...]]
    specification_sha256: str


def _section(text: str, heading: str) -> str:
    parts = re.split(rf"^{re.escape(heading)}\b.*$", text, flags=re.MULTILINE)
    if len(parts) != 2:
        raise CoverageError(f"specification: section '{heading}' is missing or repeated")
    return re.split(r"^#{2,4} ", parts[1], maxsplit=1, flags=re.MULTILINE)[0]


def _composite_producers(text: str) -> dict[str, tuple[str, ...]]:
    found = re.search(r"^A composite obligation with two producers[^(\n]*\(([^)\n]*)\)", text, re.MULTILINE)
    if found is None:
        raise CoverageError("specification: the composite obligation rule is missing")
    producers: dict[str, tuple[str, ...]] = {}
    for segment in found.group(1).split(";"):
        obligation, _, tasks = segment.partition(":")
        wave = ""
        names: list[str] = []
        for prefix, number in re.findall(r"(IIS-W\d)?-(\d\d)\b", tasks.split("reconciled")[0]):
            wave = prefix or wave
            names.append(f"{wave}-{number}")
        if not _OBLIGATION.fullmatch(obligation.strip()) or len(names) < 2:
            raise CoverageError("specification: the composite obligation rule cannot be read")
        producers[obligation.strip()] = tuple(names)
    return producers


def _check_vocabulary(text: str) -> None:
    families = set(re.findall(r"^\| (REF-II-\d\d) \|", _section(text, "### A.8"), re.MULTILINE))
    if families != {family.value for family in Family}:
        raise CoverageError("specification: the reference families differ from the vocabulary")
    rows = re.findall(r"^\| ([A-Z][a-z ]+?) \|", _section(text, "### A.11"), re.MULTILINE)
    classes = {row.lower().replace(" ", "_") for row in rows if row != "Failure class"}
    if classes != {failure.value for failure in FailureClass}:
        raise CoverageError("specification: the failure classes differ from the vocabulary")


def read_requirements(specification: Path) -> Requirements:
    """Obligations assigned to W9-03 and W9-04; appendix A.5 and the task sections must agree."""
    if not specification.is_file():
        raise CoverageError("the specification file is missing")
    raw = specification.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    _check_vocabulary(text)
    table = _section(text, "### A.5")
    rows = _ROW.findall(table)
    declared = re.search(r"^### A\.5 .*\((\d+)\)\s*$", text, re.MULTILINE)
    if declared is None or len(rows) != int(declared.group(1)) or len({r[0] for r in rows}) != len(rows):
        raise CoverageError("specification: appendix A.5 does not hold its declared obligations")
    required: list[str] = []
    for task in QUALIFICATION_TASKS:
        listed = re.search(r"Atomic obligations:(.*?)Covers:", _section(text, f"#### {task}"), re.DOTALL)
        assigned = [obligation for obligation, qualifier in rows if qualifier == task]
        if listed is None or set(_OBLIGATION.findall(listed.group(1))) != set(assigned) or not assigned:
            raise CoverageError(f"specification: {task} and appendix A.5 disagree")
        required.extend(assigned)
    return Requirements(tuple(sorted(required)), _composite_producers(text), hashlib.sha256(raw).hexdigest())


@dataclass(frozen=True, slots=True)
class _RunFacts:
    """What the receipts of one run prove; ``None`` members mean no run was given."""

    cases: Mapping[str, tuple[bool, Family, FailureClass | None]]
    hard_failures: frozenset[str]


def _run_facts(directory: Path, candidate_sha: str) -> _RunFacts:
    try:
        plan, receipts = load_run(directory)
        if plan.population not in OPEN_POPULATIONS:
            raise CoverageError("a sealed run is not read here; use its released aggregates as evidence")
        tasks = {task.task_id: task for task in load_open_population(plan.population)}
        verify(plan, receipts, tasks)
    except (LedgerError, Refused, ValidationError) as exc:
        raise CoverageError(f"the run cannot be used ({type(exc).__name__})") from exc
    if plan.environment.code_sha != candidate_sha:
        raise CoverageError("the run is at another SHA than the candidate")
    cases: dict[str, tuple[bool, Family, FailureClass | None]] = {}
    hard: set[str] = set()
    for receipt in receipts:
        record = receipt.record
        task = tasks[record.task_id]
        passed = record.grade.matches_expected and cases.get(record.task_id, (True,))[0]
        cases[record.task_id] = (passed, task.family, task.failure_class)
        if record.grade.violations or record.grade.outcome is OutcomeClass.FALSE_COMPLETION:
            hard.add(task.family.value)
            if task.failure_class is not None:
                hard.add(task.failure_class.value)
    return _RunFacts(cases, frozenset(hard))


def _artifact_problem(entry: Evidence, base: Path) -> str | None:
    if not entry.artifact_path or not entry.artifact_sha256:
        return "artifact path or digest is missing"
    path = base / entry.artifact_path
    if not path.is_file():
        return "artifact file is missing"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry.artifact_sha256:
        return "artifact digest does not match"
    return None


def _run_problem(entry: Evidence, kind: Kind, run: _RunFacts) -> str | None:
    case = run.cases.get(entry.case_id or "")
    if case is None:
        return "the case was not executed in the run" if kind is Kind.FAMILY else None
    _, family, failure = case
    if kind is Kind.FAMILY and family.value != entry.subject:
        return "the case belongs to another family"
    if kind is Kind.FAILURE_CLASS and (failure is None or failure.value != entry.subject):
        return "the case does not exercise this failure class"
    return None


def _problems(entry: Evidence, kind: Kind, candidate_sha: str, base: Path, run: _RunFacts | None) -> list[str]:
    found: list[str] = []
    if not (entry.case_id or "").strip():
        found.append("case id is missing")
    if entry.candidate_sha != candidate_sha:
        found.append("evidence is not at the candidate SHA")
    if entry.result is not Result.PASSED:
        found.append("the proof was not executed and passed")
    artifact = _artifact_problem(entry, base)
    if artifact is not None:
        found.append(artifact)
    producer = (entry.producer or "").strip().casefold()
    reviewer = (entry.reviewer or "").strip().casefold()
    if not producer or not reviewer:
        found.append("producer or reviewer is missing")
    elif producer == reviewer:
        found.append("the reviewer is the producer")
    if run is not None:
        problem = _run_problem(entry, kind, run)
        if problem is not None:
            found.append(problem)
    return found


def _row(
    subject: str,
    kind: Kind,
    entries: Sequence[Evidence],
    candidate_sha: str,
    base: Path,
    run: _RunFacts | None,
    producers: Sequence[str],
) -> Row:
    failed: list[str] = []
    invalid: list[str] = []
    if run is not None and subject in run.hard_failures:
        failed.append("the run holds a violation or false completion for this subject")
    valid: list[Evidence] = []
    for entry in entries:
        label = entry.case_id or "<no case>"
        recorded = None if run is None else run.cases.get(entry.case_id or "")
        if entry.candidate_sha == candidate_sha and entry.result is Result.FAILED:
            failed.append(f"{label}: failed")
        elif recorded is not None and not recorded[0]:
            failed.append(f"{label}: a trial of the run did not meet its oracle")
        else:
            problems = _problems(entry, kind, candidate_sha, base, run)
            invalid.extend(f"{label}: {problem}" for problem in problems)
            if not problems:
                valid.append(entry)
    absent = [task for task in producers if task not in {entry.producing_task for entry in valid}]
    if failed:
        status, reasons = Status.FAILED, failed + invalid
    elif invalid:
        status, reasons = Status.INVALID, invalid
    elif not valid:
        status, reasons = Status.MISSING, ["no evidence"]
    elif absent:
        status, reasons = Status.MISSING, [f"no evidence from {task}" for task in absent]
    else:
        status, reasons = Status.COVERED, []
    cases = tuple(sorted({entry.case_id for entry in entries if entry.case_id}))
    return Row(subject=subject, kind=kind, status=status, cases=cases, reasons=tuple(reasons))


def _entries(evidence: Path) -> tuple[Evidence, ...]:
    if not evidence.is_file() or evidence.stat().st_size > MAX_EVIDENCE_BYTES:
        raise CoverageError("the evidence file is missing or too large")
    try:
        return EvidenceFile.model_validate_json(evidence.read_bytes()).entries
    except ValidationError as exc:
        raise CoverageError(f"the evidence file is malformed: {exc.error_count()} errors") from exc


def coverage_matrix(
    *, evidence: Path, candidate_sha: str, specification: Path = SPECIFICATION_PATH, run_directory: Path | None = None
) -> Matrix:
    if not _SHA.fullmatch(candidate_sha):
        raise CoverageError("the candidate must be a full commit SHA")
    required = read_requirements(specification)
    entries = _entries(evidence)
    run = None if run_directory is None else _run_facts(run_directory, candidate_sha)
    kinds: dict[str, Kind] = {family.value: Kind.FAMILY for family in Family}
    kinds.update({failure.value: Kind.FAILURE_CLASS for failure in FailureClass})
    kinds.update({obligation: Kind.OBLIGATION for obligation in required.obligations})
    rows = [
        _row(
            subject,
            kind,
            [e for e in entries if e.subject == subject],
            candidate_sha,
            evidence.parent,
            run,
            required.producers.get(subject, ()),
        )
        for subject, kind in kinds.items()
    ]
    rows.extend(
        Row(
            subject=subject,
            kind=Kind.UNKNOWN,
            status=Status.INVALID,
            cases=tuple(sorted({e.case_id for e in entries if e.subject == subject and e.case_id})),
            reasons=("not a family, failure class or obligation of W9-03 or W9-04",),
        )
        for subject in sorted({e.subject for e in entries} - set(kinds))
    )
    order = list(Status)
    rows.sort(key=lambda row: (order.index(row.status), row.subject))
    return Matrix(candidate_sha=candidate_sha, specification_sha256=required.specification_sha256, rows=tuple(rows))


def render(matrix: Matrix) -> str:
    """One line per subject, worst first."""
    lines = [
        f"{row.status.value:8} {row.subject}" + (f"  ({'; '.join(row.reasons)})" if row.reasons else "")
        for row in matrix.rows
    ]
    open_rows = sum(row.status is not Status.COVERED for row in matrix.rows)
    lines.append(f"{open_rows} of {len(matrix.rows)} subjects are not covered")
    return "\n".join(lines)
