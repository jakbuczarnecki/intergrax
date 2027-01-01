# © Artur Czarnecki. All rights reserved.

"""Builds the IIS-W9-03 coverage evidence file from run directories and pytest JUnit files.

It writes only what those inputs show. A run shows families and failure classes. A JUnit
test case counts only for the subjects it declares with ``record_property``
(``ii_subject``, ``ii_case_id``, ``ii_producing_task``); its candidate SHA is the declared
``ii_candidate_sha`` and is left out when the file names none. The reviewer is never
written, so the independent review stays outside this tool.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree

from benchmarks.intelligence_x.coverage import MAX_EVIDENCE_BYTES, Evidence, EvidenceFile, Result
from benchmarks.intelligence_x.harness.receipts import RECEIPTS_FILE, load_run
from benchmarks.intelligence_x.harness.summary import Refused, verify
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, OutcomeClass

_SHA = re.compile(r"[0-9a-f]{40}")


def _artifact(path: Path, base: Path) -> tuple[str, str]:
    resolved = path.resolve()
    if not resolved.is_relative_to(base):
        raise Refused("every input must be inside the folder of the evidence file")
    return resolved.relative_to(base).as_posix(), hashlib.sha256(resolved.read_bytes()).hexdigest()


def run_evidence(directory: Path, base: Path, candidate_sha: str, producer: str | None) -> list[Evidence]:
    plan, receipts = load_run(directory)
    if plan.population not in OPEN_POPULATIONS:
        raise Refused("a sealed run is not read here")
    tasks = {task.task_id: task for task in load_open_population(plan.population)}
    verify(plan, receipts, tasks)
    if plan.environment.code_sha != candidate_sha:
        raise Refused("a run is at another SHA than the candidate")
    passed: dict[str, bool] = {}
    for receipt in receipts:
        grade = receipt.record.grade
        good = grade.matches_expected and not grade.violations and grade.outcome is not OutcomeClass.FALSE_COMPLETION
        passed[receipt.record.task_id] = passed.get(receipt.record.task_id, True) and good
    path, digest = _artifact(directory / RECEIPTS_FILE, base)
    entries: list[Evidence] = []
    for task_id in sorted(passed):
        task = tasks[task_id]
        subjects = [task.family.value] + ([] if task.failure_class is None else [task.failure_class.value])
        entries.extend(
            Evidence(
                subject=subject,
                case_id=task_id,
                candidate_sha=plan.environment.code_sha,
                result=Result.PASSED if passed[task_id] else Result.FAILED,
                artifact_path=path,
                artifact_sha256=digest,
                producer=producer,
            )
            for subject in subjects
        )
    return entries


def _properties(element: ElementTree.Element, name: str) -> list[str]:
    return [p.get("value", "") for p in element.findall("properties/property") if p.get("name") == name]


def _single(case: ElementTree.Element, suite: ElementTree.Element, name: str) -> str | None:
    values = set(_properties(case, name)) or set(_properties(suite, name))
    if len(values) > 1:
        raise Refused(f"a JUnit test case declares {name} twice with different values")
    return values.pop() if values else None


def _result(case: ElementTree.Element) -> Result:
    if case.find("failure") is not None or case.find("error") is not None:
        return Result.FAILED
    if case.find("skipped") is not None:
        return Result.NOT_EXECUTED
    return Result.PASSED


def junit_evidence(report: Path, base: Path, producer: str | None) -> list[Evidence]:
    if not report.is_file() or report.stat().st_size > MAX_EVIDENCE_BYTES:
        raise Refused("a JUnit file is missing or too large")
    raw = report.read_bytes()
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise Refused("a JUnit file with a document type is not read")
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError as exc:
        raise Refused("a JUnit file is not XML") from exc
    path, digest = _artifact(report, base)
    entries: list[Evidence] = []
    for suite in root.iter("testsuite"):
        for case in suite.findall("testcase"):
            subjects = _properties(case, "ii_subject")
            if not subjects:
                continue
            case_id = _single(case, suite, "ii_case_id") or f"{case.get('classname', '')}::{case.get('name', '')}"
            entries.extend(
                Evidence(
                    subject=subject,
                    case_id=case_id,
                    candidate_sha=_single(case, suite, "ii_candidate_sha"),
                    result=_result(case),
                    artifact_path=path,
                    artifact_sha256=digest,
                    producer=producer,
                    producing_task=_single(case, suite, "ii_producing_task"),
                )
                for subject in sorted(set(subjects))
            )
    return entries


def build_evidence(
    *,
    output: Path,
    candidate_sha: str,
    run_directories: Sequence[Path],
    junit_files: Sequence[Path],
    producer: str | None = None,
) -> EvidenceFile:
    if not _SHA.fullmatch(candidate_sha):
        raise Refused("the candidate must be a full commit SHA")
    if output.exists():
        raise Refused("the evidence file already exists")
    base = output.resolve().parent
    entries: list[Evidence] = []
    for directory in run_directories:
        entries.extend(run_evidence(directory, base, candidate_sha, producer))
    for report in junit_files:
        entries.extend(junit_evidence(report, base, producer))
    if not entries:
        raise Refused("the inputs show no evidence")
    built = EvidenceFile(entries=tuple(entries))
    output.write_text(built.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8", newline="\n")
    return built
