# © Artur Czarnecki. All rights reserved.

"""IIS-W1-05: contamination detection, sealing, reveal log, metrics and load profiles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.intelligence_x import custody
from benchmarks.intelligence_x.contamination import find_overlaps, fingerprint
from benchmarks.intelligence_x.custody import (
    CustodyAction,
    CustodyError,
    append_log,
    read_log,
    seal,
    verify_seal,
)
from benchmarks.intelligence_x.load_profiles import PROPOSED_LOAD_PROFILES, LoadProfileName
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.manifest import Manifest, load_manifest, manifest_path
from benchmarks.intelligence_x.metrics import clustered_interval, summarize, wilson
from benchmarks.intelligence_x.schema import TaskSpec
from benchmarks.intelligence_x.vocabulary import SEALED_POPULATIONS, Population

pytestmark = pytest.mark.unit

_DEVELOPMENT = load_open_population(Population.DEVELOPMENT)


def _task(task_id: str) -> TaskSpec:
    return next(t for t in _DEVELOPMENT if t.task_id == task_id)


def _variant(task: TaskSpec, **changes: object) -> TaskSpec:
    return TaskSpec.model_validate({**task.model_dump(mode="json"), **changes})


def test_injected_copy_is_detected_as_identical() -> None:
    original = _task("biz-dev-carrier-run")
    injected = _variant(original, task_id="leak-copy")
    assert [o.reason for o in find_overlaps([fingerprint(original), fingerprint(injected)])] == ["identical_content"]


def test_injected_renumbered_variant_is_detected() -> None:
    original = _task("biz-dev-carrier-run")
    payload = original.model_dump(mode="json")
    payload["task_id"] = "leak-renumbered"
    for resource in payload["inputs"]["resources"]:
        for row in resource["content"]:
            row["amount_cents"] += 13
    injected = TaskSpec.model_validate(payload)
    assert [o.reason for o in find_overlaps([fingerprint(original), fingerprint(injected)])] == ["renumbered_variant"]


def test_reworded_near_duplicate_is_detected() -> None:
    original = _task("col-dev-load-review")
    injected = _variant(original, task_id="leak-reworded", objective=original.objective.replace("shelf", "rack"))
    reasons = [o.reason for o in find_overlaps([fingerprint(original), fingerprint(injected)])]
    assert reasons and reasons[0] in {"near_duplicate", "renumbered_variant"}


@pytest.mark.parametrize("population", SEALED_POPULATIONS)
def test_sealed_slots_in_the_repository_are_empty(population: Population) -> None:
    manifest = load_manifest(manifest_path(population))
    assert manifest.state == "empty_slot"
    assert not manifest.sealed_entries and not manifest.open_entries


def _task_directory(tmp_path: Path) -> Path:
    """Holds an already open task: no sealed content is authored by these tests."""
    tasks = tmp_path / "tasks-in"
    tasks.mkdir()
    leaked = _task("biz-dev-carrier-run").model_dump(mode="json")
    (tasks / "a.json").write_text(json.dumps([leaked]), encoding="utf-8")
    return tasks


def _seal(tmp_path: Path) -> Manifest:
    return seal(
        population=Population.WAVE_QUALIFICATION,
        tasks_directory=_task_directory(tmp_path),
        store=tmp_path / "store",
        public_manifest=tmp_path / "public.json",
        custodian="custodian",
        authority="test",
    )


def test_sealing_an_open_task_is_refused_as_contamination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # pytest's temporary root lies inside the work tree, so the location guard is bypassed here.
    monkeypatch.setattr(custody, "require_outside_git", Path.resolve)
    with pytest.raises(CustodyError, match="overlaps"):
        _seal(tmp_path)


def test_seal_round_trip_publishes_only_commitments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(custody, "require_outside_git", Path.resolve)
    monkeypatch.setattr(custody, "load_open_population", lambda population: ())
    manifest = _seal(tmp_path)
    public = (tmp_path / "public.json").read_text(encoding="utf-8")
    assert "biz-dev-carrier-run" not in public and "IN-1" not in public
    assert load_manifest(tmp_path / "public.json").manifest_hash == manifest.manifest_hash
    verify_seal(tmp_path / "store", manifest)
    (tmp_path / "store" / "salt").write_text("other", encoding="utf-8")
    with pytest.raises(CustodyError):
        verify_seal(tmp_path / "store", manifest)


def test_sealing_inside_a_work_tree_is_refused(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(CustodyError, match="outside"):
        seal(
            population=Population.FINAL_HELD_OUT,
            tasks_directory=tmp_path,
            store=tmp_path / "store",
            public_manifest=tmp_path / "public.json",
            custodian="custodian",
            authority="test",
        )


def test_verify_seal_rejects_an_empty_slot(tmp_path: Path) -> None:
    (tmp_path / "salt").write_text("s", encoding="utf-8")
    (tmp_path / "tasks").mkdir()
    with pytest.raises(CustodyError):
        verify_seal(tmp_path, load_manifest(manifest_path(Population.FINAL_HELD_OUT)))


def test_reveal_log_detects_tampering(tmp_path: Path) -> None:
    log = tmp_path / "reveal_log.jsonl"
    for action in (CustodyAction.SEALED, CustodyAction.ACCESSED):
        append_log(
            log,
            actor="custodian",
            action=action,
            population=Population.FINAL_HELD_OUT,
            manifest_hash="sha256:0",
            purpose="test",
            authority="test",
        )
    assert [e.sequence for e in read_log(log)] == [1, 2]
    log.write_text(log.read_text(encoding="utf-8").replace("accessed", "revealed"), encoding="utf-8")
    with pytest.raises(CustodyError):
        read_log(log)


def test_wilson_and_cluster_intervals() -> None:
    assert wilson(0, 0).value is None
    observed = wilson(9, 10)
    assert observed.low == pytest.approx(0.596, abs=0.001)
    assert observed.high == pytest.approx(0.982, abs=0.001)
    assert clustered_interval([[True, True], [False, False]], seed=7) == (0.0, 1.0)


def test_missing_measurements_are_unavailable_not_zero() -> None:
    empty = summarize([])
    assert empty.cost_per_verified_goal is None and empty.p95_seconds_to_verified is None


def test_all_six_load_profiles_are_defined() -> None:
    assert {p.name for p in PROPOSED_LOAD_PROFILES} == set(LoadProfileName)
