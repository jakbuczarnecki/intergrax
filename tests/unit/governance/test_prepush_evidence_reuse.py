# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
from scripts.governance.igx_gov import prepush_evidence as ev
from scripts.governance.igx_gov import ticket

SEL = ["tests/unit/a", "tests/unit/b.py"]
OPTS = "profile=smoke -m ci_smoke -q --tb=line"


def _fp(**over: object) -> dict:
    fp: dict = {
        "commit": "c1",
        "tree": "t1",
        "clean": True,
        "interpreter": "3.12.1",
        "platform": "win32",
        "lock": "abc",
        "env": {"CI": "", "PYTHONHASHSEED": "", "PYTEST_ADDOPTS": "", "IGX_PROFILE": ""},
        "options": OPTS,
    }
    fp.update(over)
    return fp


def _junit(path: Path, outcomes: dict[str, str]) -> Path:
    body = ""
    for name, outcome in outcomes.items():
        inner = {"passed": "", "failed": "<failure/>", "skipped": "<skipped/>", "error": "<error/>"}[outcome]
        body += f'<testcase classname="tests.unit.a" name="{name}">{inner}</testcase>'
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>", encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / "igx-test-evidence"


def _recorded(store: Path, tmp_path: Path, fp: dict | None = None, outcomes: dict | None = None) -> str | None:
    junit = _junit(tmp_path / "r.xml", {"test_x": "passed", "test_y": "passed"} if outcomes is None else outcomes)
    return ev.record(store, fp or _fp(), SEL, junit)


def test_exact_match_reuses(store: Path, tmp_path: Path) -> None:
    rid = _recorded(store, tmp_path)
    assert rid
    answer, rec = ev.decide(store, _fp(), list(reversed(SEL)), [])
    assert answer == "reuse"
    assert rec is not None
    assert rec["id"] == rid


@pytest.mark.parametrize(
    "change",
    [
        {"commit": "c2", "tree": "t2"},
        {"tree": "t2"},
        {"interpreter": "3.12.2"},
        {"platform": "linux"},
        {"lock": "def"},
        {"env": {"CI": "", "PYTHONHASHSEED": "1", "PYTEST_ADDOPTS": "", "IGX_PROFILE": ""}},
        {"options": OPTS + " -x"},
        {"options": "profile=full -m ci_smoke -q --tb=line"},
        {"options": None},
        {"lock": ""},
    ],
)
def test_each_fingerprint_change_runs(store: Path, tmp_path: Path, change: dict) -> None:
    _recorded(store, tmp_path)
    assert ev.decide(store, _fp(**change), SEL, [])[0] == "run"


def test_different_selectors_run(store: Path, tmp_path: Path) -> None:
    _recorded(store, tmp_path)
    assert ev.decide(store, _fp(), [SEL[0]], [])[0] == "run"
    assert ev.decide(store, _fp(), [*SEL, "tests/unit/c"], [])[0] == "run"
    assert ev.decide(store, _fp(), [], [])[0] == "run"


def test_dirty_tree_runs_and_is_never_recorded(store: Path, tmp_path: Path) -> None:
    assert _recorded(store, tmp_path, fp=_fp(clean=False)) is None
    _recorded(store, tmp_path)
    assert ev.decide(store, _fp(clean=False), SEL, [])[0] == "run"


def test_dirty_record_on_disk_is_never_reused(store: Path) -> None:
    store.mkdir()
    rec = {"schema": 1, "id": "dirty", "fp": _fp(clean=False), "selectors": sorted(SEL), "cases": {"a::b": "passed"}}
    (store / "dirty.json").write_text(json.dumps(rec), encoding="utf-8")
    assert ev.decide(store, _fp(), SEL, [])[0] == "run"


@pytest.mark.parametrize("extra", [["-k", "foo"], ["-m", "x"], ["--deselect", "a::b"], ["-kfoo"], ["--lf"]])
def test_filtered_run_never_proves(store: Path, tmp_path: Path, extra: list[str]) -> None:
    _recorded(store, tmp_path)
    assert ev.decide(store, _fp(), SEL, extra)[0] == "run"


@pytest.mark.parametrize("outcomes", [{"t": "failed"}, {"t": "skipped"}, {"a": "passed", "b": "error"}, {}])
def test_failure_skip_or_empty_run_is_not_recorded(store: Path, tmp_path: Path, outcomes: dict) -> None:
    assert _recorded(store, tmp_path, outcomes=outcomes) is None
    assert ev.decide(store, _fp(), SEL, [])[0] == "run"


def test_unreadable_junit_is_not_recorded(store: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.xml"
    bad.write_text("<not xml", encoding="utf-8")
    assert ev.record(store, _fp(), SEL, bad) is None
    assert ev.record(store, _fp(), SEL, tmp_path / "missing.xml") is None


def test_corrupt_store_runs_and_does_not_crash(store: Path, tmp_path: Path) -> None:
    _recorded(store, tmp_path)
    for path in store.glob("*.json"):
        path.write_text("{ not json", encoding="utf-8")
    assert ev.decide(store, _fp(), SEL, [])[0] == "run"
    (store / "x.json").write_text(json.dumps({"schema": 1, "id": 5}), encoding="utf-8")
    (store / "y.json").write_text("[]", encoding="utf-8")
    assert ev.decide(store, _fp(), SEL, [])[0] == "run"


def test_tampered_record_with_failed_case_runs(store: Path, tmp_path: Path) -> None:
    _recorded(store, tmp_path)
    path = next(store.glob("*.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["cases"]["tests.unit.a::test_x"] = "failed"
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert ev.decide(store, _fp(), SEL, [])[0] == "run"


def test_store_path_is_a_file_runs(tmp_path: Path) -> None:
    blocker = tmp_path / "igx-test-evidence"
    blocker.write_text("x", encoding="utf-8")
    assert ev.decide(blocker, _fp(), SEL, [])[0] == "run"
    assert _recorded(blocker, tmp_path) is None


def test_missing_store_runs(tmp_path: Path) -> None:
    assert ev.decide(tmp_path / "nope", _fp(), SEL, [])[0] == "run"


def test_ci_and_no_reuse_refuse() -> None:
    assert ev.reuse_refusal({"CI": "1"}, False) == "CI always runs fresh"
    assert ev.reuse_refusal({"CI": "true"}, True) == "CI always runs fresh"
    assert ev.reuse_refusal({}, True) == "--no-reuse"
    assert ev.reuse_refusal({}, False) is None


def test_ticket_mode_only_for_smoke_and_honors_ci_and_no_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    assert ticket._evidence_mode("smoke", False) == "reuse"
    assert ticket._evidence_mode("smoke", True) == "record"
    for profile in ("fast", "enterprise", "full", "all"):
        assert ticket._evidence_mode(profile, False) is None
    monkeypatch.setenv("CI", "1")
    assert ticket._evidence_mode("smoke", False) is None


def test_run_ticket_sets_and_restores_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("IGX_PREPUSH_EVIDENCE", "reuse")  # an inherited value is never trusted
    seen: list[str | None] = []

    def fake(*, profile: str, skip_smoke: bool) -> int:
        seen.append(os.environ.get("IGX_PREPUSH_EVIDENCE"))
        return 0

    monkeypatch.setattr(ticket, "_run_ticket", fake)
    assert ticket.run_ticket(profile="fast") == 0
    assert ticket.run_ticket(profile="smoke", no_reuse=True) == 0
    assert seen == [None, "record"]
    assert os.environ["IGX_PREPUSH_EVIDENCE"] == "reuse"  # restored


def test_pruning_keeps_newest_cap(store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ev, "MAX_RECORDS", 3)
    ids = []
    for i in range(6):
        fp = copy.deepcopy(_fp(tree=f"t{i}"))
        ids.append(_recorded(store, tmp_path, fp=fp))
        path = store / f"{ids[-1]}.json"
        os.utime(path, (1000 + i, 1000 + i))
    ev.prune(store, 3)
    left = {p.stem for p in store.glob("*.json")}
    assert left == set(ids[-3:])
