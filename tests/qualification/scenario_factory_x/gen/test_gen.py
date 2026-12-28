# © Artur Czarnecki. All rights reserved.

"""Refusals and reporting of the runner, on toy problems invented here.

The toy set has nothing to do with the sealed set and is not derived from it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ..common.doubles import TEST_SCANNER_ENV
from ..common.run_bundle import TreeState
from .runner import GenRequest, ProblemOutcome, run_sealed_set
from .seal import GenRefused, Problem

_SHA = "a" * 40
_TOY = [
    {"id": f"TOY-{index}", "domain": f"toy-domain-{index}", "problem_statement": "count the paper clips"}
    for index in range(5)
]


class _Runner:
    """Test double. It says REAL_PERSON only so that the bundle logic runs inside ``tmp_path``."""

    human_actions = "REAL_PERSON"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def run(self, problem: Problem) -> ProblemOutcome:
        self.seen.append(problem.problem_id)
        if problem.problem_id == "TOY-1":
            raise RuntimeError("toy failure")
        return ProblemOutcome(completed=False, scenario_id=problem.problem_id, stopped_at="toy")


def _clean(root: Path) -> TreeState:
    return TreeState(_SHA, ())


def _ready(request: GenRequest, tree_state: object) -> list[str]:
    """The refusals below start after the preconditions, which are tested on their own."""
    return []


def _request(root: Path, *, digest: str | None = None) -> GenRequest:
    content = json.dumps(_TOY).encode("utf-8")
    (root / "set.json").write_bytes(content)
    digest = digest or hashlib.sha256(content).hexdigest()
    seal = f"# toy\n## Current seal TOY\n| Record ID | `TOY` |\n| Digest of `set.json` | `{digest}` |\n"
    (root / "seal.md").write_text(seal, encoding="utf-8")
    common = {"seal_record_id": "TOY", "digest_sha256": digest}
    reveal = {
        "schema_version": "sfx.gen_reveal_record.v1",
        "factory_sha": _SHA,
        "revealed_by": "unit fixture",
        "revealed_at": "unit fixture",
        "evaluator": "unit fixture",
        "evaluator_did_not_implement": True,
    }
    custody = {"schema_version": "sfx.gen_custody_record.v1", "custodian": "unit fixture", "recorded_at": "x"}
    (root / "reveal.json").write_text(json.dumps({**common, **reveal}), encoding="utf-8")
    (root / "custody.json").write_text(json.dumps({**common, **custody}), encoding="utf-8")
    return GenRequest(
        repo_root=root,
        reveal_record=root / "reveal.json",
        custody_record=root / "custody.json",
        set_path=root / "set.json",
        run_id="toy-run",
        engineering_mode="DETERMINISTIC_SCAFFOLD",
        seal_record=root / "seal.md",
    )


def test_without_a_reveal_record_nothing_is_loaded(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request.reveal_record.unlink()
    (tmp_path / "set.json").unlink()
    loaded: list[int] = []
    with pytest.raises(GenRefused, match="reveal"):
        run_sealed_set(request, lambda: loaded.append(1) or _Runner(), tree_state=_clean, preconditions=_ready)
    assert not loaded


def test_digest_mismatch_runs_nothing(tmp_path: Path) -> None:
    runner = _Runner()
    with pytest.raises(GenRefused, match="digest mismatch"):
        run_sealed_set(_request(tmp_path, digest="0" * 64), lambda: runner, tree_state=_clean, preconditions=_ready)
    assert not runner.seen
    assert not (tmp_path / ".tmp").exists()


def test_every_problem_is_reported(tmp_path: Path) -> None:
    report = run_sealed_set(_request(tmp_path), _Runner, tree_state=_clean, preconditions=_ready)
    assert [row["status"] for row in report["problems"]] == ["STOPPED", "FAILED", "STOPPED", "STOPPED", "STOPPED"]
    assert report["result"] == "REPORTED"


def test_factory_change_voids_the_result(tmp_path: Path) -> None:
    runner = _Runner()

    def tree_state(root: Path) -> TreeState:
        return TreeState(_SHA, ("agents/scenario_factory/x.py",) if runner.seen else ())

    report = run_sealed_set(_request(tmp_path), lambda: runner, tree_state=tree_state, preconditions=_ready)
    assert report["result"] == "VOID"
    assert not (tmp_path / ".tmp" / "proof" / "sfx" / "toy-run" / "bundle.json").exists()


@pytest.mark.parametrize("double_set", [False, True])
def test_an_unready_run_reads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, double_set: bool) -> None:
    if double_set:
        monkeypatch.setenv(TEST_SCANNER_ENV, "1")
    request = _request(tmp_path)
    request.reveal_record.unlink()
    (tmp_path / "set.json").unlink()
    loaded: list[int] = []

    with pytest.raises(GenRefused, match="preconditions are not met") as refused:
        run_sealed_set(request, lambda: loaded.append(1) or _Runner(), tree_state=_clean)

    assert not loaded
    assert "GATE-SFX-ENTRY" in str(refused.value)
    assert (TEST_SCANNER_ENV in str(refused.value)) is double_set
