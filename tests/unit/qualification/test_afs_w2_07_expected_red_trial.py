# © Artur Czarnecki. All rights reserved.

"""AFS-W2-07 — the expected-red trial covers every required gate and restores the tree."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from scripts.qualification import afs_w2_07_expected_red_trial as trial

pytestmark = pytest.mark.unit


def test_every_required_gate_has_exactly_one_seed() -> None:
    gates = trial.gate_inventory()

    assert trial.coverage_findings(gates, trial.SEEDS, trial.required_checks()) == []
    assert len({gate.gate_id for gate in gates}) == len(gates)


def test_unseeded_gate_and_uncovered_required_check_fail() -> None:
    gates = (*trial.gate_inventory(), trial.Gate("boundary-gates/check_zz", ("x",), ("x",), ("x",)))

    assert trial.coverage_findings(gates, trial.SEEDS, ["Zz / zz-check"]) == [
        "gate without a seed: boundary-gates/check_zz",
        "required check not covered: Zz / zz-check",
    ]


def test_every_seed_applies_to_the_current_tree() -> None:
    root = Path(__file__).resolve().parents[3]
    for gate_id, seed in trial.SEEDS.items():
        for change in seed.changes:
            if isinstance(change, trial.NewFile):
                assert not (root / change.path).exists(), gate_id
            else:
                text = (root / change.path).read_text(encoding="utf-8")
                assert trial.re.subn(change.pattern, change.replacement, text, count=1)[0] != text, gate_id


def _repository(tmp_path: Path) -> Path:
    (tmp_path / "kept.py").write_bytes(b"VALUE = 1\r\n")
    for args in (("init", "-q"), ("add", "kept.py")):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    return tmp_path


def _status(root: Path) -> str:
    done = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout


def test_seed_is_visible_to_git_and_restored_after_an_error(tmp_path: Path) -> None:
    root = _repository(tmp_path)
    before = _status(root)
    seed = trial.Seed(
        "x", (trial.NewFile("pkg/new.py", "import applications\n"), trial.Edit("kept.py", "VALUE = 1", "VALUE = 2"))
    )

    with pytest.raises(RuntimeError, match="boom"), trial.applied(root, seed):
        assert "pkg/new.py" in _status(root)
        assert (root / "kept.py").read_bytes() == b"VALUE = 2\r\n"
        raise RuntimeError("boom")

    assert (root / "kept.py").read_bytes() == b"VALUE = 1\r\n"
    assert not (root / "pkg").exists()
    assert _status(root) == before


def test_seed_that_changes_nothing_is_refused(tmp_path: Path) -> None:
    root = _repository(tmp_path)
    seed = trial.Seed("x", (trial.Edit("kept.py", "ABSENT", "VALUE"),))

    with pytest.raises(trial.TrialError, match="does not apply"), trial.applied(root, seed):
        pytest.fail("the gate must not run")


def test_red_for_another_reason_or_red_clean_tree_is_not_accepted() -> None:
    red = trial.RunRecord(("x",), 1, "0", "red.log")
    clean = replace(red, exit_code=0, log="clean.log")
    result = trial.GateResult("g", ("p",), "sig", True, red, clean)

    assert result.accepted
    assert not replace(result, signature_found=False).accepted
    assert not replace(result, red=clean).accepted
    assert not replace(result, clean=red).accepted
