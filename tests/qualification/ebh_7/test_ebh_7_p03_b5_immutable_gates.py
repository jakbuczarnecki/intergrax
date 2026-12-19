# © Artur Czarnecki. All rights reserved.

"""B5-F01/F02 adversarial gates for P03 immutable evidence and executable identity."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from scripts.qualification import verify_ebh7_p03_immutable_evidence as identity_verifier
from scripts.qualification.verify_ebh7_p03_immutable_evidence import (
    _DIGESTS_REL,
    _git_show,
    _path_allowed,
    _resolve_replay_path,
    _sha256_bytes,
    verify_executable_tree_identity,
    verify_immutable_digests_at_git_sha,
    verify_manifest_pins,
)
from tests.qualification.ebh_7._constants import EBH7_EVIDENCE_PUBLICATION_SHA, EBH7_TEST_EXECUTION_SHA

_REPO = Path(__file__).resolve().parents[3]
_TEST_SHA = EBH7_TEST_EXECUTION_SHA
_EVIDENCE_SHA = EBH7_EVIDENCE_PUBLICATION_SHA
_REPLAY_SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO, text=True).strip()


def test_b5_path_allowlist_rejects_intergrax_change() -> None:
    assert _path_allowed("docs/project/maintainers/qualification/foo.md")
    assert not _path_allowed("intergrax/runtime/foo.py")


def test_b5_path_allowlist_admits_only_the_exact_ent_audit_baseline() -> None:
    folder = "tests/qualification/ent_audit_x"
    assert _path_allowed(f"{folder}/ENTERPRISE_AUDIT_BASELINE.json")
    assert not _path_allowed(f"{folder}/CANDIDATE_ENTERPRISE_AUDIT_BASELINE.json")
    assert not _path_allowed(f"{folder}/conftest.py")


@pytest.mark.parametrize(
    ("changed", "accepted"),
    [
        ("tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json", True),
        ("tests/qualification/ent_audit_x/CANDIDATE_ENTERPRISE_AUDIT_BASELINE.json", False),
        ("tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json.bak", False),
        ("tests/qualification/ent_audit_x/baseline.py", False),
    ],
)
def test_b5_post_pin_identity_accepts_only_the_allowlisted_baseline_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str, accepted: bool
) -> None:
    def git(*args: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false")
        return subprocess.check_output(["git", *identity, *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "pin")
    pin = git("rev-parse", "HEAD")
    target = tmp_path / changed
    target.parent.mkdir(parents=True)
    target.write_text("{}\n", encoding="utf-8")
    git("add", "--", changed)
    git("commit", "-q", "-m", "post-pin")
    monkeypatch.setattr(identity_verifier, "_REPO", tmp_path)

    expected = nullcontext() if accepted else pytest.raises(AssertionError, match="identity violated")
    with expected:
        verify_executable_tree_identity(pin, git("rev-parse", "HEAD"))


def test_b5_immutable_digests_git_objects_at_replay_head() -> None:
    verify_immutable_digests_at_git_sha(_REPLAY_SHA)


def test_b5_executable_identity_test_vs_replay_head() -> None:
    verify_executable_tree_identity(_TEST_SHA, _REPLAY_SHA)


def test_b5_manifest_pins_match_frozen_roles() -> None:
    verify_manifest_pins(
        test_execution_sha=_TEST_SHA,
        evidence_publication_sha=_EVIDENCE_SHA,
    )


def test_b5_manifest_pins_match_the_independent_sha_ladder() -> None:
    """The constants come from the MANIFEST; the ladder is the independent record a re-pin must update too."""
    ladder = (_REPO / "docs/project/maintainers/qualification/EBH_7_SHA_LADDER.md").read_text(encoding="utf-8")
    for role, pin in (("TEST_EXECUTION_SHA", _TEST_SHA), ("EVIDENCE_PUBLICATION_SHA", _EVIDENCE_SHA)):
        rows = [ln for ln in ladder.splitlines() if ln.startswith(f"| {role} |")]
        assert rows, role
        assert all(pin in row for row in rows), role


def test_b5_immutable_digests_fail_on_wrong_git_tree_sha() -> None:
    recorded = json.loads(_git_show(_REPLAY_SHA, _DIGESTS_REL))["sha256"]
    mismatched = [
        rel
        for rel, expected in recorded.items()
        if _sha256_bytes(_git_show(_TEST_SHA, _resolve_replay_path(rel))) != expected
    ]
    assert mismatched, "replay-head digests must reject the TEST_EXECUTION_SHA tree bytes"


def test_b5_cli_all_pre_pytest_exit_zero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/qualification/verify_ebh7_p03_immutable_evidence.py",
            "--mode",
            "all-pre-pytest",
            "--test-execution-sha",
            _TEST_SHA,
            "--evidence-publication-sha",
            _EVIDENCE_SHA,
            "--replay-head-sha",
            _REPLAY_SHA,
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_b5_cli_identity_fails_when_replay_equals_test_only_for_docs() -> None:
    """Replay must not silently alias TEST without allowlisted diff only."""
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/qualification/verify_ebh7_p03_immutable_evidence.py",
            "--mode",
            "identity",
            "--test-execution-sha",
            _TEST_SHA,
            "--evidence-publication-sha",
            _EVIDENCE_SHA,
            "--replay-head-sha",
            "0000000000000000000000000000000000000000",
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
