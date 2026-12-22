# © Artur Czarnecki. All rights reserved.

"""NPSC-5F Final — frozen baseline Git provenance guards."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from testing_support.frozen_baseline_provenance import (
    FrozenBaselineProvenanceError,
    assert_frozen_baseline_commit_exists,
    assert_frozen_baseline_is_ancestor_of_remote,
    assert_frozen_baseline_reachable,
)
from testing_support.npsc5f_final_evidence_plane_drift import NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA
from testing_support.npsc5f_r1_event_spine_drift import R1_EVENT_SPINE_PRE_QUALIFICATION_BASELINE_SHA
from testing_support.npsc5f_r1_protected_drift import R1_POST_R2_QUALIFIED_BASELINE_SHA
from testing_support.npsc5f_r2_protected_drift import R2_POST_QUALIFIED_BASELINE_SHA
from testing_support.npsc5f_r3_h1_upstream_event_drift import NPSC5F_R3_H1_QUALIFIED_BASELINE_SHA
from testing_support.npsc5f_r3_protected_drift import R3_POST_QUALIFIED_BASELINE_SHA
from testing_support.npsc5f_r4_protected_drift import R4_POST_QUALIFIED_BASELINE_SHA

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ORPHAN_W5_H1_LOCAL_SHA = "8879dc8aa6b5be809b3081b61cd5d12b24b6183f"


def test_npsc5f_baseline_commit_exists() -> None:
    assert_frozen_baseline_commit_exists(
        repo_root=_REPO_ROOT,
        baseline_sha=NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA,
    )


def test_npsc5f_baseline_is_ancestor_of_origin_development() -> None:
    assert_frozen_baseline_is_ancestor_of_remote(
        repo_root=_REPO_ROOT,
        baseline_sha=NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA,
        remote_ref="origin/development",
    )


def test_npsc5f_baseline_reachable_without_reflog_dependency() -> None:
    assert_frozen_baseline_reachable(
        repo_root=_REPO_ROOT,
        baseline_sha=NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA,
        remote_ref="origin/development",
    )


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        [
            "git",
            "-c",
            "user.name=provenance-test",
            "-c",
            "user.email=provenance-test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def test_npsc5f_invalid_orphan_baseline_not_ancestor_of_origin_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)  # an inherited GIT_DIR would redirect writes to another repository
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "commit", "--quiet", "--allow-empty", "-m", "published")
    _git(tmp_path, "update-ref", "refs/remotes/origin/development", "HEAD")
    orphan_sha = _git(tmp_path, "commit-tree", "HEAD^{tree}", "-m", "local only")

    assert_frozen_baseline_commit_exists(repo_root=tmp_path, baseline_sha=orphan_sha)
    with pytest.raises(FrozenBaselineProvenanceError, match="not an ancestor"):
        assert_frozen_baseline_is_ancestor_of_remote(
            repo_root=tmp_path,
            baseline_sha=orphan_sha,
            remote_ref="origin/development",
        )


def test_npsc5f_pinned_baselines_are_not_the_rejected_local_sha() -> None:
    pinned = (
        NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA,
        R1_EVENT_SPINE_PRE_QUALIFICATION_BASELINE_SHA,
        R1_POST_R2_QUALIFIED_BASELINE_SHA,
        R2_POST_QUALIFIED_BASELINE_SHA,
        R3_POST_QUALIFIED_BASELINE_SHA,
        NPSC5F_R3_H1_QUALIFIED_BASELINE_SHA,
        R4_POST_QUALIFIED_BASELINE_SHA,
    )
    assert _ORPHAN_W5_H1_LOCAL_SHA not in pinned
