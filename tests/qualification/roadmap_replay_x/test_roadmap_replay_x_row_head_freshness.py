# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-GATE-R1 (F2): a ledger row's head must contain the latest change of its path.

Seeded negatives run on throwaway git repositories. The real-repository test compares the violations
with the exact set of paths whose row is still missing or stale and is owned by ECS-S2-01-RP4.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.qualification.roadmap_replay_x import _row_head_freshness as fresh
from tests.qualification.roadmap_replay_x._prod_delta_disposition import ProdDeltaDisposition

_PATH = "intergrax/runtime/mod.py"

# Every changed path has a ledger row (AFS-W2-08-P53) except the pending entries below, each with its reason.
# The gate stays exact: any other violation, or a path changed without a row, is red.
KNOWN_PENDING_RP4_VIOLATIONS: frozenset[str] = frozenset(
    {
        # Pinned by EC03/EC04: the LKW policy wiring test is an EC03 accepted path, its rows must carry the pinned
        # EC03 settlement head and `witness=PASS` with an EC04-DELTA-02 replay. The PR 1852 change (a test of the
        # strict composition refusing an unmatched side-effecting tool) was not replayed under that witness here,
        # so no newer row is claimed and the path stays pending (owner AFS-W2-08-P53, replay not run).
        "stale_row_head:applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py",
        # The PostgreSQL adapter replay (test_postgresql_bounded_fetch) needs `psycopg`, which is not installed in this
        # environment (ImportError at collection), so no row is claimed for it (owner AFS-W2-08-P53, replay not run).
        "stale_row_head:intergrax/integrations/providers/relational_store/postgresql/adapter.py",
    }
)
KNOWN_PENDING_RP4_UNROWED_PATHS: frozenset[str] = frozenset()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        text=True,
    ).strip()


def _commit(repo: Path, rel: str, text: str, message: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "r"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    return path


def _row(head: str, path: str = _PATH) -> ProdDeltaDisposition:
    return ProdDeltaDisposition(path=path, disposition="d", regression_evidence="e", qualification_head_sha=head)


def _violations(repo: Path, base: str, *rows: ProdDeltaDisposition) -> tuple[str, ...]:
    latest = fresh.latest_change_commits(repo, base)
    return fresh.row_head_freshness_violations(repo, rows, latest)


def test_row_at_the_latest_commit_is_green(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _commit(repo, _PATH, "a = 1\n", "add")
    last = _commit(repo, _PATH, "a = 2\n", "change")
    assert _violations(repo, base, _row(last)) == ()


def test_row_written_before_a_later_change_is_red(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    first = _commit(repo, _PATH, "a = 1\n", "add")
    _commit(repo, _PATH, "a = 2\n", "later change")
    assert _violations(repo, base, _row(first)) == (f"stale_row_head:{_PATH}",)


def test_any_covering_row_is_enough(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    first = _commit(repo, _PATH, "a = 1\n", "add")
    last = _commit(repo, _PATH, "a = 2\n", "change")
    assert _violations(repo, base, _row(first), _row(last)) == ()


def test_squashed_branch_tip_with_identical_blob_is_covered(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _git(repo, "switch", "-q", "-c", "pr")
    tip = _commit(repo, _PATH, "a = 2\n", "pr tip")
    _git(repo, "switch", "-q", "main")
    _commit(repo, _PATH, "a = 2\n", "squash")
    assert fresh.head_covers(repo, tip, _git(repo, "rev-parse", "HEAD"), _PATH) == "blob"
    assert _violations(repo, base, _row(tip)) == ()


def test_squashed_branch_tip_with_different_blob_is_red(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _git(repo, "switch", "-q", "-c", "pr")
    tip = _commit(repo, _PATH, "a = 1\n", "pr tip")
    _git(repo, "switch", "-q", "main")
    _commit(repo, _PATH, "a = 2\n", "squash with a later edit")
    assert _violations(repo, base, _row(tip)) == (f"stale_row_head:{_PATH}",)


def test_row_head_not_in_the_repository_is_reported_not_assumed(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _commit(repo, _PATH, "a = 1\n", "add")
    assert _violations(repo, base, _row("1" * 40)) == (f"row_head_unavailable:{_PATH}",)


def test_path_without_row_is_listed_but_not_a_freshness_violation(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _commit(repo, _PATH, "a = 1\n", "add")
    latest = fresh.latest_change_commits(repo, base)
    assert fresh.row_head_freshness_violations(repo, (), latest) == ()
    assert fresh.rows_missing_for_changed_paths(repo, (), latest) == (_PATH,)


def test_paths_outside_the_product_roots_are_ignored(repo: Path) -> None:
    base = _commit(repo, "README.md", "x\n", "base")
    _commit(repo, "docs/note.md", "n\n", "docs")
    assert fresh.latest_change_commits(repo, base) == {}


def test_real_ledger_matches_the_exact_known_set() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    latest = fresh.latest_change_commits(repo_root)
    violations = frozenset(fresh.row_head_freshness_violations(repo_root, latest=latest))
    unrowed = frozenset(fresh.rows_missing_for_changed_paths(repo_root, latest=latest))
    assert violations == KNOWN_PENDING_RP4_VIOLATIONS, sorted(violations ^ KNOWN_PENDING_RP4_VIOLATIONS)
    assert unrowed == KNOWN_PENDING_RP4_UNROWED_PATHS, sorted(unrowed ^ KNOWN_PENDING_RP4_UNROWED_PATHS)


def test_real_ledger_without_the_rp4_rows_is_red_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository: dropping the RP4 rows brings back exactly their four paths."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp4_prod_delta import ECS_S2_01_RP4_PROD_DELTA_BATCHES
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp4_paths = {path for path, _, _ in ECS_S2_01_RP4_PROD_DELTA_BATCHES}
    assert len(rp4_paths) == 4
    rows = tuple(r for r in REPLAY_X_L2_SCOPED_PROD_DELTA if r.path not in rp4_paths)
    latest = fresh.latest_change_commits(repo_root)
    missing = frozenset(fresh.rows_missing_for_changed_paths(repo_root, rows, latest))
    assert missing == rp4_paths | KNOWN_PENDING_RP4_UNROWED_PATHS


def test_real_ledger_without_the_rp5_rows_is_red_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository: dropping the RP5 rows brings back exactly the 5 paths they cover
    (on top of the pending paths of other owners), 4 as stale row heads (an older row exists: the two EC03 paths,
    search_controller, root_execution_port) and 1 as unrowed path (experiment_budget). Every other path is covered by a
    P46 row or owned by another item, so RP5 does not row it a second time."""
    from tests.qualification.roadmap_replay_x._afs_w2_08_p53_prod_delta import AFS_W2_08_P53_QUALIFICATION_HEADS
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp5_prod_delta import (
        ECS_S2_01_RP5_PROD_DELTA_BATCHES,
        ECS_S2_01_RP5_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp5_paths = {path for path, _, _ in ECS_S2_01_RP5_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP5_PROD_DELTA_BATCHES) == len(rp5_paths) == 5
    # Rows that re-pinned an RP5 path to a later head (AFS-W2-08-P53) are dropped as well: the negative asks what the
    # RP5 paths look like without any row after their RP5 head.
    rows = tuple(
        r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
        if r.qualification_head_sha != ECS_S2_01_RP5_QUALIFICATION_HEAD
        and not (r.path in rp5_paths and r.qualification_head_sha in AFS_W2_08_P53_QUALIFICATION_HEADS)
    )
    latest = fresh.latest_change_commits(repo_root)
    # An RP5 path may be pending again (changed after the RP5 head); the seeded negative still counts it as RP5's.
    pending_stale = {v.split(":", 1)[1] for v in KNOWN_PENDING_RP4_VIOLATIONS} - rp5_paths
    stale = (
        frozenset(v.split(":", 1)[1] for v in fresh.row_head_freshness_violations(repo_root, rows, latest))
        - pending_stale
    )
    unrowed = frozenset(fresh.rows_missing_for_changed_paths(repo_root, rows, latest)) - KNOWN_PENDING_RP4_UNROWED_PATHS
    assert stale | unrowed == rp5_paths, sorted((stale | unrowed) ^ rp5_paths)
    assert not stale & unrowed
    assert (len(stale), len(unrowed)) == (4, 1)
