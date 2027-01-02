# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-GATE-R1 (F2): a ledger row's head must contain the latest change of its path.

Seeded negatives run on throwaway git repositories. The real-repository test compares the violations
with the exact set of paths whose row is still missing or stale (empty since ECS-S2-01-RP6).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.qualification.roadmap_replay_x import _row_head_freshness as fresh
from tests.qualification.roadmap_replay_x._prod_delta_disposition import ProdDeltaDisposition

_PATH = "intergrax/runtime/mod.py"

# ECS-S2-01-RP6 rowed every path that was pending here at its fixed base 20d1d3815909. AFS-W2-08-P53 rowed the paths
# that changed on development after that base (PRs 1915, 1920-1922, 1925-1927, 1929, 1931), each with a replay of its
# evidence file. AFS-W7-05 rowed the PostgreSQL adapter, the last pending stale path, after its replay
# (test_postgresql_bounded_fetch, test_postgresql_cancel_bound) ran with the integrations-postgresql extra.
# Derived from the gate functions at the merged HEAD, not copied.
KNOWN_PENDING_RP4_VIOLATIONS: frozenset[str] = frozenset()
# The old name of a module renamed by 57a4b66a21. The gate reads history without rename detection, so the deleted
# name counts as a changed path; no row can carry it (the scoped gate detects renames and rejects such a row). The
# module is rowed under its new name, intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py.
# The second entry is the old name of a module renamed by e9e59974f2 (OD-AF-68), for the same reason. The module is
# rowed under its new name, intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py.
KNOWN_PENDING_RP4_UNROWED_PATHS: frozenset[str] = frozenset(
    {
        "intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py",
        "intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py",
    }
)
_PENDING_PATHS: frozenset[str] = frozenset(v.split(":", 1)[1] for v in KNOWN_PENDING_RP4_VIOLATIONS) | (
    KNOWN_PENDING_RP4_UNROWED_PATHS
)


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


def _without_p27_rows_for(rows: tuple[ProdDeltaDisposition, ...], paths: set[str]) -> tuple[ProdDeltaDisposition, ...]:
    """Drop the P27, AFS-W7, RP11 to RP16 rows re-pinning a path of the batch (a later row would cover it)."""
    from tests.qualification.roadmap_replay_x._afs_w3_22_p27_prod_delta import AFS_W3_22_P27_PROD_DELTA_ROWS
    from tests.qualification.roadmap_replay_x._afs_w7_prod_delta import AFS_W7_PROD_DELTA_ROWS
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp11_prod_delta import (
        ECS_S2_01_RP11_PROD_DELTA_BATCHES,
        ECS_S2_01_RP11_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp12_prod_delta import (
        ECS_S2_01_RP12_PROD_DELTA_BATCHES,
        ECS_S2_01_RP12_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp13_prod_delta import (
        ECS_S2_01_RP13_PROD_DELTA_BATCHES,
        ECS_S2_01_RP13_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp14_prod_delta import (
        ECS_S2_01_RP14_PROD_DELTA_BATCHES,
        ECS_S2_01_RP14_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp15_prod_delta import (
        ECS_S2_01_RP15_PROD_DELTA_BATCHES,
        ECS_S2_01_RP15_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp16_prod_delta import (
        ECS_S2_01_RP16_PROD_DELTA_BATCHES,
        ECS_S2_01_RP16_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp17_prod_delta import (
        ECS_S2_01_RP17_PROD_DELTA_BATCHES,
        ECS_S2_01_RP17_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp18_prod_delta import (
        ECS_S2_01_RP18_PROD_DELTA_BATCHES,
        ECS_S2_01_RP18_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp19_prod_delta import (
        ECS_S2_01_RP19_PROD_DELTA_BATCHES,
        ECS_S2_01_RP19_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp20_prod_delta import (
        ECS_S2_01_RP20_PROD_DELTA_BATCHES,
        ECS_S2_01_RP20_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp21_prod_delta import (
        ECS_S2_01_RP21_PROD_DELTA_BATCHES,
        ECS_S2_01_RP21_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp22_prod_delta import (
        ECS_S2_01_RP22_PROD_DELTA_BATCHES,
        ECS_S2_01_RP22_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp23_prod_delta import (
        ECS_S2_01_RP23_PROD_DELTA_BATCHES,
        ECS_S2_01_RP23_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp24_merge_prod_delta import (
        ECS_S2_01_RP24_MERGE_PROD_DELTA_BATCHES,
        ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp24_prod_delta import (
        ECS_S2_01_RP24_PROD_DELTA_BATCHES,
        ECS_S2_01_RP24_QUALIFICATION_HEAD,
    )

    p27_keys = {
        (head, path) for head, path, _, _ in (*AFS_W3_22_P27_PROD_DELTA_ROWS, *AFS_W7_PROD_DELTA_ROWS) if path in paths
    }
    rp11_keys = {(ECS_S2_01_RP11_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP11_PROD_DELTA_BATCHES if p in paths}
    rp12_keys = {(ECS_S2_01_RP12_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP12_PROD_DELTA_BATCHES if p in paths}
    rp13_keys = {(ECS_S2_01_RP13_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP13_PROD_DELTA_BATCHES if p in paths}
    rp14_keys = {(ECS_S2_01_RP14_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP14_PROD_DELTA_BATCHES if p in paths}
    rp15_keys = {(ECS_S2_01_RP15_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP15_PROD_DELTA_BATCHES if p in paths}
    rp16_keys = {(ECS_S2_01_RP16_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP16_PROD_DELTA_BATCHES if p in paths}
    rp17_keys = {(ECS_S2_01_RP17_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP17_PROD_DELTA_BATCHES if p in paths}
    rp18_keys = {(ECS_S2_01_RP18_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP18_PROD_DELTA_BATCHES if p in paths}
    rp19_keys = {(ECS_S2_01_RP19_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP19_PROD_DELTA_BATCHES if p in paths}
    later_keys = p27_keys | rp11_keys | rp12_keys | rp13_keys | rp14_keys | rp15_keys | rp16_keys | rp17_keys
    rp20_keys = {(ECS_S2_01_RP20_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP20_PROD_DELTA_BATCHES if p in paths}
    rp21_keys = {(ECS_S2_01_RP21_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP21_PROD_DELTA_BATCHES if p in paths}
    rp22_keys = {(ECS_S2_01_RP22_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP22_PROD_DELTA_BATCHES if p in paths}
    rp23_keys = {(ECS_S2_01_RP23_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP23_PROD_DELTA_BATCHES if p in paths}
    rp24_keys = {(ECS_S2_01_RP24_QUALIFICATION_HEAD, p) for p, _, _ in ECS_S2_01_RP24_PROD_DELTA_BATCHES if p in paths}
    later_keys |= rp18_keys | rp19_keys | rp20_keys | rp21_keys | rp22_keys | rp23_keys | rp24_keys
    later_keys |= {
        (ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD, p)
        for p, _, _ in ECS_S2_01_RP24_MERGE_PROD_DELTA_BATCHES
        if p in paths
    }
    return tuple(r for r in rows if (r.qualification_head_sha, r.path) not in later_keys)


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
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp5_prod_delta import (
        ECS_S2_01_RP5_PROD_DELTA_BATCHES,
        ECS_S2_01_RP5_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import ECS_S2_01_RP6_QUALIFICATION_HEAD
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp5_paths = {path for path, _, _ in ECS_S2_01_RP5_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP5_PROD_DELTA_BATCHES) == len(rp5_paths) == 5
    # RP6 re-rowed a path of RP5 whose latest change came after the RP5 head; dropping RP5 must drop that row too.
    rows = tuple(
        r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
        if r.qualification_head_sha != ECS_S2_01_RP5_QUALIFICATION_HEAD
        and not (r.qualification_head_sha == ECS_S2_01_RP6_QUALIFICATION_HEAD and r.path in rp5_paths)
    )
    rows = _without_p27_rows_for(rows, rp5_paths)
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


def test_real_ledger_without_the_rp6_rows_is_red_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository (RP6): dropping the RP6 rows brings back exactly the paths they cover.

    Every RP6 path was stale (an older row exists with a head before the latest change) or unrowed (no row) at the
    RP6 base; none of them is covered by an older row any more, so the gate reports each of them and nothing else.
    """
    from tests.qualification.roadmap_replay_x._afs_w2_08_p53_prod_delta import AFS_W2_08_P53_PROD_DELTA_ROWS
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import (
        ECS_S2_01_RP6_PROD_DELTA_BATCHES,
        ECS_S2_01_RP6_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp7_prod_delta import (
        ECS_S2_01_RP7_PROD_DELTA_BATCHES,
        ECS_S2_01_RP7_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp6_paths = {path for path, _, _ in ECS_S2_01_RP6_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP6_PROD_DELTA_BATCHES) == len(rp6_paths) == 145
    rp7_paths = {path for path, _, _ in ECS_S2_01_RP7_PROD_DELTA_BATCHES}
    # The P53 rows re-pin paths changed after the RP6 base; they are dropped too (the pending set is then the
    # RP6 paths, the P53 paths and the pending path).
    p53_keys = {(head, path) for head, path, _, _ in AFS_W2_08_P53_PROD_DELTA_ROWS}
    p53_paths = {path for _, path in p53_keys}
    # The RP7 rows re-pin paths changed after the P53 rows; they are dropped as well.
    rows = tuple(
        r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
        if r.qualification_head_sha not in {ECS_S2_01_RP6_QUALIFICATION_HEAD, ECS_S2_01_RP7_QUALIFICATION_HEAD}
        and (r.qualification_head_sha, r.path) not in p53_keys
    )
    rows = _without_p27_rows_for(rows, rp6_paths | p53_paths | rp7_paths)
    latest = fresh.latest_change_commits(repo_root)
    stale = frozenset(v.split(":", 1)[1] for v in fresh.row_head_freshness_violations(repo_root, rows, latest))
    unrowed = frozenset(fresh.rows_missing_for_changed_paths(repo_root, rows, latest))
    # the P53, RP7 and pending paths stay red as well (older rows, or for the renamed old name no row)
    expected = rp6_paths | p53_paths | rp7_paths | _PENDING_PATHS
    assert stale | unrowed == expected, sorted((stale | unrowed) ^ expected)
    assert not stale & unrowed
    assert (len(stale), len(unrowed)) == (59, 156)


def test_real_ledger_with_a_stale_rp6_head_is_red() -> None:
    """Seeded negative: an RP6 row whose head predates the latest change of its path is reported as stale."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import ECS_S2_01_RP6_QUALIFICATION_HEAD
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    older = "01ba0eda4c89f77166d63f49c862324d357a9fbc"
    victim = "applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py"
    rows = tuple(
        ProdDeltaDisposition(
            path=r.path,
            disposition=r.disposition,
            regression_evidence=r.regression_evidence,
            qualification_head_sha=older if r.path == victim else r.qualification_head_sha,
        )
        if r.qualification_head_sha == ECS_S2_01_RP6_QUALIFICATION_HEAD
        else r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
    )
    latest = fresh.latest_change_commits(repo_root)
    found = fresh.row_head_freshness_violations(repo_root, rows, latest)
    assert tuple(v for v in found if v not in KNOWN_PENDING_RP4_VIOLATIONS) == (f"stale_row_head:{victim}",)


def test_real_ledger_without_the_rp7_rows_is_red_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository (RP7): dropping the RP7 rows brings back exactly the 12 paths they
    cover (10 stale row heads, 2 unrowed paths) on top of the pending paths, and nothing else."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp7_prod_delta import (
        ECS_S2_01_RP7_PROD_DELTA_BATCHES,
        ECS_S2_01_RP7_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp7_paths = {path for path, _, _ in ECS_S2_01_RP7_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP7_PROD_DELTA_BATCHES) == len(rp7_paths) == 12
    rows = tuple(
        r for r in REPLAY_X_L2_SCOPED_PROD_DELTA if r.qualification_head_sha != ECS_S2_01_RP7_QUALIFICATION_HEAD
    )
    rows = _without_p27_rows_for(rows, rp7_paths)
    latest = fresh.latest_change_commits(repo_root)
    stale = frozenset(v.split(":", 1)[1] for v in fresh.row_head_freshness_violations(repo_root, rows, latest))
    unrowed = frozenset(fresh.rows_missing_for_changed_paths(repo_root, rows, latest))
    expected = rp7_paths | _PENDING_PATHS
    assert stale | unrowed == expected, sorted((stale | unrowed) ^ expected)
    assert not stale & unrowed
    assert (len(stale), len(unrowed)) == (10, 4)


def test_real_ledger_with_a_stale_rp7_head_is_red() -> None:
    """Seeded negative: an RP7 row whose head predates the latest change of its path is reported as stale."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp7_prod_delta import ECS_S2_01_RP7_QUALIFICATION_HEAD
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    older = "01ba0eda4c89f77166d63f49c862324d357a9fbc"
    victim = "intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py"  # RP7 row; later rows dropped below
    rows = tuple(
        ProdDeltaDisposition(
            path=r.path,
            disposition=r.disposition,
            regression_evidence=r.regression_evidence,
            qualification_head_sha=older if r.path == victim else r.qualification_head_sha,
        )
        if r.qualification_head_sha == ECS_S2_01_RP7_QUALIFICATION_HEAD
        else r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
    )
    rows = _without_p27_rows_for(rows, {victim})
    latest = fresh.latest_change_commits(repo_root)
    found = fresh.row_head_freshness_violations(repo_root, rows, latest)
    assert tuple(v for v in found if v not in KNOWN_PENDING_RP4_VIOLATIONS) == (f"stale_row_head:{victim}",)


def test_real_ledger_without_the_settled_debt03_later_rows_is_stale_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository: the older settlement rows do not cover the DEBT03 change."""
    from tests.qualification.roadmap_replay_x._afs_w7_05_p233_prod_delta import (
        AFS_W7_SETTLED_DEBT03_HEAD,
        AFS_W7_SETTLED_DEBT03_PATHS,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rows = tuple(
        r
        for r in REPLAY_X_L2_SCOPED_PROD_DELTA
        if not (r.path in AFS_W7_SETTLED_DEBT03_PATHS and r.qualification_head_sha == AFS_W7_SETTLED_DEBT03_HEAD)
    )
    assert len(REPLAY_X_L2_SCOPED_PROD_DELTA) - len(rows) == len(AFS_W7_SETTLED_DEBT03_PATHS) == 2
    latest = fresh.latest_change_commits(repo_root)
    found = frozenset(fresh.row_head_freshness_violations(repo_root, rows, latest)) - KNOWN_PENDING_RP4_VIOLATIONS
    assert found == {f"stale_row_head:{path}" for path in AFS_W7_SETTLED_DEBT03_PATHS}
