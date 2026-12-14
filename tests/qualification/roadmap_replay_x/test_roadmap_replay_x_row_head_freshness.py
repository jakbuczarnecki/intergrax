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

# ECS-S2-01-RP6 rowed every path that was pending here at its fixed base 20d1d3815909, including the paths of other
# campaigns. The pending sets below hold only the paths that changed on development AFTER that base (PRs 1915,
# 1920-1922, 1925-1927; the causing PR is in the comment of each entry). Owner of all of them: ECS-S2-01-RP7.
# Derived from the gate functions at the merged HEAD, not copied.
KNOWN_PENDING_RP4_VIOLATIONS: frozenset[str] = frozenset(
    {
        "stale_row_head:intergrax/distributed/providers/redis_idempotency_store.py",  # #1927
        "stale_row_head:intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",  # #1921
        "stale_row_head:intergrax/runtime/execution/budget/step_usage.py",  # ECS-S5-42-P27
        "stale_row_head:intergrax/runtime/nexus/engine/runtime_state.py",  # ECS-S5-42-P27
        "stale_row_head:intergrax/runtime/nexus/uaep/uaep_executor.py",  # ECS-S5-42-P27
        "stale_row_head:intergrax/integrations/registry/catalog.py",  # #1915
        "stale_row_head:intergrax/integrations/providers/relational_store/postgresql/adapter.py",  # ECS-S5-42-P28
        "stale_row_head:intergrax/memory/stores/sqlite_experience_consent_registry.py",  # ECS-S2-01-F2
        "stale_row_head:intergrax/memory/stores/sqlite_trusted_experience_store.py",  # ECS-S2-01-F2
        "stale_row_head:intergrax/queueing/providers/document_store/colocated_worker.py",  # #1921
        "stale_row_head:intergrax/runtime/governance/sqlite_stage_approval_store.py",  # ECS-S5-42-P29
        "stale_row_head:intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",  # ECS-S5-42-P29
        "stale_row_head:intergrax/runtime/execution/budget/aggregate_accounting.py",  # #1922
        "stale_row_head:intergrax/runtime/execution/budget/ledger.py",  # #1926
        "stale_row_head:intergrax/runtime/execution/delegated_execution/correlation_persistence.py",  # ECS-S5-42-P28
        "stale_row_head:intergrax/runtime/nexus/tools/invoker.py",  # #1927
        "stale_row_head:intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",  # #1920
        "stale_row_head:intergrax/runtime/tools/sqlite_idempotency_store.py",  # #1927
        "stale_row_head:intergrax/agents/persistence/checkpoint_store.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/agents/persistence/compensation_queue_store.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/applications/_shared/queue_worker_wiring.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/experiments/store.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",  # ECS-S5-42-P31
        "stale_row_head:intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py",  # ECS-S5-42-P31
    }
)
KNOWN_PENDING_RP4_UNROWED_PATHS: frozenset[str] = frozenset(
    {
        "intergrax/agents/persistence/compensation_queue_worker.py",  # #1927
        "intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py",  # #1925
        "intergrax/integrations/providers/collaboration_suite/google_workspace/__init__.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/_shared_row.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/discord/register.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/register_all.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/slack/register.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/teams/register.py",  # #1915
        "intergrax/integrations/providers/conversation_channel/telegram/register.py",  # #1915
        "intergrax/integrations/providers/notification_channel/telegram/__init__.py",  # #1915
        "intergrax/integrations/registry/bootstrap_core.py",  # #1915
        "intergrax/integrations/registry/bootstrap_extended.py",  # #1915
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",  # #1925
        "intergrax/runtime/execution/budget/consumption.py",  # ECS-S5-42-P27
        "intergrax/runtime/execution/budget/persistence.py",  # #1926
        "intergrax/runtime/policy/runtime_policy_engine.py",  # ECS-S5-42-P29
        "intergrax/skills/registry/bootstrap.py",  # ECS-S5-42-P29
        "intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py",  # ECS-S5-42-P28
        "intergrax/runtime/tools/in_memory_idempotency_store.py",  # ECS-S5-42-P28
        "intergrax/tools/marketplace_qualified_capability_binding_provider.py",  # #1925
        "intergrax/tools/marketplace_qualified_capability_qualification_provider.py",  # #1925
        "intergrax/tools/marketplace_qualified_tool_execution_intent_preparation.py",  # #1925
        "intergrax/tools/marketplace_qualified_tool_stage_context_resolver.py",  # #1925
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
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import (
        ECS_S2_01_RP6_PROD_DELTA_BATCHES,
        ECS_S2_01_RP6_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp6_paths = {path for path, _, _ in ECS_S2_01_RP6_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP6_PROD_DELTA_BATCHES) == len(rp6_paths) == 145
    rows = tuple(
        r for r in REPLAY_X_L2_SCOPED_PROD_DELTA if r.qualification_head_sha != ECS_S2_01_RP6_QUALIFICATION_HEAD
    )
    latest = fresh.latest_change_commits(repo_root)
    stale = frozenset(v.split(":", 1)[1] for v in fresh.row_head_freshness_violations(repo_root, rows, latest))
    unrowed = frozenset(fresh.rows_missing_for_changed_paths(repo_root, rows, latest))
    # the RP7 pending paths stay red as well (their RP6 rows are older than the later change)
    assert stale | unrowed == rp6_paths | _PENDING_PATHS, sorted((stale | unrowed) ^ (rp6_paths | _PENDING_PATHS))
    assert not stale & unrowed
    assert (len(stale), len(unrowed)) == (53, 122)


def test_real_ledger_with_a_stale_rp6_head_is_red() -> None:
    """Seeded negative: an RP6 row whose head predates the latest change of its path is reported as stale."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import ECS_S2_01_RP6_QUALIFICATION_HEAD
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    older = "01ba0eda4c89f77166d63f49c862324d357a9fbc"
    victim = "intergrax/runtime/execution/budget/step_usage.py"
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
