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

# Violations the gate reports today at this revision: paths changed after the rows were measured (AFS-W3-23,
# PRs 1780 and 1781 and later PRs). Item ECS-X-PRODV-R5 closes the rest. The gate is exact: a new violation,
# or one repaired without removing its entry, turns the test red.
KNOWN_PENDING_RP4_VIOLATIONS: frozenset[str] = frozenset(
    {
        "stale_row_head:applications/governed_contractor_application/host/factory.py",
        "stale_row_head:applications/research_application/host/factory.py",
        "stale_row_head:intergrax/applications/_shared/environment_wiring.py",
        "stale_row_head:intergrax/applications/contracts/environment_profile/presets.py",
        "stale_row_head:intergrax/applications/contracts/environment_profile/sub_profiles.py",
        "stale_row_head:intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "stale_row_head:intergrax/runtime/nexus/agents/agent_engine.py",
        "stale_row_head:intergrax/runtime/nexus/execution/graph_executor.py",
        "stale_row_head:intergrax/runtime/nexus/nexus_loop.py",
        "stale_row_head:intergrax/runtime/nexus/posture_contract.py",
        "stale_row_head:intergrax/runtime/nexus/tools/invoker.py",
        "stale_row_head:intergrax/runtime/nexus/uaep/uaep_executor.py",
    }
)
KNOWN_PENDING_RP4_UNROWED_PATHS: frozenset[str] = frozenset(
    {
        "intergrax/applications/_shared/business_agent_deploy_wiring.py",
        "intergrax/applications/contracts/business_agent_deployment.py",
        "intergrax/applications/_shared/unconsumed_profile_value_admission.py",
        "applications/governed_contractor_application/.env.example",
        "applications/lab_application/host/main.py",
        "intergrax/applications/_shared/development_serving_guard.py",
        "intergrax/applications/harness/app.py",
        "intergrax/applications/_shared/unwired_queue_worker_refusal.py",
        "intergrax/runtime/adaptive/adaptation_executor.py",
        "intergrax/runtime/adaptive/promotion_authority.py",
        "intergrax/runtime/sandbox/unconfigured_manager.py",
        "intergrax/memory/contracts/trusted_experience.py",
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "intergrax/memory/trusted_experience_service.py",
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py",
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "intergrax/runtime/adaptive/profile_promotion.py",
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "intergrax/runtime/execution/child.py",
        "intergrax/runtime/execution/deadline_authority/projection.py",
        "intergrax/runtime/task/root_execution_port.py",
    }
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
