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

# Violations the gate reports today at this revision. Each entry carries its owner or reason. ECS-S2-01-RP5 rowed
# the paths it owns (the two EC03 paths, root_execution_port, search_controller, experiment_budget) and removed
# exactly those entries; every other entry (AFS-W2-08-P49, P50, P53, P57) stays pending and is not empty.
# The gate stays exact: any other violation, or a path changed without a row, is red.
KNOWN_PENDING_RP4_VIOLATIONS: frozenset[str] = frozenset(
    {
        # AFS-W3-22-P11: slack/teams/discord/telegram contribute conversation_channel to the owning row; the
        # catalog augment is sink-aware. Ledger row owned by AFS-W2-08-P53.
        "stale_row_head:intergrax/integrations/registry/catalog.py",
        # AFS-W2-08-P49: the durable security audit trail now takes the evidence port, not its governance projection.
        "stale_row_head:intergrax/applications/_shared/harness_host_runtime.py",
        # AFS-W2-03-P17 changed it (laboratory posture log line); its ledger row is owned by AFS-W2-08-P53.
        "stale_row_head:intergrax/runtime/nexus/nexus_loop.py",
        # AFS-W2-03-P16 changed it (laboratory posture log lines, EDER-F-0140/F-0141); its ledger row is owned by
        # AFS-W2-08-P53.
        "stale_row_head:intergrax/runtime/nexus/uaep/uaep_executor.py",
        # AFS-W2-08-P49 gave the strict LKW test composition a file-backed runtime document store; its ledger row is
        # owned by AFS-W2-08-P53.
        "stale_row_head:applications/local_workspace_application/tests/lkw_test_composition.py",
        # AFS-W2-08-P50 (EE-final D1a, D2, D6): rowed paths changed by this item; rows are owned elsewhere.
        "stale_row_head:intergrax/debug/app.py",
        "stale_row_head:intergrax/experiments/workflow.py",
        "stale_row_head:intergrax/lab/organization_worker.py",
        "stale_row_head:intergrax/runtime/execution/agent_runtime_context.py",
        "stale_row_head:intergrax/runtime/execution/runtime.py",
        # AFS-W2-08-P59 and paths changed on development since the last re-pin; rows owned by AFS-W2-08-P53.
        "stale_row_head:applications/local_workspace_application/model_runtime_proof/runner.py",
        "stale_row_head:applications/local_workspace_application/model_runtime_proof/runtime.py",
        "stale_row_head:applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        # AFS-W2-08-P59 and paths changed on development since the last re-pin; rows owned by AFS-W2-08-P53.
        "stale_row_head:intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        "stale_row_head:intergrax/memory/contracts/trusted_experience.py",
        "stale_row_head:intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "stale_row_head:intergrax/memory/trusted_experience_service.py",
        "stale_row_head:intergrax/runtime/adaptive/adaptation_executor.py",
        "stale_row_head:intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "stale_row_head:intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "stale_row_head:intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "stale_row_head:intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "stale_row_head:intergrax/runtime/execution/budget/aggregate_accounting.py",
        "stale_row_head:intergrax/runtime/execution/deadline_authority/projection.py",
        "stale_row_head:intergrax/runtime/nexus/execution/graph_executor.py",
        "stale_row_head:intergrax/runtime/nexus/posture_contract.py",
        "stale_row_head:intergrax/runtime/task/root_execution_port.py",
        # AFS-W2-08-P56: tool_profile_applied accessor; its ledger row is owned by AFS-W2-08-P53.
        "stale_row_head:intergrax/runtime/registry/agent_registry.py",
        # AFS-W2-03-P15: checkpoint stores declare survives_process_restart; its ledger row is owned by AFS-W2-08-P53.
        "stale_row_head:intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        "stale_row_head:intergrax/runtime/long_running/store.py",
    }
)
KNOWN_PENDING_RP4_UNROWED_PATHS: frozenset[str] = frozenset(
    {
        # AFS-W3-22-P11: provider package exports and conversation row contributions, no row (owner AFS-W2-08-P53).
        "intergrax/integrations/providers/collaboration_suite/google_workspace/__init__.py",
        "intergrax/integrations/providers/conversation_channel/_shared_row.py",
        "intergrax/integrations/providers/conversation_channel/discord/register.py",
        "intergrax/integrations/providers/conversation_channel/register_all.py",
        "intergrax/integrations/providers/conversation_channel/slack/register.py",
        "intergrax/integrations/providers/conversation_channel/teams/register.py",
        "intergrax/integrations/providers/conversation_channel/telegram/register.py",
        "intergrax/integrations/providers/notification_channel/telegram/__init__.py",
        "intergrax/integrations/registry/bootstrap_core.py",
        "intergrax/integrations/registry/bootstrap_extended.py",
        # AFS-W2-03-P22: test doubles repaired to the real contracts, no row (owner AFS-W2-08-P53).
        "applications/local_workspace_application/tests/host/test_deployment_operations.py",
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
        "applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md",
        # Format-only change forced by the pre-commit ruff format gate.
        "intergrax/runtime/background_execution/admission_wiring.py",
        "intergrax/distributed/providers/redis_idempotency_store.py",
        # AFS-W2-03-P15: injected-backend store durability derivation, no row (owner AFS-W2-08-P53).
        "intergrax/applications/_shared/integrations/persistence.py",
        "intergrax/runtime/execution/attempt_lifecycle/persistence.py",
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        "intergrax/runtime/execution/execution_terminal/persistence.py",
        "intergrax/runtime/execution/lineage/document_store_persistence.py",
        # Changed on development, no replay row yet (owner AFS-W2-08-P53).
        "intergrax/llm_adapters/base/usage_log.py",
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        "intergrax/runtime/execution/budget/execution_usage_records.py",
        "intergrax/runtime/execution/budget/owner_accounting_factory.py",
        "intergrax/runtime/execution/budget/price_table.py",
        "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
        "intergrax/runtime/execution/root_execution_production_composition.py",
        "intergrax/runtime/governance/contracts/stage_approval.py",
        "intergrax/runtime/governance/sqlite_stage_approval_store.py",
        # AFS-W3-22-P10: namespaced DocumentStore wrapper level with the contract; no row (owner AFS-W2-08-P53).
        "intergrax/runtime/vendor_knowledge/sync_runtime.py",
        # AFS-W3-22-P7 projection path clamps the registry by the pinned profiles; no row (owner AFS-W2-08-P53).
        "intergrax/applications/_shared/registry_projection.py",
        "intergrax/applications/_shared/registry_projection_descriptor.py",
        # AFS-W2-08-P56 per-tool grants: changed by this item, no row (owner AFS-W2-08-P53).
        "intergrax/applications/_shared/agent_runtime_governance_wiring.py",
        "intergrax/contracts/agent_runtime_governance.py",
        "intergrax/runtime/agent_governance/capability_resolver.py",
        "intergrax/runtime/registry/agent_registry_read_view.py",
        # AFS-W2-08-P57 bundle-less policy decision reconstruction (no replay row; owner AFS-W2-08-P53).
        "intergrax/contracts/execution_reconstruction_policy_provenance.py",
        "intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py",
        "intergrax/runtime/observability/reconstruction/policy_provenance_projection.py",
        # AFS-W2-08-P50: changed by this item, no row.
        "intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py",
        "intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py",
        "intergrax/runtime/execution/certified_internal_harness_governance_identity.py",
        "intergrax/runtime/execution/compensation_side_effect.py",
        "intergrax/runtime/execution/qualified_capability_execution_composition.py",
        # AFS-W2-08-P49 test-composition fixes (no replay row; ledger rows are settled by their owner).
        "applications/legal_application/tests/legal_ac3_projection.py",
        "applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py",
        "applications/local_workspace_application/tests/host/test_lkw_ingest_report_retention.py",
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
        "applications/local_workspace_application/tests/host/test_strict_host_protections.py",
        # AFS-W2-03-P12 (#1810) derived effective-profile store durability from the real backend; no replay row yet,
        # the ledger rows are owned by AFS-W2-08-P53.
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "intergrax/applications/_shared/profile_resolution/activation_store.py",
        "intergrax/applications/_shared/profile_resolution/persistence.py",
        "intergrax/applications/_shared/profile_resolution/wiring.py",
        "intergrax/integrations/contracts/document_store_process_durability.py",
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        "intergrax/integrations/providers/document_store/mongodb/adapter.py",
        # AFS-W3-22-P9 graph slot enforcement operation id and legacy bare-id handling: changed by this item, no
        # replay row yet (owner AFS-W2-08-P53).
        "intergrax/contracts/orchestration_consequential_effect_reliability.py",
        "intergrax/contracts/orchestration_graph_slot_mse_operation.py",
        "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py",
        "intergrax/runtime/human/governed_continuation_grant.py",
        "intergrax/runtime/nexus/orchestration/governed_consequential_operation.py",
        "intergrax/runtime/nexus/orchestration/orchestration_graph_meaningful_side_effect.py",
        "intergrax/runtime/policy/mse_hitl_effect_gate.py",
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


def test_real_ledger_without_the_rp5_rows_is_red_for_exactly_their_paths() -> None:
    """Seeded negative on the real repository: dropping the RP5 rows brings back exactly the 5 paths they cover
    (on top of the pending paths of other owners), 4 as stale row heads (an older row exists: the two EC03 paths,
    search_controller, root_execution_port) and 1 as unrowed path (experiment_budget). Every other path is covered by a
    P46 row or owned by another item, so RP5 does not row it a second time."""
    from tests.qualification.roadmap_replay_x._ecs_s2_01_rp5_prod_delta import (
        ECS_S2_01_RP5_PROD_DELTA_BATCHES,
        ECS_S2_01_RP5_QUALIFICATION_HEAD,
    )
    from tests.qualification.roadmap_replay_x._prod_delta_disposition import REPLAY_X_L2_SCOPED_PROD_DELTA

    repo_root = Path(__file__).resolve().parents[3]
    rp5_paths = {path for path, _, _ in ECS_S2_01_RP5_PROD_DELTA_BATCHES}
    assert len(ECS_S2_01_RP5_PROD_DELTA_BATCHES) == len(rp5_paths) == 5
    rows = tuple(
        r for r in REPLAY_X_L2_SCOPED_PROD_DELTA if r.qualification_head_sha != ECS_S2_01_RP5_QUALIFICATION_HEAD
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
