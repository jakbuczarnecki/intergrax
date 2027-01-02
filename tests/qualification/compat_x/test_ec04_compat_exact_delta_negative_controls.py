# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: exact-set negative controls for OD-EC-02-02 COMPAT membership delta."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from tests.qualification.compat_x._compat_x_deprecation_r5_shim_reconciliation import (
    current_compat_shim_paths,
    load_frozen_historical_shim_baseline,
    load_replay_x_accepted_shim_delta,
    shim_delta_accepted_r5_gate_violations,
    shim_reconciliation_gate_violations,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EQO = "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure"
_EC03_COMPAT_EXACT_DELTA = _REPO_ROOT / _EQO / "runs/ec_acceleration_03_4dc76c0e/COMPAT_EXACT_DELTA.json"


def _ec03_accepted_sets() -> tuple[frozenset[str], frozenset[str]]:
    payload = json.loads(_EC03_COMPAT_EXACT_DELTA.read_text(encoding="utf-8"))
    return frozenset(payload["actual_added"]), frozenset(payload["actual_removed"])


_CAMPAIGN = "docs/project/maintainers/qualification/enterprise_campaign"
_ECS_S2_01_RECORD = _REPO_ROOT / _CAMPAIGN / "ECS-S2-01/COMPAT_EXACT_DELTA.json"


def _ecs_s2_01_record() -> dict:
    return json.loads(_ECS_S2_01_RECORD.read_text(encoding="utf-8"))


# Reviewed later members (ECS-S2-01 Acceptance), by name, so that a joint edit of fixture and record fails.
# With the three added and one removed R10 members, less the one that no longer matches, they make 37 added and two
# removed.
_REVIEWED_LATER_ADDED = frozenset(
    {
        "intergrax/runtime/events/tool_event_summary.py",
        "intergrax/runtime/events/transport_read.py",
        "intergrax/applications/_shared/hosted_asgi_serving.py",
        "intergrax/applications/_shared/queue_active_work.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py",
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        "intergrax/applications/harness/app.py",
        "intergrax/applications/harness/yaml_loader.py",
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py",
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "intergrax/runtime/execution/budget/execution_usage_records.py",
        "intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py",
        "intergrax/runtime/task/root_execution_port.py",
        "intergrax/runtime/adaptive/agent_design_search/search_evaluator.py",
        "intergrax/runtime/execution/budget/call_bound.py",
        "intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py",
        "intergrax/tools/core/run_tenant_handler.py",
        "intergrax/integrations/contracts/document_parser.py",
        "intergrax/tools/providers/rag/run_tenant.py",
        "intergrax/tools/providers/database/handlers.py",
        "intergrax/tools/providers/document/handlers.py",
        "intergrax/tools/providers/graph/handlers.py",
        "intergrax/tools/providers/records/handlers.py",
        "intergrax/applications/_shared/host_tenant_refusal.py",
        # AHS-W7-02: accepted by the Operator by name on 2026-12-31.
        "intergrax/runtime/adaptive/agent_design_search/promotion_composition.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_shadow.py",
        "intergrax/runtime/adaptive/agent_design_search/trials.py",
        "intergrax/runtime/adaptive/agent_design_search/w2_settings.py",
    }
)
# Reviewed later members that no longer match the heuristic (AHS-W7-02, same Operator acceptance), by name.
_REVIEWED_NO_LONGER_MATCHING = frozenset(
    {
        "intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py",
    }
)
_REVIEWED_LATER_REMOVED = frozenset(
    {
        "intergrax/runtime/events/trace_bridge.py",
    }
)


def _later_paths(side: str) -> frozenset[str]:
    return frozenset(entry["path"] for repin in _ecs_s2_01_record()["later_membership"] for entry in repin[side])


def _no_longer_matching_paths() -> frozenset[str]:
    return frozenset(
        entry["path"]
        for repin in _ecs_s2_01_record()["later_membership"]
        for entry in repin.get("no_longer_matching", ())
    )


def test_ecs_s2_01_record_r10_membership_is_exactly_three_added_one_removed() -> None:
    r10 = _ecs_s2_01_record()["r10_membership"]
    basis = json.loads(_EC03_COMPAT_EXACT_DELTA.read_text(encoding="utf-8"))
    assert len(r10["added"]) == 3
    assert len(r10["removed"]) == 1
    assert r10["added"] == basis["unexpected_added"]
    assert r10["removed"] == basis["unexpected_removed"]


def _assert_reviewed_membership(added: frozenset[str], removed: frozenset[str]) -> None:
    """``added`` and ``removed`` are the fixture sides; the record is read through ``_later_paths``."""
    expected_add, expected_remove = _ec03_accepted_sets()
    assert _later_paths("added") == _REVIEWED_LATER_ADDED
    assert _later_paths("removed") == _REVIEWED_LATER_REMOVED
    assert _no_longer_matching_paths() == _REVIEWED_NO_LONGER_MATCHING
    assert added == (expected_add | _REVIEWED_LATER_ADDED) - _REVIEWED_NO_LONGER_MATCHING
    assert removed == expected_remove | _REVIEWED_LATER_REMOVED


def test_ec04_fixture_matches_ec03_exact_accepted_membership() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    r10 = _ecs_s2_01_record()["r10_membership"]
    assert len(r10["added"]) + len(_REVIEWED_LATER_ADDED - _REVIEWED_NO_LONGER_MATCHING) == 37
    assert len(r10["removed"]) + len(_REVIEWED_LATER_REMOVED) == 2
    _assert_reviewed_membership(frozenset(accepted.added_paths), frozenset(accepted.removed_paths))


def test_ec04_joint_edit_of_fixture_and_record_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    accepted = load_replay_x_accepted_shim_delta()
    seeded = "intergrax/ec04_jointly_added_compat_shim.py"
    record = _ecs_s2_01_record()
    record["later_membership"][0]["added"].append({"path": seeded})
    monkeypatch.setattr(sys.modules[__name__], "_ecs_s2_01_record", lambda: record)

    with pytest.raises(AssertionError):
        _assert_reviewed_membership(frozenset(accepted.added_paths) | {seeded}, frozenset(accepted.removed_paths))


def test_ecs_s2_01_no_longer_matching_paths_were_added_earlier_and_are_absent_now() -> None:
    current = current_compat_shim_paths()
    added_earlier: set[str] = set()
    for repin in _ecs_s2_01_record()["later_membership"]:
        for entry in repin.get("no_longer_matching", ()):
            assert entry["path"] in added_earlier
            assert entry["path"] not in current
        added_earlier.update(entry["path"] for entry in repin["added"])


def test_ec04_shim_delta_gate_accepts_exact_recorded_delta() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    assert (
        shim_delta_accepted_r5_gate_violations(
            added_paths=accepted.added_paths, removed_paths=accepted.removed_paths, accepted=accepted
        )
        == ()
    )


def test_ec04_unexpected_added_path_fails_shim_delta_gate() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    violations = shim_delta_accepted_r5_gate_violations(
        added_paths=(*accepted.added_paths, "intergrax/ec04_unexpected_compat_shim.py"),
        removed_paths=accepted.removed_paths,
        accepted=accepted,
    )
    assert any("unexpected added shim paths" in v for v in violations)


def test_ec04_missing_accepted_added_path_fails_shim_delta_gate() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    missing = accepted.added_paths[0]
    violations = shim_delta_accepted_r5_gate_violations(
        added_paths=tuple(p for p in accepted.added_paths if p != missing),
        removed_paths=accepted.removed_paths,
        accepted=accepted,
    )
    assert any("mismatch" in v or "unexpected" in v for v in violations)


def test_ec04_balanced_substitution_fails_shim_delta_gate() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    missing = accepted.added_paths[0]
    swapped = tuple(p for p in accepted.added_paths if p != missing) + ("intergrax/ec04_substituted_compat_shim.py",)
    assert len(swapped) == len(accepted.added_paths)
    violations = shim_delta_accepted_r5_gate_violations(
        added_paths=swapped, removed_paths=accepted.removed_paths, accepted=accepted
    )
    assert any("unexpected added shim paths" in v for v in violations)


def test_ec04_unauthorized_removal_fails_shim_delta_gate() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    violations = shim_delta_accepted_r5_gate_violations(
        added_paths=accepted.added_paths,
        removed_paths=accepted.removed_paths + ("intergrax/ec04_unauthorized_removed.py",),
        accepted=accepted,
    )
    assert violations


def test_ec04_missing_expected_removal_fails_shim_delta_gate() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    dropped = accepted.removed_paths[0]
    violations = shim_delta_accepted_r5_gate_violations(
        added_paths=accepted.added_paths,
        removed_paths=tuple(p for p in accepted.removed_paths if p != dropped),
        accepted=accepted,
    )
    assert violations


def _retained_historical_path() -> str:
    return min(load_frozen_historical_shim_baseline().paths & current_compat_shim_paths())


def test_ecs_s2_01_gate_passes_on_the_unseeded_tree() -> None:
    assert shim_reconciliation_gate_violations() == ()


def test_ecs_s2_01_seeded_extra_path_fails_the_gate() -> None:
    extra = "intergrax/ecs_s2_01_extra_compat_shim.py"
    violations = shim_reconciliation_gate_violations(current_paths=current_compat_shim_paths() | {extra})
    assert any("unexpected added shim paths" in v and extra in v for v in violations)


def test_ecs_s2_01_seeded_hidden_removal_fails_the_gate() -> None:
    hidden = _retained_historical_path()
    violations = shim_reconciliation_gate_violations(current_paths=current_compat_shim_paths() - {hidden})
    assert any("removed historical shim paths" in v and hidden in v for v in violations)


def test_ecs_s2_01_seeded_balanced_substitution_fails_the_gate() -> None:
    hidden = _retained_historical_path()
    extra = "intergrax/ecs_s2_01_substituted_compat_shim.py"
    current = current_compat_shim_paths()
    seeded = (current - {hidden}) | {extra}
    assert len(seeded) == len(current)
    violations = shim_reconciliation_gate_violations(current_paths=seeded)
    assert any("removed historical shim paths" in v and hidden in v for v in violations)
    assert any("unexpected added shim paths" in v and extra in v for v in violations)
