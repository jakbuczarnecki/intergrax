# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: exact-set negative controls for OD-EC-02-02 COMPAT membership delta."""

from __future__ import annotations

import json
from pathlib import Path

from tests.qualification.compat_x._compat_x_deprecation_r5_shim_reconciliation import (
    load_replay_x_accepted_shim_delta,
    shim_delta_accepted_r5_gate_violations,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EQO = "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure"
_EC03_COMPAT_EXACT_DELTA = _REPO_ROOT / _EQO / "runs/ec_acceleration_03_4dc76c0e/COMPAT_EXACT_DELTA.json"


def _ec03_accepted_sets() -> tuple[frozenset[str], frozenset[str]]:
    payload = json.loads(_EC03_COMPAT_EXACT_DELTA.read_text(encoding="utf-8"))
    return frozenset(payload["actual_added"]), frozenset(payload["actual_removed"])


# Membership added to the frozen EC03 record by the T-IGX-236-A re-pin (2d599ce3f).
_T_IGX_236_A_ADDED: frozenset[str] = frozenset(
    {
        "intergrax/runtime/events/tool_event_summary.py",
        "intergrax/runtime/events/transport_read.py",
    }
)
_T_IGX_236_A_REMOVED: frozenset[str] = frozenset({"intergrax/runtime/events/trace_bridge.py"})

# Membership added by the AFS-W3-22 KR-15 re-pin (2c3c6b23f): five heuristic hits, not compatibility shims.
_AFS_W3_22_KR15_ADDED: frozenset[str] = frozenset(
    {
        "intergrax/applications/_shared/hosted_asgi_serving.py",
        "intergrax/applications/_shared/queue_active_work.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py",
        "intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py",
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
    }
)

# Membership added by the AFS-W3G-09 re-pin (06db0425a): two heuristic hits on moved modules, not shims.
_AFS_W3G_09_ADDED: frozenset[str] = frozenset(
    {
        "intergrax/applications/harness/app.py",
        "intergrax/applications/harness/yaml_loader.py",
    }
)


def test_ec04_fixture_matches_ec03_exact_accepted_membership() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    expected_add, expected_remove = _ec03_accepted_sets()
    assert (
        frozenset(accepted.added_paths) == expected_add | _T_IGX_236_A_ADDED | _AFS_W3_22_KR15_ADDED | _AFS_W3G_09_ADDED
    )
    assert frozenset(accepted.removed_paths) == expected_remove | _T_IGX_236_A_REMOVED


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
