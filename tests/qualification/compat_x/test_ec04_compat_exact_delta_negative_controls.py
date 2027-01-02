# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: exact-set negative controls for OD-EC-02-02 COMPAT membership delta."""

from __future__ import annotations

import json
from pathlib import Path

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


def test_ec04_fixture_matches_ec03_exact_accepted_membership() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    expected_add, expected_remove = _ec03_accepted_sets()
    assert frozenset(accepted.added_paths) == (expected_add | _later_paths("added")) - _no_longer_matching_paths()
    assert frozenset(accepted.removed_paths) == expected_remove | _later_paths("removed")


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
