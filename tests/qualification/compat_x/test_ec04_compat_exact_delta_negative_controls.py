# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: exact-set negative controls for OD-EC-02-02 COMPAT membership delta."""

from __future__ import annotations

from tests.qualification.compat_x._compat_x_deprecation_r5_shim_reconciliation import (
    load_replay_x_accepted_shim_delta,
)

_OD_EC04_ADDITIONS = frozenset(
    {
        "intergrax/applications/_shared/host_orchestration_backend_spec_builder.py",
        "intergrax/applications/_shared/host_orchestration_environment_resolution.py",
        "intergrax/contracts/host_orchestration_environment.py",
    }
)
_OD_EC04_REMOVAL = "intergrax/contracts/host_profile_slices.py"
_PRESERVED_REMOVAL = "intergrax/runtime/execution/inference_composition.py"


def test_ec04_accepted_shim_delta_includes_operator_exact_additions() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    added = frozenset(accepted.added_paths)
    assert _OD_EC04_ADDITIONS <= added


def test_ec04_accepted_shim_delta_includes_host_profile_slices_removal() -> None:
    accepted = load_replay_x_accepted_shim_delta()
    removed = frozenset(accepted.removed_paths)
    assert _OD_EC04_REMOVAL in removed
    assert _PRESERVED_REMOVAL in removed
