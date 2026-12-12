# © Artur Czarnecki. All rights reserved.

"""T-IGX-077-C: directory prefix alone is not canonical resume."""

from __future__ import annotations

import pytest
from tests.qualification.trace_x._trace_x_p6_discovery import discover_restart_resume_path_keys
from tests.qualification.trace_x._trace_x_p6_restart_resume_classification import (
    classify_restart_resume_path,
)
from tests.qualification.trace_x._trace_x_p6_types import RestartResumePathClass

pytestmark = [pytest.mark.qualification]

_INVENTORIED = frozenset(path for path, _ in discover_restart_resume_path_keys())
_EXECUTION_INVENTORY_EXAMPLE = "intergrax/runtime/execution/boundary.py"
_READ_CONTRACT = "intergrax/contracts/execution_continuation_read.py"


def test_txp6_directory_prefix_requires_inventory_for_canonical_resume() -> None:
    """Uninventoried paths under a resume directory prefix are G_UNCLEAR; inventoried paths stay A."""
    assert (
        classify_restart_resume_path(
            "intergrax/runtime/execution/__not_in_inventory__.py",
        )
        is RestartResumePathClass.G_UNCLEAR
    )
    assert _EXECUTION_INVENTORY_EXAMPLE in _INVENTORIED
    assert classify_restart_resume_path(_EXECUTION_INVENTORY_EXAMPLE) is RestartResumePathClass.A_CANONICAL_RESUME


def test_txp6_filename_family_prefix_requires_inventory_for_canonical_resume() -> None:
    """ECS-S5-21 A2-049 residual: a no-slash prefix must not classify a new file as canonical resume."""
    assert (
        classify_restart_resume_path(
            "intergrax/contracts/execution_continuation_probe_not_in_inventory.py",
        )
        is RestartResumePathClass.G_UNCLEAR
    )
    for path in sorted(_INVENTORIED):
        if path.startswith("intergrax/contracts/execution_continuation") and path != _READ_CONTRACT:
            assert classify_restart_resume_path(path) is RestartResumePathClass.A_CANONICAL_RESUME
    assert _READ_CONTRACT in _INVENTORIED
    assert classify_restart_resume_path(_READ_CONTRACT) is RestartResumePathClass.D_SANCTIONED_NON_RESUMABLE


def test_txp6_lkw_source_scope_guard_is_classified_file_by_file() -> None:
    """ECS-S5-24 A2-019: the LKW source scope guard forwards resume arguments; a sibling file stays unclassified."""
    guard = "applications/local_workspace_application/host/source_scope_authority.py"
    assert guard in _INVENTORIED
    assert classify_restart_resume_path(guard) is RestartResumePathClass.A_CANONICAL_RESUME
    assert (
        classify_restart_resume_path("applications/local_workspace_application/host/source_scope_other.py")
        is RestartResumePathClass.G_UNCLEAR
    )
