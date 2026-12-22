"""Shared scan: ``intergrax/`` names this scenario only in its obs/diag surface descriptor."""

from __future__ import annotations

from pathlib import Path

_SCENARIO_NAME = "enterprise_payment_uncertainty_recovery"

# Descriptor data required by test_obs_diag_x3_universal_spine_adoption.py; nothing branches on it.
EXPECTED_SCENARIO_NAME_HITS = [
    (
        "intergrax/applications/_shared/obs_diag_surface_qualification.py",
        f'surface_id="scenario:{_SCENARIO_NAME}",',
    )
]


def scenario_name_hits(repo_root: Path) -> list[tuple[str, str]]:
    """One ``(repo path, stripped line)`` per occurrence of the scenario name in ``intergrax/``."""
    return [
        (path.relative_to(repo_root).as_posix(), line.strip())
        for path in sorted((repo_root / "intergrax").rglob("*.py"))
        for line in path.read_text(encoding="utf-8").splitlines()
        for _ in range(line.count(_SCENARIO_NAME))
    ]
