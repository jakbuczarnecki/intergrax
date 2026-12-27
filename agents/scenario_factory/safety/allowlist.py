# © Artur Czarnecki. All rights reserved.

"""Explicit, reasoned and narrow exceptions of the SAST and dependency gates."""

from __future__ import annotations

from typing import Annotated

from pydantic import StringConstraints

from ..contracts import ArrayOf, SfxContractModel

Reason = Annotated[str, StringConstraints(min_length=20)]
Exact = Annotated[str, StringConstraints(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")]


class SastAllowance(SfxContractModel):
    """One rule in the files that fully match ``path_pattern``."""

    rule_id: Exact
    path_pattern: str
    reason: Reason


class DependencyAllowance(SfxContractModel):
    """``version=None`` means the version locked by the platform environment."""

    distribution: Exact
    version: Exact | None
    import_names: ArrayOf[str]
    reason: Reason


class VulnerabilityAllowance(SfxContractModel):
    vulnerability_id: Exact
    distribution: Exact
    version: Exact
    reason: Reason


class SafetyAllowlist(SfxContractModel):
    sast: ArrayOf[SastAllowance] = ()
    dependencies: ArrayOf[DependencyAllowance] = ()
    vulnerabilities: ArrayOf[VulnerabilityAllowance] = ()


def _platform(distribution: str, import_name: str, used_by: str) -> DependencyAllowance:
    return DependencyAllowance(
        distribution=distribution,
        version=None,
        import_names=(import_name,),
        reason=f"imported by the platform scaffold {used_by}; locked by the platform",
    )


SCAFFOLD_ALLOWLIST = SafetyAllowlist(
    sast=(
        SastAllowance(
            rule_id="S101",
            path_pattern=r"(agents|applications)/[^/]+/tests/(?:[^/]+/)*test_[^/]+\.py",
            reason="pytest assertions in the scaffold's own test files",
        ),
    ),
    dependencies=(
        _platform("fastapi", "fastapi", "host factory"),
        _platform("uvicorn", "uvicorn", "host entry point"),
        _platform("python-dotenv", "dotenv", "host entry point"),
        _platform("pydantic", "pydantic", "signal and tool models"),
        _platform("pytest", "pytest", "test files"),
    ),
)
