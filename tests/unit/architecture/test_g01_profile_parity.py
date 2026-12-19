# © Artur Czarnecki. All rights reserved.

"""PT-G01 (S4a) — profile parity of the mirrored Tier-0 / Tier-3 profile models (DP-17, EQOA-A8-003).

Every class name defined in both ``host_profile_slices.py`` and ``sub_profiles.py`` is a mirrored
pair and must have one declared projection in ``PROFILE_PROJECTIONS`` that verifies: no unmapped
Tier-3 field, no stale entry, no target that ignores unknown keys.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

import pytest
from intergrax.applications._shared.runtime_boundary_adapters import PROFILE_PROJECTIONS
from intergrax.contracts.profile_projection import ProfileProjection, ProfileProjectionError
from pydantic import BaseModel, ConfigDict

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TIER0 = _REPO_ROOT / "intergrax/contracts/host_profile_slices.py"
_TIER3 = _REPO_ROOT / "intergrax/applications/contracts/environment_profile/sub_profiles.py"

_Pairs = Sequence[tuple[ProfileProjection[BaseModel], type[BaseModel]]]


def _class_names(source: str) -> set[str]:
    return {node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}


def _mirrored_names() -> set[str]:
    return _class_names(_TIER0.read_text(encoding="utf-8")) & _class_names(_TIER3.read_text(encoding="utf-8"))


def _parity_findings(mirrored: set[str], pairs: _Pairs) -> list[str]:
    findings: list[str] = []
    declared = [projection.target.__name__ for projection, _ in pairs]
    findings += [f"{name}: mirrored pair without a declared projection" for name in mirrored - set(declared)]
    findings += [f"{name}: projection of a class that is not mirrored" for name in set(declared) - mirrored]
    findings += [f"{name}: declared more than once" for name in set(declared) if declared.count(name) > 1]
    for projection, source_cls in pairs:
        if source_cls.__name__ != projection.target.__name__:
            findings.append(f"{projection.target.__name__}: paired with source {source_cls.__name__}")
        try:
            projection.verify(source_cls)
        except ProfileProjectionError as exc:
            findings.append(f"{projection.target.__name__}: {type(exc).__name__}")
    return sorted(findings)


def test_every_mirrored_profile_pair_has_a_verified_projection() -> None:
    mirrored = _mirrored_names()

    assert mirrored, "the two profile modules no longer share class names; the gate lost its subject"
    assert _parity_findings(mirrored, PROFILE_PROJECTIONS) == []


def test_seeded_mirrored_pair_without_projection_is_reported() -> None:
    assert _parity_findings(_mirrored_names() | {"ZzNewProfile"}, PROFILE_PROJECTIONS) == [
        "ZzNewProfile: mirrored pair without a declared projection",
    ]


class _ZzProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alpha: int = 1


class _ZzLenientProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    alpha: int = 1


def _seeded_source(target: type[BaseModel], *, extra_field: bool) -> type[BaseModel]:
    annotations = {"alpha": int, **({"beta": int} if extra_field else {})}
    return type(target.__name__, (BaseModel,), {"__annotations__": annotations, "__module__": __name__})


@pytest.mark.parametrize(
    ("target", "extra_field", "error"),
    [
        (_ZzProfile, True, "UnmappedProfileFieldError"),
        (_ZzLenientProfile, False, "ProjectionTargetIgnoresExtrasError"),
    ],
    ids=["diverged-field", "lenient-target"],
)
def test_seeded_parity_break_is_reported(target: type[BaseModel], extra_field: bool, error: str) -> None:
    projection = ProfileProjection(name=target.__name__, target=target, projected=("alpha",))
    source = _seeded_source(target, extra_field=extra_field)

    assert _parity_findings({target.__name__}, [(projection, source)]) == [f"{target.__name__}: {error}"]
