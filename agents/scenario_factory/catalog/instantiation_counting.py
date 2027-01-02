# © Artur Czarnecki. All rights reserved.

"""How the reuse of a scenario started from a family is counted; used to measure and to read again."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import ValidationError

from ..contracts import ScenarioBlueprint
from ..intake.masking import active_masker
from .errors import CatalogError
from .family_records import AssetKind
from .instantiation_records import (
    REUSE_METHOD,
    AssetOutcome,
    BindingOutcome,
    BindingStatus,
    FamilyInstantiation,
)

_STATUS: Final[dict[str, BindingStatus]] = {
    "REUSE_AS_IS": "UNCHANGED",
    "REUSE_WITH_CONFIGURATION": "CONFIGURED",
    "EXTEND": "CHANGED",
    "NEW_REQUIRED": "NEW",
}
_REUSED: Final = frozenset({"UNCHANGED", "CONFIGURED"})


@dataclass(frozen=True, slots=True)
class AssetUse:
    """One asset the new scenario uses. ``reason`` says why it differs from, or is not, a family asset."""

    asset_kind: AssetKind
    asset_id: str
    content: bytes
    reason: str | None = None


def refused(code: str, message: str) -> CatalogError:
    return CatalogError(message, code=f"sfx.catalog.{code}")


def _outcome(
    asset_kind: AssetKind, asset_id: str, started: str | None, used: str | None, reason: str | None
) -> AssetOutcome:
    if used is None:
        status = "NOT_USED"
    elif started is None:
        status = "NEW"
    else:
        status = "UNCHANGED" if used == started else "CHANGED"
    said = None if reason is None or not reason.strip() else active_masker().mask(reason, "REPORT")
    if status in ("CHANGED", "NEW") and said is None:
        raise refused("reuse_no_reason", f"{asset_kind}/{asset_id} is {status}; state why it had to change")
    try:
        return AssetOutcome(asset_kind=asset_kind, asset_id=asset_id, status=status, used_digest=used, reason=said)
    except ValidationError as error:
        first = error.errors()[0]
        where = "/".join(str(part) for part in first["loc"])
        raise refused("reuse_invalid", f"asset {asset_id}: {where}: {first['msg']}") from error


def asset_outcomes(instantiation: FamilyInstantiation, uses: Sequence[AssetUse]) -> tuple[AssetOutcome, ...]:
    started: dict[tuple[AssetKind, str], str] = {
        (item.asset_kind, item.asset_id): item.content_digest for item in instantiation.assets
    }
    used: dict[tuple[AssetKind, str], AssetUse] = {}
    for use in uses:
        if (use.asset_kind, use.asset_id) in used:
            raise refused("reuse_invalid", f"asset {use.asset_id} is named twice; name every asset once")
        used[use.asset_kind, use.asset_id] = use
        if not use.content:
            raise refused("reuse_invalid", f"asset {use.asset_id} has no content; hand in what the scenario uses")
    outcomes = [
        _outcome(
            kind,
            asset_id,
            started.get((kind, asset_id)),
            compute_sha256_content_digest(use.content),
            use.reason,
        )
        for (kind, asset_id), use in used.items()
    ]
    outcomes += [
        _outcome(kind, asset_id, digest, None, None)
        for (kind, asset_id), digest in started.items()
        if (kind, asset_id) not in used
    ]
    return tuple(outcomes)


def recompared(instantiation: FamilyInstantiation, stored: Sequence[AssetOutcome]) -> tuple[AssetOutcome, ...]:
    started: dict[tuple[AssetKind, str], str] = {
        (item.asset_kind, item.asset_id): item.content_digest for item in instantiation.assets
    }
    if not started.keys() <= {(item.asset_kind, item.asset_id) for item in stored}:
        raise refused("reuse_mismatch", "a starting asset is missing from the record; measure again")
    return tuple(
        _outcome(
            item.asset_kind,
            item.asset_id,
            started.get((item.asset_kind, item.asset_id)),
            item.used_digest,
            item.reason,
        )
        for item in stored
    )


def counted(blueprint: ScenarioBlueprint, assets: tuple[AssetOutcome, ...]) -> dict[str, object]:
    """Every member of the record that follows from the blueprint and the compared assets."""
    bindings = tuple(
        BindingOutcome(
            binding_id=item.binding_id,
            capability_id=item.capability_id,
            resolution=item.resolution,
            status=_STATUS[item.resolution],
        )
        for item in sorted(blueprint.capability_bindings, key=lambda item: item.binding_id)
    )
    reused = sum(1 for item in bindings if item.status in _REUSED)
    ordered = tuple(sorted(assets, key=lambda item: (item.asset_kind, item.asset_id)))
    changed = {f"binding:{item.capability_id}" for item in bindings if item.status != "UNCHANGED"}
    changed |= {f"asset:{item.asset_kind}/{item.asset_id}" for item in ordered if item.status != "UNCHANGED"}
    return {
        "method": REUSE_METHOD,
        "bindings": bindings,
        "reused_bindings": reused,
        "total_bindings": len(bindings),
        "ratio_basis_points": reused * 10000 // len(bindings),
        "assets": ordered,
        "had_to_change": tuple(sorted(changed)),
    }
