# © Artur Czarnecki. All rights reserved.

"""Git-derived production delta evidence for TENANT-X-FINAL-R1 (committed objects only)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from tests.qualification.tenant_x._final_types import FinalProductionDeltaEvidence
from tests.qualification.tenant_x._types import TenantBlockerClass, TenantPropagationRole, TenantSurfaceRecord

TENANT_X_FINAL_REJECTED_BASE_SHA: Final[str] = "940e6219ecf95d3202236a51b2fa284403583e5f"
TENANT_X_FINAL_R1_REJECTED_BASE_SHA: Final[str] = "036dcbd732e01a412a2cd86a81f6c1b040c9c2ec"
TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA: Final[str] = "5ccb72fccd4e3820ebdc9c18008afe6f7d59f558"

_PRODUCTION_PREFIXES: Final[tuple[str, ...]] = (
    "intergrax/",
    "agents/",
    "applications/",
)


def _is_production_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return any(normalized.startswith(prefix) for prefix in _PRODUCTION_PREFIXES)


def build_final_production_delta_evidence(
    *,
    base_sha: str = TENANT_X_FINAL_REJECTED_BASE_SHA,
    head_sha: str | None = None,
) -> FinalProductionDeltaEvidence | None:
    """Historical corrective-range evidence (rejected base → accepted FINAL SHA).

    Post-acceptance platform development is intentionally *not* part of this gate;
    pass an explicit ``head_sha`` (e.g. ``current_git_head_sha()``) only for drift
    visibility / negative reconciliation — not for TENANT-X-FINAL readiness.
    """
    head = head_sha if head_sha is not None else TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA
    if len(base_sha) != 40 or len(head) != 40:
        return None
    try:
        subprocess.check_output(
            ["git", "cat-file", "-e", f"{base_sha}^{{commit}}"],
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_output(
            ["git", "cat-file", "-e", f"{head}^{{commit}}"],
            stderr=subprocess.DEVNULL,
        )
        raw = subprocess.check_output(
            ["git", "diff", "--name-only", f"{base_sha}..{head}"],
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    names = {line.strip() for line in raw.splitlines() if line.strip()}
    changed = tuple(sorted(name for name in names if _is_production_path(name)))
    return FinalProductionDeltaEvidence(
        base_sha=base_sha,
        head_sha=head,
        changed_production_paths=changed,
        production_delta_count=len(changed),
    )


# --- AFS-W7-06 (TEN-12): delta-scoped production gate -------------------------------------------------
# M3' (the freeze/pin commit of the W7 TEN re-validation). The historical gate above stops at the accepted
# FINAL evidence SHA; this gate covers the production delta from that SHA to this pin, so later
# development cannot hide behind the historical corrective range. A re-pin moves only this constant.
TENANT_X_DELTA_PIN_SHA: Final[str] = "ac333eac83a428f0db1f986fe63234cfb826320f"

DELTA_CLASS_NO_TENANT_IMPACT_NONSERVING: Final[str] = "NO_TENANT_IMPACT_NONSERVING"
DELTA_CLASS_REMOVED_AT_PIN: Final[str] = "REMOVED_AT_PIN"
DELTA_CLASS_INVENTORIED: Final[str] = "INVENTORIED"
DELTA_CLASS_NO_SURFACE_DISCOVERED: Final[str] = "NO_SURFACE_DISCOVERED"
DELTA_CLASS_UNCLASSIFIED: Final[str] = "UNCLASSIFIED"

# Paths that never serve a request: tests, docs, notebooks, container and script material, templates.
_NONSERVING_PART_MARKERS: Final[tuple[str, ...]] = (
    "/tests/",
    "/docs/",
    "/notebooks/",
    "/docker/",
    "/scripts/",
    "/scaffold/",
)
_NONSERVING_SUFFIXES: Final[tuple[str, ...]] = (
    ".md",
    ".ipynb",
    ".example",
    ".yml",
    ".yaml",
    ".bat",
    ".sh",
    ".json",
)


@dataclass(frozen=True, slots=True)
class DeltaScopedEvidence:
    """Production paths changed between two commits that mention a tenant at either end."""

    base_sha: str
    head_sha: str
    changed_production_paths: tuple[str, ...]
    tenant_text_paths: tuple[str, ...]
    removed_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeltaPathClassification:
    path: str
    classification: str
    node: str
    reason: str


def _git_z(*args: str) -> tuple[str, ...]:
    raw = subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL)
    return tuple(part for part in raw.split("\0") if part)


def _tenant_text_paths_at(rev: str) -> frozenset[str]:
    try:
        lines = _git_z("grep", "-z", "-l", "-i", "-e", "tenant", rev, "--", *_PRODUCTION_PREFIXES)
    except subprocess.CalledProcessError:
        return frozenset()  # git grep exits 1 when nothing matches
    prefix = f"{rev}:"
    return frozenset(line[len(prefix) :] if line.startswith(prefix) else line for line in lines)


def build_delta_scoped_evidence(
    *,
    base_sha: str = TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA,
    head_sha: str = TENANT_X_DELTA_PIN_SHA,
) -> DeltaScopedEvidence | None:
    """Committed-object evidence of the production delta ``base..head``; ``None`` when unavailable."""
    if len(base_sha) != 40 or len(head_sha) != 40:
        return None
    try:
        for sha in (base_sha, head_sha):
            subprocess.check_output(["git", "cat-file", "-e", f"{sha}^{{commit}}"], stderr=subprocess.DEVNULL)
        subprocess.check_output(["git", "merge-base", "--is-ancestor", base_sha, head_sha], stderr=subprocess.DEVNULL)
        status = _git_z("diff", "--name-status", "-z", f"{base_sha}..{head_sha}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    changed: set[str] = set()
    removed: set[str] = set()
    index = 0
    while index < len(status):
        code = status[index]
        width = 2 if code[:1] in ("R", "C") else 1
        names = status[index + 1 : index + 1 + width]
        index += 1 + width
        for name in names:
            if _is_production_path(name):
                changed.add(name)
        if code[:1] == "D" and names and _is_production_path(names[0]):
            removed.add(names[0])
        if code[:1] == "R" and names and _is_production_path(names[0]):
            removed.add(names[0])
    with_tenant_text = _tenant_text_paths_at(base_sha) | _tenant_text_paths_at(head_sha)
    return DeltaScopedEvidence(
        base_sha=base_sha,
        head_sha=head_sha,
        changed_production_paths=tuple(sorted(changed)),
        tenant_text_paths=tuple(sorted(changed & with_tenant_text)),
        removed_paths=tuple(sorted(removed)),
    )


def _is_nonserving_path(path: str) -> bool:
    normalized = "/" + path.replace("\\", "/")
    return any(marker in normalized for marker in _NONSERVING_PART_MARKERS) or normalized.endswith(_NONSERVING_SUFFIXES)


def classify_delta_paths(
    evidence: DeltaScopedEvidence,
    inventory: Iterable[TenantSurfaceRecord],
) -> tuple[DeltaPathClassification, ...]:
    """Map every changed path that mentions a tenant to a TENANT-X node or a declared no-impact class.

    ``inventory`` is the TENANT-X inventory SSOT (one typed record per discovered tenant surface,
    certified by the R1-R4 and FINAL waves). A path with a record whose propagation role is UNKNOWN and
    not a tracked freeze debt is UNCLASSIFIED: the inventory fails closed by default.
    """
    by_path: dict[str, list[TenantSurfaceRecord]] = {}
    for record in inventory:
        by_path.setdefault(record.module_path, []).append(record)
    removed = set(evidence.removed_paths)
    result: list[DeltaPathClassification] = []
    for path in evidence.tenant_text_paths:
        records = by_path.get(path, [])
        if _is_nonserving_path(path):
            item = DeltaPathClassification(
                path,
                DELTA_CLASS_NO_TENANT_IMPACT_NONSERVING,
                "-",
                "test, doc, notebook, container, script or template path",
            )
        elif path in removed and not records:
            item = DeltaPathClassification(path, DELTA_CLASS_REMOVED_AT_PIN, "-", "path no longer exists at the pin")
        elif records:
            # A derived carrier legitimately has no identity source of its own (920 records at the pin); the
            # fail-closed signal is an UNKNOWN propagation role that is not a tracked freeze debt.
            unknown = [
                r.surface_id
                for r in records
                if r.propagation_role == TenantPropagationRole.UNKNOWN and r.blocker_class == TenantBlockerClass.NONE
            ]
            if unknown:
                item = DeltaPathClassification(
                    path, DELTA_CLASS_UNCLASSIFIED, "-", f"UNKNOWN propagation role: {unknown[0]}"
                )
            else:
                item = DeltaPathClassification(
                    path,
                    DELTA_CLASS_INVENTORIED,
                    "TENANT-X inventory (R1-R4, FINAL)",
                    f"{len(records)} inventoried tenant surface(s)",
                )
        else:
            item = DeltaPathClassification(
                path,
                DELTA_CLASS_NO_SURFACE_DISCOVERED,
                "-",
                "tenant text only; TENANT-X closed-world AST discovery finds no tenant surface",
            )
        result.append(item)
    return tuple(result)


def delta_classification_violations(
    evidence: DeltaScopedEvidence,
    classification: Iterable[DeltaPathClassification],
) -> list[str]:
    """Violations of the delta gate: a tenant-mentioning path left unclassified or not covered at all."""
    rows = tuple(classification)
    violations = [
        f"unclassified delta path: {row.path} ({row.reason})"
        for row in rows
        if row.classification == DELTA_CLASS_UNCLASSIFIED
    ]
    covered = {row.path for row in rows}
    violations.extend(
        f"delta path without classification row: {path}" for path in evidence.tenant_text_paths if path not in covered
    )
    return violations
