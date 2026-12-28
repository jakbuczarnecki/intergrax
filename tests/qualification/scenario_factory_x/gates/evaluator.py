# © Artur Czarnecki. All rights reserved.

"""Evaluate gate conditions against an evidence file. Anything not proven is NOT MET.

The output lists what the evidence file claims; it is not a gate record and decides nothing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from .definitions import ACCEPTANCES, GATES, Condition

MET = "MET"
NOT_MET = "NOT MET"
EVIDENCE_SCHEMA = "sfx.gate_evidence.v1"


class EvidenceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    state: str
    link: str | None = None
    signed_by: str | None = None
    note: str | None = None


class EvidenceError(ValueError):
    """The evidence file cannot be read as evidence."""


def load_evidence(path: Path) -> dict[str, EvidenceEntry]:
    known = {c.condition_id for conditions in GATES.values() for c in conditions} | set(ACCEPTANCES)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        if body["schema_version"] != EVIDENCE_SCHEMA:
            raise EvidenceError("unknown evidence schema")
        entries = {key: EvidenceEntry.model_validate(value) for key, value in body["conditions"].items()}
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError, ValidationError) as error:
        raise EvidenceError(f"unreadable evidence file: {error}") from error
    if set(entries) - known:
        raise EvidenceError("the evidence file names an unknown condition")
    return entries


def _link_resolves(link: str, root: Path) -> bool:
    """A link is a file of the repository; anything else cannot be checked here."""
    target = (root / link.split("#", 1)[0]).resolve()
    return target.is_relative_to(root.resolve()) and target.is_file()


def _judge(condition: Condition, entry: EvidenceEntry | None, root: Path) -> tuple[str, str]:
    if entry is None:
        return NOT_MET, "no evidence recorded"
    if entry.state != MET:
        return NOT_MET, entry.note or "the evidence does not state MET"
    if not entry.link or not _link_resolves(entry.link, root):
        return NOT_MET, "the evidence link is missing or does not resolve in the repository"
    if condition.signed and not entry.signed_by:
        return NOT_MET, "not signed"
    return MET, entry.note or "recorded"


def evaluate(gate_id: str, evidence: Mapping[str, EvidenceEntry], root: Path) -> dict[str, Any]:
    rows = []
    for condition in GATES[gate_id]:
        entry = evidence.get(condition.condition_id)
        result, reason = _judge(condition, entry, root)
        rows.append(
            {
                "condition_id": condition.condition_id,
                "condition": condition.text,
                "source": condition.source,
                "result": result,
                "reason": reason,
                "evidence": entry.link if entry else None,
                "signed_by": entry.signed_by if entry else None,
            }
        )
    overall = MET if rows and all(row["result"] == MET for row in rows) else NOT_MET
    return {"gate_id": gate_id, "result": overall, "conditions": rows}


def evaluate_acceptance(acceptance_id: str, evidence: Mapping[str, EvidenceEntry], root: Path) -> tuple[str, str]:
    """Result and reason of one task acceptance; an id that is not defined is never met."""
    condition = ACCEPTANCES.get(acceptance_id)
    if condition is None:
        return NOT_MET, "no such acceptance is defined"
    return _judge(condition, evidence.get(acceptance_id), root)


def evaluate_all(evidence: Mapping[str, EvidenceEntry], root: Path) -> list[dict[str, Any]]:
    return [evaluate(gate_id, evidence, root) for gate_id in GATES]
