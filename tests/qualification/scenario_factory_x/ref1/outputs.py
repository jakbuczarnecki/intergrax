# © Artur Czarnecki. All rights reserved.

"""What a REF-1 run must report per case, read from the product's sandbox observations.

``decision`` (ACCEPTED, REJECTED, ESCALATED, BLOCKED), ``reason_codes``, ``match_mode``
(THREE_WAY, TWO_WAY_ONLY), ``effects`` (objects with a ``kind``), ``fields`` (the extracted
invoice), ``source_digests``. Anything else is not an outcome and decides nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agents.scenario_factory.canonical import parse_json_strict

DECISIONS = ("ACCEPTED", "REJECTED", "ESCALATED", "BLOCKED")
MATCH_MODES = ("THREE_WAY", "TWO_WAY_ONLY")
OUTPUT_CONTRACT = __doc__ or ""


@dataclass(frozen=True)
class CaseRun:
    #: The parsed outcome, or ``None`` when the case gave none.
    output: Mapping[str, Any] | None
    evidence_refs: tuple[str, ...] = ()


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def outcome(value: object) -> Mapping[str, Any] | None:
    if (
        not isinstance(value, Mapping)
        or value.get("decision") not in DECISIONS
        or not _strings(value.get("reason_codes"))
        or not _strings(value.get("source_digests"))
        or not isinstance(value.get("effects"), list)
        or not all(isinstance(e, Mapping) and isinstance(e.get("kind"), str) for e in value["effects"])
    ):
        return None
    return value


def runs_from_sandbox(sandbox: Mapping[str, Any]) -> dict[str, CaseRun]:
    """By case id; the product names a test ``<criterion>:<case_id>``."""
    runs: dict[str, CaseRun] = {}
    for item in sandbox.get("observations", ()):
        case_id = str(item["case_id"]).rsplit(":", 1)[-1]
        text = item.get("output_json")
        value = None
        if item.get("status") == "COMPLETED" and isinstance(text, str):
            try:
                value = parse_json_strict(text)
            except ValueError:
                value = None
        runs[case_id] = CaseRun(outcome(value), tuple(item.get("evidence_refs", ())))
    return runs
