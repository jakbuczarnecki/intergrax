# © Artur Czarnecki. All rights reserved.

"""Map every requirement of the requirement trace to an evidence slot.

The trace gives the 72 identifiers, Appendix A of the delivery specification gives their tasks.
A slot is empty (NOT RUN) until the SFS-W5-08 certifier fills it: mapped does not mean met.
The documents define no list of critical requirements, so every requirement is treated as
critical except the one classified as procedural (F-03).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

TRACE = "docs/project/maintainers/qualification/SCENARIO_FACTORY_REQUIREMENT_TRACE.md"
SPECIFICATION = "docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md"
EXPECTED_REQUIREMENTS = 72
NOT_CRITICAL = frozenset({"REQ-SFX-053"})
_REQUIREMENT_ROW = re.compile(r"^\| (REQ-(?:SFX|R2)-\d{3}) \|(.*)\|\s*$", re.MULTILINE)
_TASK = re.compile(r"SF[SX]-W\d-\d{2}")


class TraceError(ValueError):
    """The requirement set or the mapping cannot be replayed."""


def _appendix_a(specification: str) -> str:
    start = specification.find("\n## Appendix A")
    end = specification.find("\n### A.3", start)
    if start < 0 or end < 0:
        raise TraceError("Appendix A is not found in the specification")
    return specification[start:end]


def replay(trace: str, specification: str) -> dict[str, Any]:
    requirements = [match.group(1) for match in _REQUIREMENT_ROW.finditer(trace)]
    if len(requirements) != EXPECTED_REQUIREMENTS or len(set(requirements)) != EXPECTED_REQUIREMENTS:
        raise TraceError(f"the trace holds {len(set(requirements))} requirements, not {EXPECTED_REQUIREMENTS}")
    defined = set(re.findall(r"^#### (SF[SX]-W\d-\d{2})\b", specification, re.MULTILINE))
    mapping = {
        match.group(1): _TASK.findall(match.group(2).rsplit("|", 1)[-1])
        for match in _REQUIREMENT_ROW.finditer(_appendix_a(specification))
    }
    foreign = sorted(set(mapping) - set(requirements))
    slots = []
    for requirement in requirements:
        tasks = mapping.get(requirement, [])
        unknown = [task for task in tasks if task not in defined]
        slots.append(
            {
                "requirement_id": requirement,
                "critical": requirement not in NOT_CRITICAL,
                "tasks": tasks,
                "mapped": bool(tasks) and not unknown,
                "unknown_tasks": unknown,
                "evidence": "NOT RUN",
                "filled_by": "SFS-W5-08 certifier",
            }
        )
    unmapped = [slot["requirement_id"] for slot in slots if slot["critical"] and not slot["mapped"]]
    return {
        "result": "FAIL" if unmapped or foreign else "ALL_CRITICAL_MAPPED",
        "requirements": len(slots),
        "unmapped_critical": unmapped,
        "not_in_trace": foreign,
        "slots": slots,
    }


def replay_repository(root: Path) -> dict[str, Any]:
    return replay((root / TRACE).read_text(encoding="utf-8"), (root / SPECIFICATION).read_text(encoding="utf-8"))
