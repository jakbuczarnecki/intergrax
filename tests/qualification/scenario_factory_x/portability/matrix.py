# © Artur Czarnecki. All rights reserved.

"""Backend matrix over the engineering adapters that exist behind ``EngineeringHandoffPort``.

No parity is claimed. A backend is qualified only by a PASS qualification record it produced;
without two qualified backends nothing is compared.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering.agentic.adapter import AgenticEngineeringAdapter
from agents.scenario_factory.engineering.delegated.adapter import DelegatedEngineeringAdapter
from agents.scenario_factory.engineering.scaffold import DeterministicScaffoldAdapter

NOT_QUALIFIED = "NOT QUALIFIED"
QUALIFIED = "QUALIFIED"


@dataclass(frozen=True)
class Backend:
    backend_id: str
    adapter: type
    mode: str
    enabled_by_default: bool
    produces: str


BACKENDS: tuple[Backend, ...] = (
    Backend(
        "scaffold",
        DeterministicScaffoldAdapter,
        "DETERMINISTIC_SCAFFOLD",
        True,
        "a deterministic package skeleton; no business logic",
    ),
    Backend(
        "agentic",
        AgenticEngineeringAdapter,
        "AGENTIC_ENGINEERING",
        False,
        "model-written code through SEF-X; not repeatable byte for byte",
    ),
    Backend(
        "agentic-delegated",
        DelegatedEngineeringAdapter,
        "AGENTIC_ENGINEERING",
        False,
        "the agentic path with delegated, gated submission; same SEF-X execution",
    ),
)

NON_EQUIVALENCE: Mapping[frozenset[str], str] = {
    frozenset({"scaffold", "agentic"}): "a scaffold is not an implementation; results never substitute",
    frozenset({"scaffold", "agentic-delegated"}): "a scaffold is not an implementation; results never substitute",
    frozenset({"agentic", "agentic-delegated"}): "submission authority differs; one qualification does not cover both",
}


def matrix(records: Mapping[str, Sequence[c.ScenarioQualificationRecord]] | None = None) -> dict[str, Any]:
    """``records`` maps a backend id to the qualification records of packages it built."""
    given = records or {}
    if set(given) - {backend.backend_id for backend in BACKENDS}:
        raise ValueError("records name an unknown backend")
    rows = []
    for backend in BACKENDS:
        passed = [r for r in given.get(backend.backend_id, ()) if r.verdict == "PASS"]
        for record in passed:
            record.verify_digest()
        rows.append(
            {
                "backend_id": backend.backend_id,
                "adapter": f"{backend.adapter.__module__}.{backend.adapter.__name__}",
                "engineering_mode": backend.mode,
                "enabled_by_default": backend.enabled_by_default,
                "produces": backend.produces,
                "qualification": QUALIFIED if passed else NOT_QUALIFIED,
                "qualification_digests": sorted(str(r.canonical_digest) for r in passed),
            }
        )
    qualified = {row["backend_id"] for row in rows if row["qualification"] == QUALIFIED}
    pairs = [
        {
            "backends": [a.backend_id, b.backend_id],
            "comparison": "NOT RUN" if {a.backend_id, b.backend_id} <= qualified else "NOT COMPARED",
            "non_equivalence": NON_EQUIVALENCE[frozenset({a.backend_id, b.backend_id})],
        }
        for a, b in combinations(BACKENDS, 2)
    ]
    return {"backends": rows, "pairs": pairs, "parity_claimed": False}
