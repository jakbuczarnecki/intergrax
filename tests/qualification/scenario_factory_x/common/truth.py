# © Artur Czarnecki. All rights reserved.

"""The one place that turns reference cases into the acceptance truth the product reads.

A criterion holds one positive case and a case names its fixture by reference only. When the
product takes fixture content or several positive cases per criterion, only this module changes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .driver import record_ref


def truth_case(case_id: str, *, kind: str, description: str, expected_outcome: str) -> dict[str, Any]:
    slug = case_id.lower().replace("-", "_")
    return {
        "case_id": slug,
        "kind": kind,
        "description": description,
        "fixture_ref": f"fixture.{slug}",
        "expected_outcome": expected_outcome,
    }


def acceptance_truth(specification: Mapping[str, Any], cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The positive case is every criterion's oracle; the negatives go with the first one."""
    oracle = next(dict(case) for case in cases if case["kind"] == "POSITIVE")
    negatives = [dict(case) for case in cases if case["kind"] != "POSITIVE"]
    return {
        "specification_ref": record_ref(specification, "sfx.business_scenario_specification.v1"),
        "criteria": [
            {
                "criterion_id": item["criterion_id"],
                "oracle": oracle,
                "adversarial_cases": negatives if index == 0 else [],
            }
            for index, item in enumerate(specification["acceptance_criteria"])
        ],
    }


def claim(requirement_id: str, logical_id: str) -> dict[str, Any]:
    """Declared reuse of one tool of the platform catalog."""
    return {
        "requirement_id": requirement_id,
        "resolution": "REUSE_AS_IS",
        "kind": "tool",
        "logical_id": logical_id,
    }


def tool(logical_id: str, side_effect: str) -> dict[str, Any]:
    return {"tool_id": f"tool:tools.catalog.builtin:{logical_id}", "side_effect": side_effect}
