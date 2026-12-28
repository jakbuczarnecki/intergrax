# © Artur Czarnecki. All rights reserved.

"""The one place that turns reference cases into the acceptance truth the product reads.

A case names its input by ``fixture_ref``: the ``source_id`` of a ``FIXTURE_ONLY`` intake source
that carries the case files as one JSON document. Every prepared case is driven: the first
positive case is the oracle, the other positive ones are further cases of the first criterion.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ..measurement.values import MIN_PERCENTILE_SAMPLES
from .dataset import ReferenceCase
from .driver import record_ref


def _slug(case_id: str) -> str:
    return case_id.lower().replace("-", "_")


def fixture_ref(case_id: str) -> str:
    return f"fixture.{_slug(case_id)}"


def _file(content: bytes) -> dict[str, str]:
    try:
        return {"encoding": "utf-8", "content": content.decode("utf-8")}
    except UnicodeDecodeError:
        return {"encoding": "base64", "content": base64.b64encode(content).decode("ascii")}


def case_source(case: ReferenceCase, *, origin: str, withheld: Collection[str] = ()) -> dict[str, str]:
    """The inputs of one case, without its expected outcome and without ``withheld`` files."""
    files = {name: _file(case.inputs[name]) for name in sorted(case.inputs) if name not in withheld}
    document = json.dumps({"files": files}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "source_id": fixture_ref(case.case_id),
        "source_kind": "JSON",
        "origin": origin,
        "data_classification": "SYNTHETIC_LAB",
        "allowed_use_scope": "FIXTURE_ONLY",
        "content_base64": base64.b64encode(document.encode("utf-8")).decode("ascii"),
    }


def truth_case(case_id: str, *, kind: str, description: str, expected_outcome: str) -> dict[str, Any]:
    slug = _slug(case_id)
    return {
        "case_id": slug,
        "kind": kind,
        "description": description,
        "fixture_ref": fixture_ref(case_id),
        "expected_outcome": expected_outcome,
    }


def performance_cases(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The positive inputs repeated to the MS-8 sample count; the product times these, never matches."""
    positive = [case for case in cases if case["kind"] == "POSITIVE"]
    return [
        {**positive[index % len(positive)], "case_id": f"perf_{index + 1:02d}", "kind": "PERFORMANCE"}
        for index in range(MIN_PERCENTILE_SAMPLES)
    ]


def acceptance_truth(specification: Mapping[str, Any], cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The first positive case is every criterion's oracle; all other cases go with the first one."""
    oracle, *further = [dict(case) for case in cases if case["kind"] == "POSITIVE"]
    negatives = [dict(case) for case in cases if case["kind"] != "POSITIVE"]
    further += performance_cases(cases)
    return {
        "specification_ref": record_ref(specification, "sfx.business_scenario_specification.v1"),
        "criteria": [
            {
                "criterion_id": item["criterion_id"],
                "oracle": oracle,
                "further_cases": further if index == 0 else [],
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
