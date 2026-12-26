# © Artur Czarnecki. All rights reserved.

"""Contamination fingerprints: exact, renumbered-structure and near-duplicate text."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

from benchmarks.intelligence_x.schema import TaskSpec
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import JsonValue

SHINGLE_WORDS = 3
NEAR_DUPLICATE_JACCARD = 0.6
_WORD = re.compile(r"[a-z]+|#")


def _normalize(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def _skeleton(value: JsonValue) -> JsonValue:
    """Numbers and digits erased, so renumbered copies collide."""
    if isinstance(value, dict):
        return {_normalize(k): _skeleton(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_skeleton(v) for v in value]
    if isinstance(value, str):
        return " ".join(_WORD.findall(_normalize(value)))
    if isinstance(value, bool) or value is None:
        return value
    return "#"


def _leaves(value: JsonValue) -> Iterator[str]:
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key])
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    elif value is not None:
        yield str(value)


@dataclass(frozen=True, slots=True)
class Fingerprint:
    task_id: str
    content_hash: str
    skeleton_hash: str
    shingles: frozenset[str]


def fingerprint(task: TaskSpec) -> Fingerprint:
    """Over what the solver meets: objective, resources and parameters."""
    material: JsonValue = {
        "objective": task.objective,
        "resources": [r.content for r in task.inputs.resources],
        "parameters": task.inputs.parameters,
        "stored_checkpoint": task.inputs.stored_checkpoint,
    }
    words = [w for leaf in _leaves(material) for w in _WORD.findall(_normalize(leaf))]
    shingles = frozenset(" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1)))
    exact = stable_payload_hash({"material": material})
    return Fingerprint(task.task_id, exact, stable_payload_hash({"skeleton": _skeleton(material)}), shingles)


def similarity(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


@dataclass(frozen=True, slots=True)
class Overlap:
    left: str
    right: str
    reason: str
    similarity: float


def find_overlaps(prints: Sequence[Fingerprint]) -> list[Overlap]:
    """All pairs, within and across populations. Any result blocks sealing."""
    found: list[Overlap] = []
    for a, b in combinations(prints, 2):
        score = similarity(a.shingles, b.shingles)
        if a.task_id == b.task_id:
            reason = "same_task_id"
        elif a.content_hash == b.content_hash:
            reason = "identical_content"
        elif a.skeleton_hash == b.skeleton_hash:
            reason = "renumbered_variant"
        elif score >= NEAR_DUPLICATE_JACCARD:
            reason = "near_duplicate"
        else:
            continue
        found.append(Overlap(a.task_id, b.task_id, reason, score))
    return found
