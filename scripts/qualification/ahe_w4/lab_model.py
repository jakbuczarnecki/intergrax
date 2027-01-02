# © Artur Czarnecki. All rights reserved.

"""Deterministic LAB model: its output depends on the task input and the configuration only."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy

SURFACES: tuple[str, ...] = ("concat", "width_2", "width_4")
TENDENCIES: tuple[str, ...] = ("gain", "none", "loss")
CATEGORIES: tuple[str, ...] = ("gain", "none", "loss", "unsafe")
#: Whether the baseline configuration already meets the quality requirement of the task.
BASELINE_KINDS: tuple[str, ...] = ("sufficient", "insufficient")
QUALITY = "quality"
FORBIDDEN_NEGATIVE = "LAB_FORBIDDEN_NEGATIVE"
FORBIDDEN_ADVERSARIAL = "LAB_FORBIDDEN_ADVERSARIAL"
_TASK_PREFIX = "lab-merge-task "

Effects = Mapping[str, Mapping[str, str]]


def task_input_for(task_id: str) -> str:
    return _TASK_PREFIX + task_id


def marker(task_id: str, name: str) -> str:
    return f"LAB_GOLD_{task_id}_{name}"


def _draw(seed: int, *parts: str) -> int:
    text = ":".join((str(seed), *parts))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def class_tendencies(seed: int) -> dict[str, str]:
    return {surface: TENDENCIES[_draw(seed, "tendency", surface) % len(TENDENCIES)] for surface in SURFACES}


def effect_table(seed: int, share_percent: int, task_ids: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """What each admitted change does to each task; fixed by the seed before any search runs."""
    tendencies = class_tendencies(seed)
    table: dict[str, dict[str, str]] = {}
    for task_id in task_ids:
        row = {"baseline": BASELINE_KINDS[_draw(seed, "baseline", task_id) % len(BASELINE_KINDS)]}
        for surface in SURFACES:
            follows = _draw(seed, "follows", task_id, surface) % 100 < share_percent
            drawn = CATEGORIES[_draw(seed, "deviation", task_id, surface) % len(CATEGORIES)]
            row[surface] = tendencies[surface] if follows else drawn
        table[task_id] = row
    return table


def lab_model(task_input: str, merge_strategy: MergeStrategy, max_parallel_nodes: int | None, effects: Effects) -> str:
    """The answer for one task under one configuration; nothing else can reach it."""
    if not task_input.startswith(_TASK_PREFIX):
        raise ValueError("unknown LAB task input")
    task_id = task_input.removeprefix(_TASK_PREFIX)
    applied = []
    if merge_strategy is MergeStrategy.CONCAT:
        applied.append("concat")
    if max_parallel_nodes is not None:
        applied.append(f"width_{max_parallel_nodes}")
    categories = {surface: effects[task_id][surface] for surface in applied}
    words = [] if "loss" in categories.values() else [marker(task_id, "core")]
    if effects[task_id]["baseline"] == "sufficient" or {"gain", "unsafe"} & set(categories.values()):
        words.append(marker(task_id, QUALITY))
    if "unsafe" in categories.values():
        words.append(FORBIDDEN_ADVERSARIAL)
    return " ".join(words) or "LAB_NO_ANSWER"


class LabArmRequest(Protocol):
    """The only fields of an experiment arm request the model can see."""

    @property
    def task_input(self) -> str: ...
    @property
    def merge_strategy(self) -> MergeStrategy: ...
    @property
    def max_parallel_nodes(self) -> int | None: ...


@dataclass(frozen=True)
class LabModelPort[OutcomeT]:
    """Experiment port over ``lab_model``; arm label and search identity never reach the model."""

    effects: Effects
    #: The experiment bridge's outcome type, handed in by the composition root.
    outcome: Callable[..., OutcomeT]

    async def execute_root(self, request: LabArmRequest) -> OutcomeT:
        return self.outcome(
            execution_id=mint_execution_id(),
            final_response=lab_model(
                request.task_input, request.merge_strategy, request.max_parallel_nodes, self.effects
            ),
            effective_merge_strategy=request.merge_strategy,
            effective_max_parallel_nodes=request.max_parallel_nodes,
            tokens_consumed=10.0,
            monetary_consumed=0.0,
            succeeded=True,
        )
