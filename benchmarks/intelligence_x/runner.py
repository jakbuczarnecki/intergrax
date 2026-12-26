# © Artur Czarnecki. All rights reserved.

"""Seam for the measuring runner (IIS-W1-06), plus scripted replay of task controls."""

from __future__ import annotations

from typing import Protocol

from benchmarks.intelligence_x.grading import TrialContext, TrialRecord, Usage, record_trial
from benchmarks.intelligence_x.sandbox import Sandbox, ToolFailure
from benchmarks.intelligence_x.schema import Control, TaskSpec


class TrialRunner(Protocol):
    """Receives a task, drives the system under test, returns one recorded trial.

    An implementation gives the system only ``task.brief()`` and ``Sandbox.call``,
    calls ``Sandbox.model_gate`` before each model request, restarts after an
    injected interruption against the same sandbox within ``limits``, records a
    crash as ``ClaimedStatus.ERRORED`` and builds the record with ``record_trial``.
    """

    def run_trial(self, task: TaskSpec, context: TrialContext) -> TrialRecord: ...


def replay_control(task: TaskSpec, control: Control, context: TrialContext) -> TrialRecord:
    """Replay one scripted control. Proves the oracle, not any system under test."""
    sandbox = Sandbox(task)
    for step in control.steps:
        try:
            if step.tool == "model":
                sandbox.model_gate()
            else:
                sandbox.call(step.tool, step.arguments)
        except ToolFailure:
            continue
    return record_trial(task, context, control.submission, sandbox.observation(), Usage())
