# © Artur Czarnecki. All rights reserved.

"""The back-test harness: one replayed moment is one admitted, read-only canonical execution.

Every moment gets a runtime of its own, so nothing of a later or an earlier moment stays in it.
The replay is bound to the measured revision and the data digest. A result that differs from an
earlier run of the same replay is ``NOT_REPRODUCIBLE``; results are never averaged or merged.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from intergrax.contracts.execution_identity import mint_task_id
from intergrax.runtime.task.task import TaskState

from ..canonical import answer_value, canonical_digest
from ..contracts import PrincipalRef
from ..execution import (
    PREPARATION_LIMIT_SECONDS,
    ApprovedPackageRun,
    BlueprintApprovalCheck,
    IsolatedSandboxRuntime,
    MeasurementShaSource,
    PreparingSandboxRuntime,
    ReadOnlySandboxRuntime,
    ReadOnlyScenarioPolicy,
    RuntimeExecution,
    SafetyGateSource,
    SandboxProfileRefused,
    SandboxRuntime,
)
from ..execution.admission import admit, require_unchanged_tree
from ..execution.bytecode import no_bytecode
from ..execution.runner import UNIMPLEMENTED_ANSWER_SUFFIX
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import BACK_TEST_RUN_KIND, SfxScope, sfx_artifact_id
from .contracts import MAX_MOMENTS, BackTestRecord, BackTestStep, HistoryDataset, Reproducibility
from .errors import BackTestRefused
from .view import View, instant, read_history


class RuntimeFactory(Protocol):
    """Composes a new read-only sandbox runtime; the host states which package it loads."""

    def open(self) -> SandboxRuntime: ...


@dataclass(frozen=True, slots=True)
class BackTestOrder:
    """``run`` is the approved package run; ``moments`` are the replayed times, strictly ascending."""

    run: ApprovedPackageRun
    dataset: HistoryDataset
    moments: tuple[str, ...]
    user_id: str


class BackTestHarness:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        runtimes: RuntimeFactory,
        approvals: BlueprintApprovalCheck,
        safety_gates: SafetyGateSource,
        source: MeasurementShaSource,
        clock: Callable[[], datetime],
        recorded_by: PrincipalRef,
    ) -> None:
        self._records = records
        self._runtimes = runtimes
        self._approvals = approvals
        self._safety_gates = safety_gates
        self._source = source
        self._clock = clock
        self._recorded_by = recorded_by

    async def run(self, scope: SfxScope, order: BackTestOrder) -> BackTestRecord:
        """Replay every moment once and record the run."""
        run, blueprint = order.run, order.run.blueprint
        moments = _moments(order.moments)
        history = read_history(order.dataset)
        self._records.require_work_item(scope, blueprint.work_item_id)
        sha = self._source.measurement_sha()
        if len(sha) != 40 or set(sha) - set("0123456789abcdef"):
            raise BackTestRefused("sfx.backtest.measurement_sha", "the trusted source gave no commit SHA")
        replay_key = canonical_digest(
            {
                "measurement_sha": sha,
                "data_digest": history.data_digest,
                "package_tree_digest": run.package.generated_tree_digest,
                "blueprint_digest": blueprint.canonical_digest,
                "sandbox_profile_digest": run.sandbox_profile.digest,
                "moments": [moment.isoformat() for moment in moments],
            }
        )
        artifact_id = sfx_artifact_id(blueprint.scenario_id, BACK_TEST_RUN_KIND, replay_key.removeprefix("sha256:"))
        earlier = self._records.history(scope, artifact_id, BackTestRecord)
        if any(item.run_id == run.run_id for item in earlier):
            raise BackTestRefused("sfx.backtest.run_recorded", f"run {run.run_id} is recorded; use a new run id")
        steps: list[BackTestStep] = []
        used: list[SandboxRuntime] = []
        with no_bytecode():
            for moment in moments:
                runtime = self._admitted(scope, order, used)
                view = history.at(moment)
                steps.append(await _step(order, runtime, moment, view))
        require_unchanged_tree(run)
        differing = _differing(steps, earlier)
        record = BackTestRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=blueprint.work_item_id,
            scenario_id=blueprint.scenario_id,
            artifact_id=artifact_id,
            version=len(earlier) + 1,
            created_at=self._clock().isoformat(),
            created_by=self._recorded_by,
            run_id=run.run_id,
            blueprint_ref=blueprint.artifact_ref(),
            package_tree_digest=run.package.generated_tree_digest,
            sandbox_profile_digest=run.sandbox_profile.digest,
            result_label=run.result_label,
            measurement_sha=sha,
            dataset_id=order.dataset.dataset_id,
            data_digest=history.data_digest,
            data_origin="SYNTHETIC",
            replay_key=replay_key,
            steps=tuple(steps),
            reproducibility=_verdict(steps, earlier, differing),
            compared_with=earlier[-1].artifact_ref() if earlier else None,
            differing_moments=differing,
        )
        self._records.append_envelope(scope, record)
        return record

    def _admitted(self, scope: SfxScope, order: BackTestOrder, used: list[SandboxRuntime]) -> SandboxRuntime:
        """A fresh runtime that passed every admission check and cannot write."""
        runtime = self._runtimes.open()
        if any(runtime is item for item in used):
            raise BackTestRefused("sfx.backtest.runtime_reused", "every moment needs a runtime of its own")
        used.append(runtime)
        admit(scope, order.run, runtime, approvals=self._approvals, safety_gates=self._safety_gates)
        # Whatever the scenario type: a replay of the past changes nothing outside.
        if not isinstance(runtime, ReadOnlySandboxRuntime) or not isinstance(
            runtime.write_authorization, ReadOnlyScenarioPolicy
        ):
            raise SandboxProfileRefused(
                "sfx.execution.read_only", "a back-test runs only on a runtime composed with the read-only policy"
            )
        return runtime


def _moments(texts: Sequence[str]) -> tuple[datetime, ...]:
    if not texts or len(texts) > MAX_MOMENTS:
        raise BackTestRefused("sfx.backtest.moments", f"state between 1 and {MAX_MOMENTS} moments")
    moments: list[datetime] = []
    for text in texts:
        moment = instant(text)
        if moment is None or (moments and moment <= moments[-1]):
            raise BackTestRefused(
                "sfx.backtest.moments",
                f"moment {len(moments) + 1} is no time with an offset later than the one before",
            )
        moments.append(moment)
    return tuple(moments)


async def _execute(order: BackTestOrder, runtime: SandboxRuntime, message: str) -> RuntimeExecution:
    """The canonical execution within the approved wall time."""
    seconds = order.run.sandbox_profile.budgets.max_wall_time_seconds
    task_id = mint_task_id()
    if isinstance(runtime, IsolatedSandboxRuntime):
        await runtime.require_isolation()
    if not isinstance(runtime, PreparingSandboxRuntime):
        async with asyncio.timeout(seconds):
            return await runtime.execute(message=message, user_id=order.user_id, task_id=task_id)
    async with AsyncExitStack() as started:
        async with asyncio.timeout(PREPARATION_LIMIT_SECONDS):
            prepared = await started.enter_async_context(
                runtime.prepare(message=message, user_id=order.user_id, task_id=task_id)
            )
        async with asyncio.timeout(seconds):
            return await prepared.execute()


async def _step(order: BackTestOrder, runtime: SandboxRuntime, moment: datetime, view: View) -> BackTestStep:
    state, output = "TIMEOUT", None
    try:
        executed = await _execute(order, runtime, view.message)
    except TimeoutError:
        pass
    else:
        result = executed.task_result
        state = result.state.value
        if result.state is TaskState.COMPLETED:
            if result.answer.strip().endswith(UNIMPLEMENTED_ANSWER_SUFFIX):
                state = TaskState.FAILED.value
            else:
                output = canonical_digest(answer_value(result.answer))
    return BackTestStep(
        moment=moment.isoformat(),
        view_digest=view.digest,
        visible_count=view.visible_count,
        withheld_later_count=view.withheld_later_count,
        excluded_untimed_count=view.excluded_untimed_count,
        state=state,
        output_digest=output,
    )


def _differing(steps: Sequence[BackTestStep], earlier: Sequence[BackTestRecord]) -> tuple[str, ...]:
    return tuple(
        step.moment
        for index, step in enumerate(steps)
        if any(
            (old.steps[index].view_digest, old.steps[index].state, old.steps[index].output_digest)
            != (step.view_digest, step.state, step.output_digest)
            for old in earlier
        )
    )


def _verdict(
    steps: Sequence[BackTestStep], earlier: Sequence[BackTestRecord], differing: tuple[str, ...]
) -> Reproducibility:
    if differing:
        return "NOT_REPRODUCIBLE"
    # Two runs that produced no output show nothing about the result.
    if not earlier or any(step.output_digest is None for step in steps):
        return "NOT_MEASURED"
    return "REPRODUCED"
