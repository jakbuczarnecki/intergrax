# © Artur Czarnecki. All rights reserved.

"""AHS-W2-06 lifecycle: durable stage records, completeness, sink failure and narrowing hooks."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import cast

import pytest
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent
from intergrax.runtime.adaptive.agent_design_search.hooks import (
    AgentDesignContext,
    AgentDesignHook,
    AgentDesignHookDispatcher,
    HumanReviewDecision,
)
from intergrax.runtime.adaptive.agent_design_search.stage_completeness import (
    W2_COMPLETED_STAGES,
    W2_RECORDED_STAGES,
    AdasStageIncompleteError,
    check_stage_completeness,
    require_stage_completeness,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import (
    AdasStage,
    AdasStageEventError,
    AdasStageRunner,
    StageWorkResult,
)
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageProtocol,
    AdasStageRecordError,
    AdasStageStatus,
    InMemoryAdasStageRecordStore,
    SQLiteAdasStageRecordStore,
    references_digest,
)

_ON = AdasStageProtocol(protocol_ref="protocol-1")
_OFF = AdasStageProtocol(protocol_ref="protocol-2", experience_retrieval_enabled=False)


def _ctx(**update: str) -> AgentDesignContext:
    values = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "objective_id": "obj-1",
        "search_run_id": "run-1",
        "task_class": "support",
        "correlation_id": "corr-1",
        "trace_id": "trace-1",
    }
    return AgentDesignContext(**{**values, **update})


class _Sink:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.events: list[AgentDesignEvent] = []

    def emit(self, event: AgentDesignEvent) -> None:
        if self.fail_on and event.event_type.value.endswith(self.fail_on):
            raise OSError("sink down")
        self.events.append(event)


class _Approver:
    def review_stage(self, stage: str, context: AgentDesignContext, references: tuple[str, ...]) -> object:
        return HumanReviewDecision.APPROVE


def _runner(store, sink: _Sink | None = None, hooks: tuple[object, ...] = ()) -> AdasStageRunner:  # noqa: ANN001
    return AdasStageRunner(
        sink or _Sink(),
        AgentDesignHookDispatcher(cast("list[AgentDesignHook]", list(hooks))),
        records=store,
        baseline_agent_id="agent-base",
        actor="lab",
    )


def _ok() -> StageWorkResult:
    return StageWorkResult(gate_passed=True, output_refs=("out-1",))


def _records(store, **scope: str):  # noqa: ANN001, ANN202
    values = {"tenant_id": "tenant-a", "workspace_id": "ws-a", "search_run_id": "run-1", **scope}
    return store.records(**values)


def _run_all(runner: AdasStageRunner, *, leave_out: AdasStage | None = None) -> None:
    for stage in (*W2_COMPLETED_STAGES, *W2_RECORDED_STAGES):
        if stage is not leave_out:
            candidate = "cand-1" if stage in (AdasStage.CANDIDATE_VALIDATION, AdasStage.EVALUATION) else None
            runner.run_stage(stage, _ctx(), candidate_id=candidate, work=_ok)


def test_stage_record_is_versioned_scoped_and_readable_after_restart(tmp_path: Path) -> None:
    db = tmp_path / "stages.db"
    store = SQLiteAdasStageRecordStore(db)
    _runner(store).run_stage(AdasStage.SELECTION, _ctx(), input_refs=("in-1",), work=_ok)
    store.close()

    reopened = SQLiteAdasStageRecordStore(db)
    started, ended = _records(reopened)
    assert (started.status, ended.status) == (AdasStageStatus.STARTED, AdasStageStatus.COMPLETED)
    assert (ended.tenant_id, ended.workspace_id, ended.search_run_id, ended.stage) == (
        "tenant-a",
        "ws-a",
        "run-1",
        "selection",
    )
    assert ended.input_digest == references_digest(("in-1",))
    assert ended.output_digest == references_digest(("out-1",))
    assert ended.finished_at is not None and ended.finished_at >= ended.started_at
    assert _records(reopened, tenant_id="tenant-b") == ()
    assert _records(reopened, workspace_id="ws-b") == ()
    reopened.close()


def test_unknown_record_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "stages.db"
    store = SQLiteAdasStageRecordStore(db)
    _runner(store).run_stage(AdasStage.SELECTION, _ctx(), work=_ok)
    store.close()
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE adas_stage_records SET payload = ?", (json.dumps({"schema_version": "v9"}),))

    with pytest.raises(AdasStageRecordError):
        _records(SQLiteAdasStageRecordStore(db))


def test_every_stage_performed_is_complete() -> None:
    store = InMemoryAdasStageRecordStore()
    _run_all(_runner(store))

    require_stage_completeness(_records(store), _ON)


@pytest.mark.parametrize("stage", [*W2_COMPLETED_STAGES, *W2_RECORDED_STAGES])
def test_a_missing_mandatory_stage_is_named(stage: AdasStage) -> None:
    store = InMemoryAdasStageRecordStore()
    _run_all(_runner(store), leave_out=stage)

    with pytest.raises(AdasStageIncompleteError, match=stage.value):
        require_stage_completeness(_records(store), _ON)


def test_a_skipped_stage_does_not_count_as_performed() -> None:
    store = InMemoryAdasStageRecordStore()
    runner = _runner(store)
    _run_all(runner, leave_out=AdasStage.EXPERIENCE_RETRIEVAL)
    runner.skip_stage(AdasStage.EXPERIENCE_RETRIEVAL, _ctx(), reason_code="not_wired")

    assert check_stage_completeness(_records(store), _ON).not_completed == (AdasStage.EXPERIENCE_RETRIEVAL,)


def test_experience_retrieval_off_needs_the_recorded_protocol_setting() -> None:
    store = InMemoryAdasStageRecordStore()
    runner = _runner(store)
    _run_all(runner, leave_out=AdasStage.EXPERIENCE_RETRIEVAL)
    with pytest.raises(ValueError, match="does not switch"):
        runner.disable_experience_retrieval(_ctx(), _ON)
    runner.disable_experience_retrieval(_ctx(), _OFF)

    assert check_stage_completeness(_records(store), _OFF).complete
    assert not check_stage_completeness(_records(store), _ON).complete


def test_evaluation_without_validation_of_that_candidate_is_named() -> None:
    store = InMemoryAdasStageRecordStore()
    runner = _runner(store)
    _run_all(runner)
    runner.run_stage(AdasStage.EVALUATION, _ctx(), candidate_id="cand-2", work=_ok)

    report = check_stage_completeness(_records(store), _ON)
    assert report.candidate_gaps == (("cand-2", AdasStage.CANDIDATE_VALIDATION),)


@pytest.mark.parametrize("fail_on", [".started", ".completed"])
def test_a_sink_failure_keeps_the_record_and_fails_closed(fail_on: str) -> None:
    store = InMemoryAdasStageRecordStore()

    with pytest.raises(AdasStageEventError):
        _runner(store, _Sink(fail_on)).run_stage(AdasStage.SELECTION, _ctx(), work=_ok)

    ended = _records(store)[-1]
    assert (ended.status, ended.reason_code) == (AdasStageStatus.STOPPED, "stage_event_not_emitted")


def test_cancellation_is_recorded_and_propagates() -> None:
    store = InMemoryAdasStageRecordStore()

    async def work() -> StageWorkResult:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_runner(store).arun_stage(AdasStage.EXPERIMENTAL_EXECUTION, _ctx(), work=work))

    assert _records(store)[-1].reason_code == "cancelled"


def test_work_error_is_returned_to_the_caller_and_not_recorded() -> None:
    store = InMemoryAdasStageRecordStore()
    failure = RuntimeError("detail")

    def work() -> StageWorkResult:
        raise failure

    outcome = _runner(store).run_stage(AdasStage.EVALUATION, _ctx(), work=work)

    assert outcome.error is failure and not outcome.proceeded
    assert "detail" not in _records(store)[-1].model_dump_json()


@pytest.mark.parametrize("gate_passed", [False, "false", 1])
def test_a_hook_approval_never_turns_a_failed_result_into_a_pass(gate_passed: object) -> None:
    store = InMemoryAdasStageRecordStore()

    outcome = _runner(store, hooks=(_Approver(),)).run_stage(
        AdasStage.EVALUATION,
        _ctx(),
        work=lambda: StageWorkResult(gate_passed=gate_passed),  # type: ignore[arg-type]
    )

    assert not outcome.proceeded
    assert _records(store)[-1].status is AdasStageStatus.STOPPED


def test_repeated_stage_gets_its_own_occurrence() -> None:
    store = InMemoryAdasStageRecordStore()
    runner = _runner(store)
    for _ in range(2):
        runner.run_stage(AdasStage.DIAGNOSIS, _ctx(), work=_ok)

    assert [r.occurrence for r in _records(store)] == [0, 0, 1, 1]
