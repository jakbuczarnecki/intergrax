# © Artur Czarnecki. All rights reserved.

"""Common harness: deterministic datasets, fail-closed bundle and preconditions. No host, no database."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from .dataset import ReferenceCase, ReferenceDataset
from .driver import (
    ApiReply,
    ConsoleHumanActions,
    DriverStopped,
    FlowResult,
    HttpTransport,
    HumanStep,
    HumanUnavailable,
    StudioDriver,
)
from .oracle import OracleResult, judged
from .preconditions import missing_preconditions
from .run_bundle import RunBundle, RunBundleRefused, TreeState
from .runs import record_flow
from .truth import performance_cases, truth_case

SHA = "0" * 40


def _clean(_: Path) -> TreeState:
    return TreeState(SHA, ())


def _dirty(_: Path) -> TreeState:
    return TreeState(SHA, ("x.py",))


def test_dataset_digest_follows_content() -> None:
    def build(content: bytes) -> ReferenceDataset:
        case = ReferenceCase("a", ("O-1",), {"f": content}, {"decision": "X"}, False)
        return ReferenceDataset("d", "1", (case,))

    assert build(b"1").digest == build(b"1").digest != build(b"2").digest


def test_pass_needs_sources_and_evidence() -> None:
    with pytest.raises(ValueError):
        OracleResult("O-1", "PASS", "no links")
    assert judged("O-1", failures=["x"], source_digests=(), evidence_refs=()).result == "FAIL"


def test_bundle_refuses_dirty_tree_wrong_sha_scripted_qualification_and_overwrite(tmp_path: Path) -> None:
    mode = "DETERMINISTIC_SCAFFOLD"
    with pytest.raises(RunBundleRefused):
        RunBundle.create(tmp_path, "r1", SHA, engineering_mode=mode, tree_state=_dirty)
    with pytest.raises(RunBundleRefused):
        RunBundle.create(tmp_path, "r1", "1" * 40, engineering_mode=mode, tree_state=_clean)
    with pytest.raises(RunBundleRefused):
        RunBundle.create(
            tmp_path, "r1", SHA, engineering_mode=mode, purpose="QUALIFICATION_RUN",
            human_actions="SCRIPTED_DOUBLE", tree_state=_clean,
        )  # fmt: skip
    RunBundle.create(tmp_path, "r1", SHA, engineering_mode=mode, tree_state=_clean)
    with pytest.raises((RunBundleRefused, FileExistsError)):
        RunBundle.create(tmp_path, "r1", SHA, engineering_mode=mode, tree_state=_clean)


def test_preconditions_list_what_is_missing(tmp_path: Path) -> None:
    found = missing_preconditions(tmp_path, records=("G",), decisions=("OD",), tree_state=_dirty)
    assert len(found) == 3


def test_console_never_answers_without_a_person() -> None:
    humans = ConsoleHumanActions(interactive=lambda: False)
    with pytest.raises(HumanUnavailable):
        humans.consent(HumanStep.RECORD_GRANT, {})


def test_transport_is_loopback_only() -> None:
    with pytest.raises(ValueError):
        HttpTransport("http://example.com")


class _Replies:
    """Answers ``lifecycle_read`` with one fixed reply."""

    def __init__(self, status: int, body: dict[str, object]) -> None:
        self.reply = ApiReply(status, body)

    def post(self, operation: str, **request: object) -> ApiReply:
        return self.reply


@pytest.mark.parametrize(
    ("status", "body"),
    [(404, {"code": "sfx.not_found"}), (200, {}), (200, {"record": {"events": []}})],
)
def test_an_unread_lifecycle_is_never_an_empty_stream(status: int, body: dict[str, object]) -> None:
    driver = StudioDriver(
        _Replies(status, body), workspace_id="w", scenario_id="s", operator_token="t", humans=ConsoleHumanActions()
    )
    inputs = SimpleNamespace(tenant_id="t", workspace_id="w", scenario_id="s")
    result = FlowResult()
    driver._read_lifecycle(inputs, result)  # type: ignore[arg-type]
    assert result.lifecycle is None and result.lifecycle_gap


def test_performance_cases_repeat_positive_inputs_up_to_the_sample_count() -> None:
    cases = [
        truth_case(name, kind=kind, description="d", expected_outcome="e")
        for name, kind in (("A-1", "POSITIVE"), ("A-2", "NEGATIVE"))
    ]
    planned = performance_cases(cases)
    assert len({case["case_id"] for case in planned}) == 20
    assert {(case["kind"], case["fixture_ref"]) for case in planned} == {("PERFORMANCE", "fixture.a_1")}


class _MissionReplies:
    """Answers ``mission_status`` with one fixed reply and the lifecycle with one event."""

    def __init__(self, status: ApiReply) -> None:
        self.status = status

    def post(self, operation: str, **request: object) -> ApiReply:
        if operation == "mission_status":
            return self.status
        events = [{"schema_version": "x"}]
        return ApiReply(200, {"record": {"events": events, "specification_validations": []}})


class _PlannedDriver(StudioDriver):
    """The flow without its product steps; ``_run`` itself decides what is read afterwards."""

    def __init__(self, status: ApiReply, *, has_mission: bool) -> None:
        super().__init__(
            _MissionReplies(status),
            workspace_id="w",
            scenario_id="s",
            operator_token="t",
            humans=ConsoleHumanActions(),
        )
        self.has_mission = has_mission

    def _design(self, inputs: object, out: dict[str, object]) -> None:
        if not self.has_mission:
            raise DriverStopped("open_scenario", "sfx.refused")
        out["mission"] = {"schema_version": "sfx.mission_record.v1"}

    def _plan(self, inputs: object, out: dict[str, object]) -> None:
        return None

    def _evaluate_job(self, inputs: object, out: dict[str, object], job_id: str) -> None:
        return None


class _Bundle:
    def __init__(self) -> None:
        self.files: dict[str, object] = {}

    def add_json(self, name: str, value: object) -> None:
        self.files[name] = value


def _bundle_of(status: ApiReply, *, has_mission: bool) -> tuple[dict[str, object], list[tuple[int, str | None]]]:
    driver = _PlannedDriver(status, has_mission=has_mission)
    inputs = SimpleNamespace(tenant_id="t", workspace_id="w", scenario_id="s", mission_id="m", work_item_id="i")
    flow = driver._run(inputs, lambda *_: "job")  # type: ignore[arg-type]
    bundle = _Bundle()
    record_flow(bundle, driver, flow)  # type: ignore[arg-type]
    reads = [(c["status"], c["code"]) for c in driver.trace if c["operation"] == "mission_status"]
    return bundle.files, reads


def test_the_mission_status_read_is_recorded_refused_or_absent_in_the_bundle() -> None:
    view = {"schema_version": "sfx.mission_status.v1", "mission_id": "m"}
    refusal = ApiReply(409, {"sfx.error": {"code": "sfx.mission.state_unreadable"}})

    recorded, reads = _bundle_of(ApiReply(200, {"record": view}), has_mission=True)
    assert recorded["records/mission_status.json"] == view and reads == [(200, None)]

    refused, reads = _bundle_of(refusal, has_mission=True)
    assert "records/mission_status.json" not in refused and "records/mission.json" in refused
    assert reads == [(409, "sfx.mission.state_unreadable")]

    absent, reads = _bundle_of(refusal, has_mission=False)
    assert not {"records/mission.json", "records/mission_status.json"} & set(absent) and reads == []
