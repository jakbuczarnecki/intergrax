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
    FlowResult,
    HttpTransport,
    HumanStep,
    HumanUnavailable,
    StudioDriver,
)
from .oracle import OracleResult, judged
from .preconditions import missing_preconditions
from .run_bundle import RunBundle, RunBundleRefused, TreeState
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
