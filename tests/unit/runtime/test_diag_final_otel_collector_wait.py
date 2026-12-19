# © Artur Czarnecki. All rights reserved.

"""Docker-free proof: collector waits match only fully parsed log records, never raw text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.integration.runtime import diag_final_otel_support as support

pytestmark = pytest.mark.unit


def _line(attrs: dict[str, str]) -> str:
    log_record = {
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()],
    }
    payload = {"resourceLogs": [{"scopeLogs": [{"logRecords": [log_record]}]}]}
    return json.dumps(payload)


def _stack(path: Path) -> support.DiagFinalCollectorStack:
    return support.DiagFinalCollectorStack(
        endpoint="http://127.0.0.1:0",
        output_host_path=path,
        compose_file=path,
    )


def test_partial_line_with_event_id_is_not_a_match() -> None:
    complete = _line({"intergrax.event_id": "evt-1"})
    assert not support.collector_text_has_event_id(complete[:-5], "evt-1")
    assert support.collector_text_has_event_id(complete + "\n", "evt-1")


def test_record_merely_referring_to_event_id_is_not_a_match() -> None:
    other = _line({"intergrax.event_id": "evt-2", "intergrax.cause": "evt-1"})
    assert not support.collector_text_has_event_id(other, "evt-1")


def test_partial_line_with_run_id_is_not_a_match() -> None:
    complete = _line({"intergrax.run_id": "run-1"})
    assert not support.collector_text_has_run_id(complete[:-5], "run-1")
    assert support.collector_text_has_run_id(complete, "run-1")


def test_wait_keeps_waiting_on_partial_line_then_returns_on_completed_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "collector.ndjson"
    complete = _line({"intergrax.event_id": "evt-1"})
    out.write_text(complete[:-5], encoding="utf-8")
    sleeps: list[float] = []

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        out.write_text(complete + "\n", encoding="utf-8")

    monkeypatch.setattr(support.time, "sleep", _fake_sleep)
    text = support.wait_for_collector_event_id(_stack(out), "evt-1", timeout_seconds=30.0)
    assert len(sleeps) == 1
    assert support.collector_text_has_event_id(text, "evt-1")
