# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05 (INV-27): a refused, repeated or concurrent answer over HTTP cannot act on a paused task."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from tests.unit.runtime.human import test_afs_w7_05_late_approval_routes as late_routes
from tests.unit.runtime.human.test_afs_w7_05_late_approval_routes import (
    _HEADERS,
    _HOSTS,
    _KEY,
    _ROUTES,
    _Paused,
)

pytestmark = pytest.mark.unit


class _Observed:
    """A paused task together with the continuation authority of the loop that paused it."""

    def __init__(self, tmp_path: Path, triggers: frozenset[str]) -> None:
        loops = []
        real_build = late_routes.build_host_task_execution

        def _build(loop, **kwargs):
            loops.append(loop)
            return real_build(loop, **kwargs)

        with patch.object(late_routes, "build_host_task_execution", _build):
            self.paused = _Paused(tmp_path, orchestration_triggers=triggers)
        self._continuations = loops[0]._execution_continuation_state_store._by_id
        assert self._continuations

    def state(self) -> tuple[object, ...]:
        paused = self.paused
        checkpoint = paused.store.get_latest(paused.task_id, "t1")
        assert checkpoint is not None
        return (
            dict(self._continuations),
            checkpoint.model_dump(mode="json"),
            len(paused.store.list_for_task(paused.task_id, "t1")),
            paused.persisted(),
        )


def _say(paused: _Paused, route: str, verdict: str, **kwargs: float):
    answer = verdict if route == "debug" else {"verdict": verdict}
    return paused.answer(route, answer, offset_seconds=kwargs.get("offset_seconds", -30))


def _authenticate(paused: _Paused, tenant_id: str) -> None:
    paused.client.app.state.harness_auth = HarnessAuthState(
        resolved_api_key=_KEY,
        api_key_principal_tenant_id=tenant_id,
        api_key_principal_service_id="svc",
    )


def _foreign_answer(paused: _Paused, route: str, tenant_id: str):
    """Answer as a principal of tenant ``t2`` naming ``tenant_id`` on the request."""
    if route == "debug":
        return paused.client.post(
            f"/debug/tasks/{paused.task_id}/human-response",
            params={"tenant": tenant_id},
            headers=_HEADERS,
            json={"response": "approve"},
        )
    return paused.client.post(
        f"/v1/tasks/{paused.task_id}/resume",
        headers=_HEADERS,
        json={
            "resume_token": paused.resume_token,
            "tenant_id": tenant_id,
            "mutation_id": "m1",
            "operator_input": {"verdict": "approve"},
        },
    )


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize(
    ("route", "verdict", "offset", "status_code"),
    [
        pytest.param("resume", "approve", 1, 409, id="resume-409-late"),
        pytest.param("debug", "approve", 1, 409, id="debug-409-late"),
        pytest.param("resume", "banana", -30, 422, id="resume-422-unusable"),
        pytest.param("debug", "banana", -30, 422, id="debug-422-unusable"),
    ],
)
def test_refused_answer_changes_neither_continuation_nor_checkpoint(
    tmp_path: Path, triggers: frozenset[str], route: str, verdict: str, offset: float, status_code: int
) -> None:
    observed = _Observed(tmp_path, triggers)
    before = observed.state()

    response = _say(observed.paused, route, verdict, offset_seconds=offset)

    assert response.status_code == status_code, response.text
    assert observed.state() == before
    assert observed.paused.agent.effects == []


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("named_tenant", ["t1", "t2"], ids=["names-the-owner", "names-itself"])
@pytest.mark.parametrize("route", _ROUTES)
def test_principal_of_another_tenant_cannot_answer_the_task(
    tmp_path: Path, triggers: frozenset[str], route: str, named_tenant: str
) -> None:
    observed = _Observed(tmp_path, triggers)
    paused = observed.paused
    before = observed.state()
    _authenticate(paused, "t2")

    with paused._clock(-30):
        response = _foreign_answer(paused, route, named_tenant)

    assert 400 <= response.status_code < 500, response.text
    assert observed.state() == before
    assert paused.agent.effects == []

    _authenticate(paused, "t1")
    assert _say(paused, route, "approve").status_code == 200
    assert len(paused.agent.effects) == 1


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("route", _ROUTES)
def test_timely_rejection_runs_no_effect_and_cannot_be_turned_into_an_approval(
    tmp_path: Path, triggers: frozenset[str], route: str
) -> None:
    observed = _Observed(tmp_path, triggers)
    paused = observed.paused

    response = _say(paused, route, "reject")

    assert response.status_code == 200, response.text
    assert response.json()["state"] == "failed"
    assert paused.agent.effects == []
    assert RuntimeEventType.TASK_COMPLETED not in paused.persisted()
    before = observed.state()

    assert _say(paused, route, "approve").status_code >= 400
    assert observed.state() == before
    assert paused.agent.effects == []


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("second_verdict", ["approve", "reject"])
@pytest.mark.parametrize("route", _ROUTES)
def test_second_answer_after_the_approved_run_finished_adds_nothing(
    tmp_path: Path, triggers: frozenset[str], route: str, second_verdict: str
) -> None:
    observed = _Observed(tmp_path, triggers)
    paused = observed.paused
    assert _say(paused, route, "approve").status_code == 200
    before = observed.state()

    response = _say(paused, route, second_verdict)

    assert response.status_code >= 400, response.text
    assert observed.state() == before
    assert len(paused.agent.effects) == 1


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(("debug", "approve"), ("debug", "approve"), id="same-answer"),
        pytest.param(("resume", "approve"), ("debug", "approve"), id="same-answer-other-route"),
        pytest.param(("debug", "approve"), ("resume", "reject"), id="reject-during-approval"),
        pytest.param(("resume", "reject"), ("debug", "approve"), id="approve-during-rejection"),
    ],
)
def test_second_answer_while_the_first_is_in_flight_is_refused(
    tmp_path: Path, triggers: frozenset[str], first: tuple[str, str], second: tuple[str, str]
) -> None:
    observed = _Observed(tmp_path, triggers)
    paused = observed.paused
    held, release = threading.Event(), threading.Event()
    real_publish = RuntimeEventBus.publish

    async def _publish(bus: RuntimeEventBus, event: RuntimeEvent) -> None:
        if not held.is_set():
            held.set()
            assert release.wait(30)
        await real_publish(bus, event)

    with (
        paused._clock(-30),
        patch.object(_Paused, "_clock", lambda self, offset_seconds: nullcontext()),
        patch.object(RuntimeEventBus, "publish", _publish),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        winner = pool.submit(_say, paused, *first)
        try:
            assert held.wait(30)
            in_flight = observed.state()
            refused = pool.submit(_say, paused, *second).result(30)
            after_refusal = observed.state()
            effects_after_refusal = list(paused.agent.effects)
        finally:
            release.set()
        accepted = winner.result(60)

    assert refused.status_code == 409, refused.text
    assert after_refusal == in_flight
    assert effects_after_refusal == []
    assert accepted.status_code == 200, accepted.text
    approved = first[1] == "approve"
    assert accepted.json()["state"] == ("completed" if approved else "failed")
    assert len(paused.agent.effects) == (1 if approved else 0)
    unwanted = RuntimeEventType.TASK_FAILED if approved else RuntimeEventType.TASK_COMPLETED
    assert unwanted not in paused.persisted()
