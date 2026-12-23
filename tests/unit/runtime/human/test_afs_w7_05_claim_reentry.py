# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05: a fault after an answer is claimed leaves the same approver able to repeat it."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.continuation.persistence import (
    build_durable_export_payload_from_maps,
    restore_durable_continuation_backing,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import HumanApprovalResolutionError
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.nexus.orchestration.intake_runner import NexusIntakeRunner
from tests.unit.runtime.human import test_afs_w7_05_late_approval_routes as late_routes
from tests.unit.runtime.human.test_afs_w7_05_late_approval_routes import _ENTRIES, _HOSTS, _Paused

pytestmark = pytest.mark.unit

_NOTIFICATION = 0
_APPROVE, _REJECT, _ESCALATE = (
    HumanResponseVerdict.APPROVE,
    HumanResponseVerdict.REJECT,
    HumanResponseVerdict.ESCALATE,
)


@contextmanager
def _one_fault(paused: _Paused, point: int) -> Iterator[list[str]]:
    """Fail once: the ``point``-th event append after admission, or the resume notification."""
    fired: list[str] = []
    seen = {"admitted": False, "appends": 0}
    real_admit = NexusIntakeRunner.admit_human_answer
    real_append = type(paused.events).append
    real_notify = LoggingNotificationAdapter.notify

    def _admit(runner, task):
        claimed = real_admit(runner, task)
        seen["admitted"] = claimed is not None
        return claimed

    def _fail(label: str) -> None:
        fired.append(label)
        raise OSError("injected outage")

    def _append(store, event, **kwargs):
        if seen["admitted"] and not fired and point != _NOTIFICATION:
            seen["appends"] += 1
            if seen["appends"] == point:
                _fail(event.event_type.value)
        return real_append(store, event, **kwargs)

    async def _notify(adapter, message):
        if seen["admitted"] and not fired and point == _NOTIFICATION:
            _fail(message.subject)
        await real_notify(adapter, message)

    with (
        patch.object(NexusIntakeRunner, "admit_human_answer", _admit),
        patch.object(type(paused.events), "append", _append),
        patch.object(LoggingNotificationAdapter, "notify", _notify),
    ):
        yield fired


def _send(paused: _Paused, entry: str, verdict: HumanResponseVerdict) -> str:
    """The outcome: final task state, ``refused``, or ``failed-<cause>``."""
    if entry == "host":
        try:
            return paused.execute(verdict, offset_seconds=-30).state.value
        except HumanApprovalResolutionError:
            return "refused"
        except Exception:  # the injected outage, wrapped by whichever boundary it crossed
            return "failed-fault"
    value = verdict.value
    response = paused.answer(entry, value if entry == "debug" else {"verdict": value}, offset_seconds=-30)
    if response.status_code == 200:
        return response.json()["state"]
    return "refused" if response.status_code == 409 else f"failed-{response.status_code}"


def _faulted(paused: _Paused, entry: str, verdict: HumanResponseVerdict, point: int) -> None:
    with _one_fault(paused, point) as fired:
        assert _send(paused, entry, verdict).startswith("failed")
    assert fired
    assert paused.agent.effects == []


def _assert_refused_without_a_trace(paused: _Paused, entry: str, verdict: HumanResponseVerdict) -> None:
    recorded = paused.persisted()
    assert _send(paused, entry, verdict) == "refused"
    assert paused.persisted() == recorded


# Past the claim nothing is repeated: an approval is resumed before its second event, and the
# fourth event of a rejection follows its recorded outcome.
_REPAIRABLE = [
    *[pytest.param(_APPROVE, point, id=f"approve-{point}") for point in (_NOTIFICATION, 1)],
    *[pytest.param(_REJECT, point, id=f"reject-{point}") for point in (_NOTIFICATION, 1, 2, 3)],
]


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize(("verdict", "point"), _REPAIRABLE)
def test_same_answer_after_a_fault_finishes_the_task_once(
    tmp_path: Path, triggers: frozenset[str], entry: str, verdict: HumanResponseVerdict, point: int
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=triggers)
    _faulted(paused, entry, verdict, point)

    outcome = _send(paused, entry, verdict)

    assert outcome == ("completed" if verdict is _APPROVE else "failed")
    assert len(paused.agent.effects) == (1 if verdict is _APPROVE else 0)
    _assert_refused_without_a_trace(paused, entry, verdict)
    assert len(paused.agent.effects) == (1 if verdict is _APPROVE else 0)


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize(("verdict", "point"), [(_APPROVE, 2), (_APPROVE, 3), (_APPROVE, 4), (_REJECT, 4)])
def test_run_past_its_claim_is_not_repeated(
    tmp_path: Path, entry: str, verdict: HumanResponseVerdict, point: int
) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, entry, verdict, point)

    _assert_refused_without_a_trace(paused, entry, verdict)
    assert paused.agent.effects == []


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize(("first", "second"), [(_APPROVE, _REJECT), (_REJECT, _APPROVE), (_APPROVE, _ESCALATE)])
def test_another_verdict_after_a_fault_is_refused(
    tmp_path: Path, entry: str, first: HumanResponseVerdict, second: HumanResponseVerdict
) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, entry, first, 1)

    _assert_refused_without_a_trace(paused, entry, second)
    assert paused.agent.effects == []


@pytest.mark.parametrize(
    "change",
    [{"user_id": "other"}, {"auth_subject": "other"}, {"principal_type": "service"}, {"tenant_id": "t2"}],
    ids=["user", "subject", "principal-type", "tenant"],
)
def test_another_approver_after_a_fault_is_refused(tmp_path: Path, change: dict[str, str]) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, "host", _APPROVE, 1)
    other = local_development_approver_evidence(tenant_id="t1").model_copy(update=change)
    recorded = paused.persisted()

    with patch.object(late_routes, "local_development_approver_evidence", lambda **_: other):
        assert _send(paused, "host", _APPROVE) == "refused"

    assert paused.persisted() == recorded
    assert paused.agent.effects == []
    assert _send(paused, "host", _APPROVE) == "completed"
    assert len(paused.agent.effects) == 1


def test_repeat_after_the_deadline_is_refused(tmp_path: Path) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, "debug", _APPROVE, 1)

    assert paused.approve("debug", offset_seconds=1).status_code == 409
    assert paused.agent.effects == []


def test_two_identical_repeats_run_the_effect_once(tmp_path: Path) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, "debug", _APPROVE, 1)

    with (
        paused._clock(-30),
        patch.object(_Paused, "_clock", lambda self, offset_seconds: nullcontext()),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        outcomes = list(pool.map(lambda _: _send(paused, "debug", _APPROVE), range(2)))

    assert sorted(outcomes) == ["completed", "refused"]
    assert len(paused.agent.effects) == 1


@pytest.mark.parametrize("entry", _ENTRIES)
def test_completed_escalation_is_not_repeated(tmp_path: Path, entry: str) -> None:
    paused = _Paused(tmp_path)
    assert _send(paused, entry, _ESCALATE) == "waiting_for_human"

    _assert_refused_without_a_trace(paused, entry, _ESCALATE)


@pytest.mark.parametrize("entry", _ENTRIES)
def test_escalation_can_be_repeated_after_a_fault(tmp_path: Path, entry: str) -> None:
    paused = _Paused(tmp_path)
    _faulted(paused, entry, _ESCALATE, 1)

    assert _send(paused, entry, _ESCALATE) == "waiting_for_human"
    _assert_refused_without_a_trace(paused, entry, _ESCALATE)


def test_token_only_resume_after_an_escalation_is_a_clean_conflict(tmp_path: Path) -> None:
    """Holds for hosts with an orchestration trigger (DF-114)."""
    paused = _Paused(tmp_path)
    assert _send(paused, "debug", _ESCALATE) == "waiting_for_human"
    recorded = paused.persisted()

    response = paused.answer("resume", {}, offset_seconds=-30)

    assert response.status_code == 409, response.text
    assert paused.persisted() == recorded
    assert RuntimeEventType.TASK_FAILED not in recorded


@pytest.mark.parametrize("stored_without_approver", [True, False], ids=["old-snapshot", "new-snapshot"])
def test_stored_snapshot_keeps_or_lacks_the_approver(tmp_path: Path, stored_without_approver: bool) -> None:
    paused = _Paused(tmp_path)
    real_admit = NexusIntakeRunner.admit_human_answer
    stores: list[object] = []

    def _admit(runner, task):
        stores.append(runner.hitl_continuation.port)
        return real_admit(runner, task)

    with patch.object(NexusIntakeRunner, "admit_human_answer", _admit):
        _faulted(paused, "debug", _APPROVE, 1)
    store = stores[0]._store
    ((continuation_id, claimed),) = store._by_id.items()
    payload = build_durable_export_payload_from_maps({continuation_id: claimed}, {})
    if stored_without_approver:
        del payload["records"][continuation_id]["approver"]
    restored = restore_durable_continuation_backing(payload)._by_id[continuation_id]
    assert claimed.approver is not None and claimed.approver.tenant_id == "t1"
    expected = None if stored_without_approver else claimed.approver
    assert restored.approver == expected
    store._by_id[continuation_id] = restored

    if stored_without_approver:
        _assert_refused_without_a_trace(paused, "debug", _APPROVE)
    else:
        assert _send(paused, "debug", _APPROVE) == "completed"
    assert len(paused.agent.effects) == (0 if stored_without_approver else 1)
