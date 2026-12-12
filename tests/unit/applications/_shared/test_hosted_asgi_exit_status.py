# © Artur Czarnecki. All rights reserved.

"""A hosted run maps to a process exit status: only a clean stop is zero."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.applications._shared.hosted_asgi_exit_status import hosted_run_exit_code, raise_on_failed_hosted_run
from intergrax.hosting import (
    HostedApplicationExitKind,
    HostedApplicationExitRecord,
    HostedApplicationLifecycleState,
    HostedApplicationSupervisorResult,
)

pytestmark = [pytest.mark.unit]


def _result(kind: HostedApplicationExitKind, *, restart_exhausted: bool = False) -> HostedApplicationSupervisorResult:
    return HostedApplicationSupervisorResult(
        application_id="app",
        profile_digest="p",
        definition_digest="d",
        final_exit=HostedApplicationExitRecord(
            exit_kind=kind,
            retryable=False,
            reason_code=kind.value,
            application_id="app",
            instance_id="01TESTHOSTEDEXITSTATUSINSTANCE",
            profile_digest="p",
            terminal_lifecycle_state=HostedApplicationLifecycleState.STOPPED,
            occurred_at=datetime(2026, 7, 16, 12, 0, tzinfo=UTC),
        ),
        restart_exhausted=restart_exhausted,
    )


def test_clean_stop_is_zero() -> None:
    result = _result(HostedApplicationExitKind.CLEAN_STOP)

    assert hosted_run_exit_code(result) == 0
    raise_on_failed_hosted_run(result)


def test_restart_exhaustion_is_non_zero_even_after_a_clean_final_exit() -> None:
    with pytest.raises(SystemExit) as exited:
        raise_on_failed_hosted_run(_result(HostedApplicationExitKind.CLEAN_STOP, restart_exhausted=True))

    assert exited.value.code == 1


def test_instance_conflict_is_two() -> None:
    assert hosted_run_exit_code(_result(HostedApplicationExitKind.INSTANCE_CONFLICT)) == 2


@pytest.mark.parametrize(
    "kind", [kind for kind in HostedApplicationExitKind if kind not in {HostedApplicationExitKind.CLEAN_STOP}]
)
def test_every_other_exit_kind_is_non_zero(kind: HostedApplicationExitKind) -> None:
    assert hosted_run_exit_code(_result(kind)) != 0
