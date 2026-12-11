# © Artur Czarnecki. All rights reserved.

"""ECS-S1-12: the strict GCA host composes post-run governance from its own authorities."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest
from intergrax.runtime.governance.policy_actions import (
    AlertingPolicyAction,
    BlockingPolicyAction,
    LoggingPolicyAction,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    StrictHttpInvocationQualFixture,
    assert_no_leaked_owned_strict_http_invocation_sessions,
    close_registered_owned_strict_http_invocation_sessions,
    strict_http_qualification_asgi_lifespan,
)

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _close_owned_sessions() -> Generator[None, None, None]:
    assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    close_registered_owned_strict_http_invocation_sessions()


@dataclass(frozen=True)
class _Host:
    fixture: StrictHttpInvocationQualFixture
    loop: NexusLoop
    root: Path


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[_Host, None, None]:
    loops: list[NexusLoop] = []
    construct = NexusLoop.__init__

    def _observe(self: NexusLoop, *args: object, **kwargs: object) -> None:
        construct(self, *args, **kwargs)  # type: ignore[arg-type]
        loops.append(self)

    monkeypatch.setattr(NexusLoop, "__init__", _observe)
    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch, tmp_path, revision_id="rev-ecs-s1-12", default_agent_id="external_contractor_adapter"
    )
    with strict_http_qualification_asgi_lifespan(fixture):
        governed = [loop for loop in loops if loop.post_run_governance is not None]
        assert len(governed) == 1
        yield _Host(fixture=fixture, loop=governed[0], root=tmp_path)


def test_governance_reads_the_same_instances_the_host_loop_writes(host: _Host) -> None:
    binding = host.loop.post_run_governance
    assert binding is not None
    service = binding.governance_service
    engine = service.guard._replay._engine  # type: ignore[attr-defined]
    host_trace_store = host.fixture.app.state.harness_runtime.observability.trace_store

    assert host.loop.trace_store is host_trace_store
    assert engine._trace_store._reader is host.loop.trace_store
    assert engine._run_store is binding.run_record_store


def test_host_composes_actions_and_history_window(host: _Host) -> None:
    binding = host.loop.post_run_governance
    assert binding is not None
    guard = binding.governance_service.guard  # type: ignore[attr-defined]

    assert [type(action) for action in guard._actions] == [
        LoggingPolicyAction,
        AlertingPolicyAction,
        BlockingPolicyAction,
    ]
    assert guard._history_window == 20


def test_foreign_tenant_fails_at_run_record_write_and_writes_no_metric(host: _Host) -> None:
    binding = host.loop.post_run_governance
    assert binding is not None

    reason = binding.failure_reason(
        tenant_id=f"{host.fixture.tenant_id}-foreign",
        run_id="run-foreign",
        agent_id="external_contractor_adapter",
        started_at=1.0,
        status="completed",
        final_answer="ok",
    )

    assert reason == "post-run governance: run record save failed: ReplayStoreTenantMismatchError"
    paths = support.strict_post_run_governance_settings_fields(host.root)
    with sqlite3.connect(paths["post_run_governance_run_record_db_path"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM replay_run_records").fetchone() == (0,)
    with sqlite3.connect(paths["post_run_governance_metrics_db_path"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM execution_metrics").fetchone() == (0,)
