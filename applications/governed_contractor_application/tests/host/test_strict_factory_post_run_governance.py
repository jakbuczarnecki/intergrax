# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict GCA factory wires post-run governance into the host loop (T-IGX-184-A)."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.harness_host_orchestration_topology_wiring import (
    HarnessHostOrchestrationTopologyReliabilityCompositionError,
)
from starlette.testclient import TestClient
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support

from governed_contractor_application.host import factory

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def _owned_strict_sessions() -> None:
    support.assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    support.close_registered_owned_strict_http_invocation_sessions()


@pytest.mark.parametrize(
    "missing",
    [
        "post_run_governance_trace_db_path",
        "post_run_governance_run_record_db_path",
        "post_run_governance_metrics_db_path",
        "post_run_replay_policy_config",
        "post_run_history_policy_config",
    ],
)
def test_strict_factory_fails_closed_without_post_run_governance_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: str,
) -> None:
    complete = support.strict_post_run_governance_settings_fields

    def _incomplete(root: Path) -> dict[str, object]:
        return {name: value for name, value in complete(root).items() if name != missing}

    monkeypatch.setattr(support, "strict_post_run_governance_settings_fields", _incomplete)
    # The strict ASGI factory closes the session itself when composition fails.
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)
    expected = missing.replace("post_run_governance_trace_db_path", "trace_db_path")
    with pytest.raises(HarnessHostOrchestrationTopologyReliabilityCompositionError, match=expected):
        support.build_strict_http_invocation_qual_fixture(
            monkeypatch,
            tmp_path,
            revision_id="rev-t184-missing-input",
        )


def test_strict_factory_hands_durable_post_run_binding_to_the_host_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "t184-synthetic-qualification-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    captured: list[dict[str, object]] = []
    build = factory.build_harness_host_runtime

    def _capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs)
        return build(*args, **kwargs)

    monkeypatch.setattr(factory, "build_harness_host_runtime", _capture)
    # The ASGI lifespan below closes the session.
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)

    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-t184-wired",
        default_agent_id="external_contractor_adapter",
    )
    # Running the ASGI lifespan once releases the host runtime's non-daemon threads.
    with TestClient(fixture.app):
        pass

    paths = support.strict_post_run_governance_settings_fields(tmp_path)
    serving = [call for call in captured if call["post_run_governance"] is not None]
    assert serving
    assert serving[-1]["trace_db_path"] == paths["post_run_governance_trace_db_path"]
    assert paths["post_run_governance_run_record_db_path"].is_file()
