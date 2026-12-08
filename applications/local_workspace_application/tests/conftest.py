from collections.abc import Iterator

import pytest

from local_workspace_application.tests.lkw_test_composition import close_lkw_test_host_runtimes
from local_workspace_application.tests.otlp_loopback_receiver import otlp_loopback_endpoint  # noqa: F401

# © Artur Czarnecki. All rights reserved.

"""Pytest registration for local-workspace application test support."""

pytest_plugins = ("applications.local_workspace_application.tests._vendor_knowledge_e2e_plugin",)


@pytest.fixture(autouse=True)
def _close_test_host_runtimes() -> Iterator[None]:
    yield
    close_lkw_test_host_runtimes()


# Suites whose operations are accepted on behalf of an authenticated caller (T-IGX-203-A).
_AUTHENTICATED_SUITES = frozenset(
    {
        "test_slack_connected_source_http",
        "test_connected_source_recovery",
        "test_knowledge_intake_foundation",
        "test_managed_file_api",
        "test_managed_file_intake",
        "test_web_url_intake",
        "test_web_url_api",
        "test_web_url_ingestion",
        "test_web_url_end_to_end",
        "test_source_candidate_api",
        "test_source_candidate_intake",
        "test_source_candidate_intake_integration",
    }
)


@pytest.fixture(autouse=True)
def _authenticated_principal(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.module.__name__.rsplit(".", 1)[-1] not in _AUTHENTICATED_SUITES:
        return
    for module in ("service", "knowledge_intake"):
        monkeypatch.setattr(
            f"local_workspace_application.workspaces.{module}.current_request_principal_id",
            lambda: "user-test",
        )
