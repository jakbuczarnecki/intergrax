# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Low-level GitLab openers — httpx only here."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from intergrax.integrations.contracts.issue_tracker import IssueTracker
from intergrax.integrations.providers.issue_tracker.gitlab.adapter import _GitLabIssueTracker
from intergrax.integrations.providers.issue_tracker.gitlab.client import GitLabRestClient
from intergrax.integrations.providers.issue_tracker.gitlab.config import (
    DEFAULT_TIMEOUT_SECONDS,
    GitLabIntegrationConfig,
)
from intergrax.integrations.providers.issue_tracker.gitlab.integration import GitlabIssueTrackerIntegration


def _create_http_client(config: GitLabIntegrationConfig) -> Any:
    from intergrax.utils.egress_http_clients import build_egress_client

    timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    return build_egress_client(
        base_url=config.api_base_url,
        headers={"PRIVATE-TOKEN": config.token, "Accept": "application/json"},
        timeout=timeout,
    )


def open_gitlab_rest_client(
    config: GitLabIntegrationConfig,
    *,
    http_client: Any | None = None,
    http_client_factory: Callable[[GitLabIntegrationConfig], Any] | None = None,
) -> GitLabRestClient:
    if http_client is None:
        factory = http_client_factory or _create_http_client
        http_client = factory(config)
    return GitLabRestClient(config, http_client=http_client)


def open_gitlab_issue_tracker(
    config: GitLabIntegrationConfig,
    *,
    implementation: IssueTracker | None = None,
    client: GitLabRestClient | None = None,
    http_client: Any | None = None,
    http_client_factory: Callable[[GitLabIntegrationConfig], Any] | None = None,
) -> IssueTracker:
    if implementation is not None:
        return implementation
    rest_client = client or open_gitlab_rest_client(
        config,
        http_client=http_client,
        http_client_factory=http_client_factory,
    )
    return GitlabIssueTrackerIntegration.from_client(_GitLabIssueTracker(rest_client))
