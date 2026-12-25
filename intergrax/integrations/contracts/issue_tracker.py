# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Issue tracker integration contract (§7.1.2, Phase M.6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class IssueRecord(BaseModel):
    """Normalized issue row for agent tools and Tier-3 composition."""

    key: str
    summary: str
    description: str = ""
    status: str = ""
    assignee: str | None = None
    url: str = ""


class IssueComment(BaseModel):
    id: str
    body: str
    author: str | None = None


class IssueSearchResult(BaseModel):
    issues: Sequence[IssueRecord] = Field(default_factory=list)
    total: int = 0


@runtime_checkable
class IssueTracker(Protocol):
    """
    Backend-agnostic issue tracker facade.

    Implementations: jira, azure_devops, github, linear, …
    """

    def get_issue(self, issue_key: str) -> IssueRecord:
        """Fetch a single issue by key (e.g. ``PROJ-123``)."""

    def add_comment(self, issue_key: str, body: str) -> IssueComment:
        """Append a comment to an issue."""

    def search_issues(self, query: str, *, limit: int = 50) -> IssueSearchResult:
        """Search issues using provider-native query language."""


@runtime_checkable
class IssueCreator(Protocol):
    """Optional create capability for issue tracker backends (GitLab, GitHub, …)."""

    def create_issue(
        self,
        *,
        title: str,
        description: str = "",
        labels: Sequence[str] | None = None,
    ) -> IssueRecord:
        """Create a new issue and return the normalized record."""


@runtime_checkable
class IssueUpdater(Protocol):
    """Optional update capability for issue tracker backends."""

    def update_issue(
        self,
        issue_key: str,
        *,
        status: str | None = None,
        assignee: str | None = None,
        summary: str | None = None,
    ) -> IssueRecord:
        """Update issue fields and return the normalized record."""
