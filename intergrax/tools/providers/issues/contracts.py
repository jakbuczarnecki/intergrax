# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.integrations.contracts.issue_tracker import IssueComment, IssueRecord
from pydantic import BaseModel, Field


class IssuesGetIssueInput(BaseModel):
    issue_key: str = Field(..., min_length=1)


class IssuesIssueOutput(IssueRecord):
    pass


class IssuesAddCommentInput(BaseModel):
    issue_key: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)


class IssuesCommentOutput(IssueComment):
    pass


class IssuesSearchInput(BaseModel):
    query: str = Field(..., min_length=1, description="Provider-native query (JQL, etc.).")
    limit: int = Field(default=50, ge=1, le=200)


class IssuesSearchOutput(BaseModel):
    issues: list[IssuesIssueOutput] = Field(default_factory=list)
    total: int = 0


class IssuesCreateIssueInput(BaseModel):
    title: str = Field(..., min_length=1)
    description: str = ""
    labels: list[str] = Field(default_factory=list)


class IssuesCreateIssueOutput(BaseModel):
    issue: IssuesIssueOutput


class IssuesUpdateIssueInput(BaseModel):
    issue_key: str = Field(..., min_length=1)
    status: str = ""
    assignee: str = ""
    summary: str = ""


class IssuesUpdateIssueOutput(BaseModel):
    issue: IssuesIssueOutput
