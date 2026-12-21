# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from pydantic import BaseModel, Field


class PlatformGetSecretInput(BaseModel):
    path: str = Field(..., min_length=1)
    version: str | None = None


class PlatformGetSecretOutput(BaseModel):
    """Existence result only: the raw secret value is never part of a tool result (FRZ-SEC-03)."""

    path: str
    version: str | None = None
    present: bool


class PlatformPutSecretInput(BaseModel):
    path: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)


class PlatformPutSecretOutput(BaseModel):
    path: str
    stored: bool = True


class PlatformDeleteSecretInput(BaseModel):
    path: str = Field(..., min_length=1)


class PlatformDeleteSecretOutput(BaseModel):
    path: str
    deleted: bool = True


class PlatformEvaluateFeatureFlagInput(BaseModel):
    flag_key: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    user_id: str = ""


class PlatformFeatureFlagOutput(BaseModel):
    key: str
    enabled: bool
    variant: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)


class PlatformGetWorkflowRunInput(BaseModel):
    run_id: str = Field(..., min_length=1)


class PlatformWorkflowRunOutput(BaseModel):
    id: str
    name: str = ""
    status: str = ""
    conclusion: str = ""
    url: str = ""


class PlatformListCheckSuitesInput(BaseModel):
    ref: str = Field(..., min_length=1, description="Git ref (branch, tag, or commit sha).")
    limit: int = Field(default=20, ge=1, le=100)


class PlatformCheckSuiteOutput(BaseModel):
    id: str
    name: str = ""
    status: str = ""
    conclusion: str = ""
    url: str = ""


class PlatformListCheckSuitesOutput(BaseModel):
    ref: str
    suites: list[PlatformCheckSuiteOutput] = Field(default_factory=list)
    total: int = 0


class PlatformListWorkflowRunsInput(BaseModel):
    workflow_id: str = Field(default="", description="Optional workflow identifier filter.")
    ref: str = Field(default="", description="Optional git ref filter (branch/tag/sha).")
    limit: int = Field(default=20, ge=1, le=100)


class PlatformListWorkflowRunsOutput(BaseModel):
    runs: list[PlatformWorkflowRunOutput] = Field(default_factory=list)
    total: int = 0


class PlatformCancelWorkflowRunInput(BaseModel):
    run_id: str = Field(..., min_length=1)
