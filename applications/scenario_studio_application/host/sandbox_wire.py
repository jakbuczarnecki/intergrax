# © Artur Czarnecki. All rights reserved.

"""What the host and its sandbox child exchange: typed, size-limited JSON, never pickle.

Both sides derive the runtime posture from the same function, so the child can refuse to run
when the composition it built is not the one the host admitted. This module is imported by the
child, so it must stay free of host settings and stores.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from intergrax.applications._shared.cost_wiring import wire_application_cost
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import CostProfile
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

#: Holds one case input of ``testplan.MAX_CASE_INPUT_BYTES`` after both JSON encodings.
MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_EVENTS = 1000
RUNTIME_MODE = "lab"

#: The child writes this line before it loads any package code, then waits for ``GO_FILE``
#: in its run directory. The host reads it only until it writes that file.
READY_LINE = b"sfx.sandbox.ready\n"
GO_FILE = "go"
GO_WAIT_SECONDS = 60

#: Every name the child process may find in its environment; the host sets no other one.
CHILD_ENVIRONMENT_NAMES = frozenset(
    {"SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LC_CTYPE", "__PYVENV_LAUNCHER__"}
)


class _Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RuntimePosture(_Wire):
    """The members of a composition that admission reads."""

    tenant_id: str
    runtime_mode: str
    max_llm_calls: int | None
    max_tool_calls: int | None
    max_total_tokens: int | None
    aborts_on_budget: bool


class ChildBudget(_Wire):
    max_llm_calls: int
    max_tool_calls: int
    max_total_tokens: int


class ChildRequest(_Wire):
    schema_version: Literal["sfx.sandbox_child_request.v1"] = "sfx.sandbox_child_request.v1"
    tenant_id: str
    #: A private copy of the delivered tree, verified against the job record by the host.
    package_root: str
    package_id: str
    budget: ChildBudget
    expected: RuntimePosture
    user_id: str
    message: str
    task_id: str


class ChildAnswer(_Wire):
    outcome: Literal["ANSWERED"] = "ANSWERED"
    environment_names: tuple[str, ...]
    posture: RuntimePosture
    task_id: str
    run_id: str
    state: str
    answer: str
    started_at: float
    finished_at: float
    events: tuple[dict[str, Any], ...] = Field(max_length=MAX_EVENTS)
    trace_events: tuple[dict[str, Any], ...] = Field(max_length=MAX_EVENTS)


class ChildFailure(_Wire):
    """The child ran no case, or the case did not end with a task result. No message text."""

    outcome: Literal["FAILED"] = "FAILED"
    environment_names: tuple[str, ...]
    reason: Literal["REQUEST", "MISMATCH", "PACKAGE", "POLICY", "ENVIRONMENT", "OVERSIZED", "ERROR"]
    error_type: str = ""
    #: The platform's own code of the failure, where it has one; never its message.
    detail_code: str = Field(default="", max_length=200)


CHILD_RESPONSE: TypeAdapter[ChildAnswer | ChildFailure] = TypeAdapter(
    Annotated[ChildAnswer | ChildFailure, Field(discriminator="outcome")]
)


def scenario_environment(package_id: str, budget: ChildBudget) -> ApplicationEnvironmentProfile:
    """The platform LAB profile with the run budget of the sandbox profile, aborting on excess."""
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"{package_id}.lab")
    cost = CostProfile(
        budget_enforcement_enabled=True,
        enforcement_mode="abort",
        max_llm_calls=budget.max_llm_calls,
        max_tool_calls=budget.max_tool_calls,
        max_total_tokens=budget.max_total_tokens,
    )
    environment.governance = environment.governance.model_copy(update={"cost": cost})
    return environment


def posture_of(environment: ApplicationEnvironmentProfile, *, tenant_id: str, runtime_mode: str) -> RuntimePosture:
    cost = wire_application_cost(environment)
    budget = cost.run_budget
    return RuntimePosture(
        tenant_id=tenant_id,
        runtime_mode=runtime_mode,
        max_llm_calls=None if budget is None else budget.max_llm_calls,
        max_tool_calls=None if budget is None else budget.max_tool_calls,
        max_total_tokens=None if budget is None else budget.max_total_tokens,
        aborts_on_budget=cost.budget_policy is not None and cost.profile.enforcement_mode == "abort",
    )
