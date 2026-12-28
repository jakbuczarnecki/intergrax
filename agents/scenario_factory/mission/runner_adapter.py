# © Artur Czarnecki. All rights reserved.

"""``CandidateRunner`` over the L2 sandbox runner: one run of one candidate's delivered tree.

The runtime is the median case time of the recorded run. The cost is the recorded one when the
owner's usage records priced the run in the mission's currency; otherwise it is not measured,
and the autonomy use then stays ``UNMEASURED``, which admits no further step.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

from ..autonomy import AutonomyGrantService
from ..canonical import canonical_digest
from ..contracts import EngineeringJobOutput, PrincipalRef, ScenarioBlueprint, ScenarioTestPlan
from ..engineering.port import BlueprintApprovalSource
from ..execution import (
    ApprovedPackageRun,
    RecordedSandboxRuns,
    SandboxRuntime,
    SandboxScenarioRunner,
)
from ..persistence import SfxArtifactStore, SfxScope
from .errors import MissionRefused
from .pinned import read_pinned
from .ports import CandidateTrees, CandidateWork, RunMeasurement, SandboxProfiles


class SandboxRuntimes(Protocol):
    """The sandbox runtime composed for one candidate run, or ``None``."""

    def runtime(self, scope: SfxScope, work: CandidateWork) -> SandboxRuntime | None: ...


class SandboxCandidateRunner:
    """Off by default: without a tree, profile and runtime source nothing runs.

    ``run`` is synchronous and must not be called inside a running event loop.
    """

    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        grants: AutonomyGrantService,
        approvals: BlueprintApprovalSource,
        runner: SandboxScenarioRunner,
        contributors: tuple[PrincipalRef, ...],
        currency: str,
        cost_bound_minor: int | None = None,
        trees: CandidateTrees | None = None,
        profiles: SandboxProfiles | None = None,
        runtimes: SandboxRuntimes | None = None,
    ) -> None:
        self._records = records
        self._grants = grants
        self._approvals = approvals
        self._runner = runner
        self._contributors = contributors
        self._currency = currency
        self._cost_bound = cost_bound_minor
        self._trees = trees
        self._profiles = profiles
        self._runtimes = runtimes

    @property
    def currency(self) -> str:
        return self._currency

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None:
        return self._cost_bound

    def run(self, scope: SfxScope, work: CandidateWork, output: EngineeringJobOutput) -> RunMeasurement:
        order = work.order
        tree = None if self._trees is None else self._trees.tree(scope, work)
        profile = None if self._profiles is None else self._profiles.profile(scope, work)
        runtime = None if self._runtimes is None else self._runtimes.runtime(scope, work)
        if tree is None or profile is None or runtime is None:
            raise MissionRefused("run_unavailable", "no delivered tree, sandbox profile or runtime")
        grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        approval = self._approvals.resolve_approval(
            tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, approval_ref=grant.envelope.approval_ref
        )
        if approval is None:
            raise MissionRefused("approval_unavailable", "the blueprint approval of the grant is not recorded")
        run_key = canonical_digest([order.mission_id, work.candidate_id]).removeprefix("sha256:")
        result = asyncio.run(
            self._runner.run(
                scope,
                ApprovedPackageRun(
                    run_id=f"sfx-run-{run_key}",
                    blueprint=read_pinned(self._records, scope, order.blueprint_ref, ScenarioBlueprint),
                    test_plan=read_pinned(self._records, scope, order.test_plan_ref, ScenarioTestPlan),
                    approval=approval,
                    contributors=self._contributors,
                    sandbox_profile=profile,
                    package=output,
                    package_root=tree.root,
                    result_label=None,
                ),
                runtime,
            )
        )
        record = RecordedSandboxRuns(self._records).get(scope, result.scenario_id, result.run_id)
        if record is None or record.run != result:
            return RunMeasurement(result=result, runtime_ms_p50=None, cost_minor=None)
        measured = record.measurements
        return RunMeasurement(
            result=result,
            runtime_ms_p50=measured.latency_p50_ms,
            cost_minor=measured.cost_minor_units if measured.currency == self._currency else None,
        )
