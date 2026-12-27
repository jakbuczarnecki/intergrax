# © Artur Czarnecki. All rights reserved.

"""``CandidateGates`` over the safety gate service and the recorded verdicts."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from ..contracts import EngineeringJobOutput
from ..persistence import SfxScope
from ..safety import GateRequest, RecordedSafetyGates, SafetyGateService
from .errors import MissionRefused
from .ports import CandidateTrees, CandidateWork, SandboxProfiles


class SafetyCandidateGates:
    """Off by default: without a tree source nothing is judged and nothing is recorded."""

    def __init__(
        self,
        *,
        service: SafetyGateService,
        verdicts: RecordedSafetyGates,
        trees: CandidateTrees | None = None,
        profiles: SandboxProfiles | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._service = service
        self._verdicts = verdicts
        self._trees = trees
        self._profiles = profiles
        self._clock = clock

    def record(self, scope: SfxScope, work: CandidateWork, output: EngineeringJobOutput) -> None:
        tree = None if self._trees is None else self._trees.tree(scope, work)
        if tree is None:
            raise MissionRefused("tree_unavailable", "the delivered tree of this candidate is not available")
        report = self._service.judge(
            GateRequest(
                workspace_root=tree.root,
                tree_root=tree.root,
                expected_tree_digest=output.generated_tree_digest,
                sandbox_profile=None if self._profiles is None else self._profiles.profile(scope, work),
                declared_files=tree.declared_files,
            )
        )
        self._verdicts.record(
            scope,
            report,
            package_tree_digest=output.generated_tree_digest,
            scenario_id=work.order.scenario_id,
            work_item_id=work.order.work_item_id,
            created_by=work.order.actor,
            created_at=self._clock().isoformat(),
        )
