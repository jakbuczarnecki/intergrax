# © Artur Czarnecki. All rights reserved.

"""The follow-up of a completed scheduled diagnosis: the recorded run is taken into the portfolio."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment.errors import DeploymentRefused
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.portfolio import PortfolioService
from agents.scenario_factory.services.errors import SfxError


@dataclass(frozen=True, slots=True)
class DiagnosisCompletion:
    """``RunFollowUp`` of the start worker. A storage fault propagates and leaves the admission pending."""

    runs: RecordedSandboxRuns
    portfolio: PortfolioService
    admitted_by: PrincipalRef
    clock: Callable[[], datetime]

    def admit(self, scope: SfxScope, *, scenario_id: str, run_id: str, run_digest: str) -> None:
        record = self.runs.get(scope, scenario_id, run_id)
        if record is None:
            raise DeploymentRefused("sfx.diagnosis.run_unrecorded", f"there is no record of run {run_id}")
        if record.run.canonical_digest != run_digest:
            raise DeploymentRefused(
                "sfx.diagnosis.run_altered", f"the record of run {run_id} is not the run the worker executed"
            )
        try:
            self.portfolio.finish_diagnosis(
                scope, scenario_id=scenario_id, run_id=run_id, finished_by=self.admitted_by, finished_at=self.clock()
            )
        except (SfxError, DiscoveryError) as refused:
            raise DeploymentRefused(refused.code, str(refused)) from refused
