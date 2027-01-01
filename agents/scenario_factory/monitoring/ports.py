# © Artur Czarnecki. All rights reserved.

"""Where indicator values, sampled work and its judgement come from."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ..deployment.contracts import DeploymentRecord
from .contracts import EvaluatorIdentity


class SourceUnreadable(Exception):
    """A source cannot give an answer it can stand behind."""


@dataclass(frozen=True, slots=True)
class IndicatorReading:
    value: int
    measured_at: datetime
    evidence_digest: str


@dataclass(frozen=True, slots=True)
class Judgement:
    passed: bool
    evidence_digest: str


class IndicatorSource(Protocol):
    def read(self, deployment: DeploymentRecord, indicator_id: str) -> IndicatorReading | None:
        """The latest value, ``None`` when there is none; ``SourceUnreadable`` when it cannot be read."""
        ...


class SampleSource(Protocol):
    def population(self, deployment: DeploymentRecord) -> tuple[str, ...]:
        """The ids of the runs that can be sampled; ``SourceUnreadable`` when they cannot be listed."""
        ...


class SampleEvaluator(Protocol):
    @property
    def identity(self) -> EvaluatorIdentity: ...

    def judge(self, deployment: DeploymentRecord, sample_id: str) -> Judgement | None:
        """``None`` when the sample was not judged."""
        ...
