# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of the test planner; ``code`` is stable."""

from __future__ import annotations


class ScenarioPlanError(ValueError):
    """A test plan was refused."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class PlanningInputError(ScenarioPlanError):
    """The planning input is not exactly specification, blueprint and acceptance truth."""


class AcceptanceTruthError(ScenarioPlanError):
    """The acceptance truth is missing, stale or names an unknown criterion."""


class OracleMissingError(ScenarioPlanError):
    """An acceptance criterion has no business oracle."""


class NegativeCasesMissingError(ScenarioPlanError):
    """The plan would hold no negative or adversarial case."""
