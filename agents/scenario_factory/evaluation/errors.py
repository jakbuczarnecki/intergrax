# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the business evaluation; a refusal produces no verdict."""

from __future__ import annotations


class EvaluationError(Exception):
    """Base refusal with a stable ``sfx.evaluation.*`` code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class EvaluationScopeError(EvaluationError):
    """A mission, plan or run belongs to another tenant, workspace or scenario."""


class EvaluationMismatchError(EvaluationError):
    """Plan, acceptance truth or package is not the one the evaluation is bound to."""


class EvaluationInputError(EvaluationError):
    """The run observations are not well formed or the mission cannot be evaluated."""
