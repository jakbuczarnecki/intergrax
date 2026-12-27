# © Artur Czarnecki. All rights reserved.

"""Typed refusals of candidate planning and comparison; a refusal changes no champion."""

from __future__ import annotations


class CandidateError(Exception):
    """Base refusal with a stable ``sfx.candidates.*`` code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class CandidateDeclarationError(CandidateError):
    """The metric declaration is missing, changed, late or cannot be made any more."""


class CandidateMismatchError(CandidateError):
    """A record belongs to another suite, goal, scenario or mission."""


class CandidateInputError(CandidateError):
    """The request or the mission state does not allow the operation."""
