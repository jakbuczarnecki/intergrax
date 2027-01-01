# © Artur Czarnecki. All rights reserved.

"""Coded refusals of the regeneration comparison. Messages say what, where and what to do."""

from __future__ import annotations

from enum import StrEnum


class RegenerationRefusalCode(StrEnum):
    NOT_ON_LIST = "sfx.regeneration.not_on_list"
    AUTHOR_NOT_INDEPENDENT = "sfx.regeneration.author_not_independent"
    INVALID_CRITERIA = "sfx.regeneration.invalid_criteria"
    ALREADY_FROZEN = "sfx.regeneration.already_frozen"
    NOT_FROZEN = "sfx.regeneration.not_frozen"
    CRITERIA_CHANGED = "sfx.regeneration.criteria_changed"
    DATA_CHANGED = "sfx.regeneration.data_changed"
    UNKNOWN_RUN = "sfx.regeneration.unknown_run"
    RUN_STATE = "sfx.regeneration.run_state"
    MEASURES_INCOMPLETE = "sfx.regeneration.measures_incomplete"
    JUDGE_NOT_INDEPENDENT = "sfx.regeneration.judge_not_independent"
    NO_EVIDENCE = "sfx.regeneration.no_evidence"
    HAND_BUILT_ACCESS = "sfx.regeneration.hand_built_access"
    OUTSIDE_TREE = "sfx.regeneration.outside_tree"
    NOT_FOUND = "sfx.regeneration.not_found"


class RegenerationRefused(Exception):
    """The operation was refused; nothing but a refused read is recorded."""

    def __init__(self, code: RegenerationRefusalCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
