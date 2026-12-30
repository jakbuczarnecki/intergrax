# © Artur Czarnecki. All rights reserved.

"""The step rule without a host: nothing stored, and what a host cannot say stays unknown."""

from __future__ import annotations

import pytest

from agents.scenario_factory.services.steps import STEP_IDS, STEP_TEXTS, StepFacts, step_findings

pytestmark = pytest.mark.unit


def test_nothing_stored_is_not_started_and_never_done() -> None:
    found = step_findings(StepFacts())

    assert tuple(found) == STEP_IDS
    assert {finding.status for finding in found.values()} == {"not_started"}
    assert all(finding.reason and finding.record is None for finding in found.values())


def test_a_lifecycle_state_alone_finishes_no_step() -> None:
    # The state says what was reached; without its records a step is not shown as done.
    found = step_findings(StepFacts(state="SANDBOX_TESTED"))

    assert "done" not in {finding.status for finding in found.values()}


def test_every_step_says_in_plain_words_what_it_is_for() -> None:
    for text in STEP_TEXTS.values():
        assert text.title and text.purpose.endswith(".") and text.needed.endswith(".")
        assert "sfx." not in text.purpose + text.needed
        assert "_" not in text.purpose + text.needed
