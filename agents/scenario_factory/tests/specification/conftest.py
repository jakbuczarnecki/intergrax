# © Artur Czarnecki. All rights reserved.

"""REF-1 fixtures, shared with the discovery replay."""

from __future__ import annotations

import pytest
from agents.scenario_factory.tests.discovery.conftest import HUMAN, NOW, REF1_ANSWERS, build_problem


@pytest.fixture
def ref1_problem():
    return build_problem()


@pytest.fixture
def ref1_answers():
    return REF1_ANSWERS


@pytest.fixture
def human():
    return HUMAN


@pytest.fixture
def now():
    return NOW
