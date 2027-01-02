# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agents.scenario_factory.tests.links.support import open_world
from agents.scenario_factory.tests.register.support import World


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    yield from open_world(tmp_path)
