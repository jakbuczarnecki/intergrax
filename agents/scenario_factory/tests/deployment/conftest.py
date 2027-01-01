# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agents.scenario_factory.tests.deployment.support import PERSON, World
from agents.scenario_factory.tests.persistence.support import SCOPE, Platform, open_scenario


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    yield World(tmp_path, backend)
    platform.close()


@pytest.fixture
def deployed(world: World) -> World:
    world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)
    return world
