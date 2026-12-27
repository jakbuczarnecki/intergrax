# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.tests.mission.support import World


@pytest.fixture(params=["in_memory", "sqlite"])
def make(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[..., World]]:
    built: list[World] = []

    def build(**options: Any) -> World:
        built.append(World(request.param, tmp_path, **options))
        return built[-1]

    yield build
    for world in built:
        world.close()


@pytest.fixture
def world(make: Callable[..., World]) -> World:
    return make()
