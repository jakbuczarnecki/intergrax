# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from agents.scenario_factory.tests.persistence.support import Backend, Platform, open_scenario


@pytest.fixture(params=["in_memory", "sqlite"])
def platform(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Platform]:
    stores = Platform(request.param, tmp_path)
    yield stores
    stores.close()


@pytest.fixture
def backend(platform: Platform) -> Backend:
    opened = platform.open()
    open_scenario(opened.records)
    return opened
