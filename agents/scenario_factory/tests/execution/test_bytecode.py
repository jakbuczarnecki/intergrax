# © Artur Czarnecki. All rights reserved.

"""``no_bytecode`` is shared by overlapping runs: the last one out restores the process settings."""

from __future__ import annotations

import os
import sys

import pytest

from agents.scenario_factory.execution.bytecode import no_bytecode

pytestmark = pytest.mark.unit


def _settings() -> tuple[bool, str | None, str | None]:
    return sys.dont_write_bytecode, sys.pycache_prefix, os.environ.get("PYTHONPYCACHEPREFIX")


def test_overlapping_runs_restore_the_settings_only_after_the_last_one() -> None:
    before = _settings()
    first, second = no_bytecode(), no_bytecode()

    first.__enter__()
    inside = _settings()
    second.__enter__()
    first.__exit__(None, None, None)

    assert inside[0] is True
    assert _settings() == inside

    second.__exit__(None, None, None)

    assert _settings() == before
