# © Artur Czarnecki. All rights reserved.

"""TEMPORARY: planned CI failure injection (scenario V3). Remove before merge."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_v3_injected_failure() -> None:
    assert False, "V3 injected CI failure, to be removed"  # noqa: B011
