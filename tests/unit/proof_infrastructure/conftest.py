# © Artur Czarnecki. All rights reserved.

"""The proof bootstrap writes os.environ; no test of this folder may leak that into later tests."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _restore_process_environment() -> Iterator[None]:
    """Snapshot os.environ before each test and restore it exactly afterwards."""
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)
