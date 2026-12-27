# © Artur Czarnecki. All rights reserved.

"""The committed OpenAPI snapshot equals the export; regenerate with the export command."""

from __future__ import annotations

import pytest

from scenario_studio_application.serving.openapi_export import SNAPSHOT_PATH, render_openapi

pytestmark = pytest.mark.unit


def test_the_snapshot_has_not_drifted() -> None:
    assert SNAPSHOT_PATH.read_text(encoding="utf-8") == render_openapi()


def test_the_export_is_deterministic() -> None:
    assert render_openapi() == render_openapi()
