# © Artur Czarnecki. All rights reserved.

"""Lab manifest declares every Problem Radar contract capability (strict-mode closure)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest
from problem_radar.contract import build_agent_contract

pytestmark = [pytest.mark.unit]


def test_problem_radar_binding_matches_contract_capabilities() -> None:
    settings = replace(LabApplicationSettings.from_env(), include_problem_radar=True)
    manifest = build_lab_manifest(settings)
    bindings = [b for b in manifest.agents if b.contract_id == "problem_radar"]
    assert len(bindings) == 1
    assert frozenset(bindings[0].capabilities) == frozenset(build_agent_contract().capabilities)
