# © Artur Czarnecki. All rights reserved.

"""Loopback OTLP endpoint and sandbox root for tests that build the strict governed-contractor host.

Strict host wiring refuses OTLP export without an endpoint (WP2-OBS) and guarded sandbox
composition requires an explicit root (FC-2). Both refusals are intended product behaviour;
these tests supply a loopback endpoint (nothing is contacted) and a root inside ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.package_wiring import PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT

from governed_contractor_application.host.environment_profile import (
    build_governed_contractor_environment_profile,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings


def governed_contractor_environment_with_loopback_otlp(settings: GovernedContractorBackendSettings):
    env = build_governed_contractor_environment_profile(settings)
    env.observability_profile = env.observability_profile.model_copy(
        update={"otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT},
    )
    return env


def install_loopback_otlp_for_governed_contractor_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setattr(
        "governed_contractor_application.host.factory.build_governed_contractor_environment_profile",
        governed_contractor_environment_with_loopback_otlp,
    )
