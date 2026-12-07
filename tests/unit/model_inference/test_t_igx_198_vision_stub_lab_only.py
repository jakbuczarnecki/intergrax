# © Artur Czarnecki. All rights reserved.

"""T-IGX-198-A: the vision stub is reachable only through explicit LAB enablement."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.modality_production_resolver import resolve_live_vision_profile
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.model_inference.adapters.stub_vision import StubVisionInferenceAdapter
from intergrax.model_inference.registry import VisionProfile, VisionProvider, vision_profile_from_env

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("variable", ("INTERGRAX_VISION_PROVIDER", "INTERGRAX_VISION_ADAPTER"))
def test_env_var_alone_does_not_enable_stub(variable: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERGRAX_VISION_PROVIDER", raising=False)
    monkeypatch.setenv(variable, "stub")
    with pytest.raises(IntegrationConfigurationError):
        vision_profile_from_env()


def test_live_resolver_refuses_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("INTERGRAX_TRITON_URL", "INTERGRAX_HF_INFERENCE_URL", "HF_INFERENCE_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INTERGRAX_VISION_PROVIDER", "stub")
    with pytest.raises(IntegrationConfigurationError):
        resolve_live_vision_profile()


@pytest.mark.parametrize("data", ({"provider": "stub"}, {"provider": VisionProvider.STUB}))
def test_stub_profile_without_opt_in_is_refused(data: dict[str, object]) -> None:
    with pytest.raises(IntegrationConfigurationError):
        VisionProfile.from_mapping(data)


def test_lab_stub_is_the_explicit_enablement() -> None:
    profile = VisionProfile.lab_stub()
    assert profile.provider is VisionProvider.STUB
    assert isinstance(profile.create_adapter(), StubVisionInferenceAdapter)
