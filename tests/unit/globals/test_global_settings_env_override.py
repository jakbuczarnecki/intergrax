# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.unit

_OVERRIDES = {
    "INTERGRAX_DEFAULT_LANGUAGE": "de",
    "INTERGRAX_DEFAULT_LOCALE": "de-DE",
    "INTERGRAX_DEFAULT_REGION": "DE",
    "INTERGRAX_DEFAULT_TIMEZONE": "Europe/Berlin",
    "INTERGRAX_DEFAULT_USER_TURNS_CONSOLIDATION_INTERVAL": "8",
    "INTERGRAX_DEFAULT_CONSOLIDATION_COOLDOWN_SECONDS": "60",
}


def test_global_settings_env_vars_override_neutral_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in _OVERRIDES.items():
        monkeypatch.setenv(key, value)
    import intergrax.globals.settings as mod

    try:
        importlib.reload(mod)
        gs = mod.GlobalSettings()
        assert gs.default_language == "de"
        assert gs.default_locale == "de-DE"
        assert gs.default_region == "DE"
        assert gs.default_timezone == "Europe/Berlin"
        assert gs.default_user_turns_consolidation_interval == 8
        assert gs.default_consolidation_cooldown_seconds == 60
    finally:
        for key in _OVERRIDES:
            monkeypatch.delenv(key, raising=False)
        importlib.reload(mod)
