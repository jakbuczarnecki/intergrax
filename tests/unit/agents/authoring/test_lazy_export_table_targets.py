# © Artur Czarnecki. All rights reserved.

"""EDER-F-0116: the authoring lazy-export table points only into ``intergrax.agents.authoring``."""

from __future__ import annotations

import pytest
from intergrax.agents import authoring

pytestmark = [pytest.mark.unit]


def test_every_lazy_export_target_is_inside_authoring_package() -> None:
    assert authoring._LAZY_EXPORTS
    for name, (module_path, _attr) in authoring._LAZY_EXPORTS.items():
        assert module_path.startswith("intergrax.agents.authoring."), name


def test_unknown_name_is_refused() -> None:
    with pytest.raises(AttributeError):
        authoring.__getattr__("not_a_declared_export")
    with pytest.raises(AttributeError):
        _ = authoring.os_system_not_declared
