# © Artur Czarnecki. All rights reserved.

"""Runtime witness of the COMPAT-X ``ArtifactRef`` alias served by ``trace_persistence_models_bridge``."""

from __future__ import annotations

import pytest
from intergrax.runtime.execution import trace_persistence_models_bridge as bridge
from intergrax.runtime.nexus.artifacts.models import TraceArtifactRef

pytestmark = pytest.mark.unit


def test_alias_resolves_to_the_trace_artifact_ref_class() -> None:
    assert bridge.ArtifactRef is TraceArtifactRef
    assert bridge.__getattr__("ArtifactRef") is TraceArtifactRef


def test_alias_is_not_bound_at_module_level() -> None:
    assert "ArtifactRef" not in vars(bridge)
    assert "ArtifactRef" not in bridge.__all__


def test_import_from_resolves_the_alias() -> None:
    namespace: dict[str, object] = {}
    exec("from intergrax.runtime.execution.trace_persistence_models_bridge import ArtifactRef", namespace)  # noqa: S102

    assert namespace["ArtifactRef"] is TraceArtifactRef


def test_unknown_name_raises_attribute_error_naming_the_module() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchName'") as raised:
        _ = bridge.NoSuchName  # type: ignore[attr-defined]

    assert bridge.__name__ in str(raised.value)
