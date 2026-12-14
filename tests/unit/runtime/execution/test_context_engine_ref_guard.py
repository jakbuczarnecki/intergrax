# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P61: engine_ref is permitted exactly by trusted registration before any import."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from intergrax.applications.contracts.environment_profile import ContextProfile
from intergrax.context.registry import ContextPluginRegistry
from intergrax.runtime.execution.context_engine_resolver import (
    ContextEngineRefNotPermittedError,
    load_context_engine,
)

pytestmark = [pytest.mark.unit]

_PROBE = "igx_p61_probe_engine_module"
_MARKER = "IGX_P61_PROBE_IMPORTED"
_CODEBASE_REF = "intergrax.runtime.nexus.context.codebase_engine.CodebaseContextEngine"


@pytest.fixture
def probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    (tmp_path / f"{_PROBE}.py").write_text(
        f"import os\nos.environ[{_MARKER!r}] = '1'\nclass Engine:\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv(_MARKER, raising=False)
    sys.modules.pop(_PROBE, None)
    yield f"{_PROBE}.Engine"
    sys.modules.pop(_PROBE, None)


def test_unpermitted_reference_is_refused_without_importing(probe: str) -> None:
    with pytest.raises(ContextEngineRefNotPermittedError):
        load_context_engine(probe, registry=ContextPluginRegistry())
    assert _PROBE not in sys.modules
    assert _MARKER not in os.environ


def test_permission_is_exact_not_prefix(probe: str) -> None:
    registry = ContextPluginRegistry()
    registry.permit_engine_ref(probe)
    with pytest.raises(ContextEngineRefNotPermittedError):
        load_context_engine(f"{_PROBE}.Other", registry=registry)
    assert _PROBE not in sys.modules


def test_permitted_reference_works() -> None:
    registry = ContextPluginRegistry()
    registry.permit_engine_ref(_CODEBASE_REF)
    engine = load_context_engine(_CODEBASE_REF, registry=registry)
    assert type(engine).__name__ == "CodebaseContextEngine"


@pytest.mark.parametrize(
    "ref",
    [
        "",
        "Engine",
        ".pkg.Engine",
        "pkg..Engine",
        " pkg.Engine",
        "pkg.Engine ",
        "pkg/mod.Engine",
        "pkg\\mod.Engine",
        "pkg.mod.",
        "a b.C",
    ],
)
def test_malformed_references_are_refused(ref: str) -> None:
    registry = ContextPluginRegistry()
    with pytest.raises(ValueError):
        load_context_engine(ref, registry=registry)


def test_permission_cannot_come_from_the_profile_carrying_engine_ref() -> None:
    registry = ContextPluginRegistry()
    with pytest.raises(ValueError):
        ContextProfile(engine_preset="custom", engine_ref=_CODEBASE_REF, permitted_engine_refs=[_CODEBASE_REF])  # type: ignore[call-arg]
    with pytest.raises(ContextEngineRefNotPermittedError):
        load_context_engine(_CODEBASE_REF, registry=registry)
