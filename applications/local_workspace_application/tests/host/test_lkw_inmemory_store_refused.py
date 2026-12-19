"""The composed LKW host is strict: the in-memory document store is refused in every environment."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.fastapi_core.config import ApiEnvironment

from local_workspace_application.host import host_runtime_composition
from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_test_settings,
    use_lkw_strict_composition,
)

pytestmark = pytest.mark.unit


def test_dev_host_with_inmemory_document_store_is_refused_by_the_strict_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", LKW_TEST_HOST_TENANT_ID)
    real_resolver = host_runtime_composition.resolve_lkw_runtime_document_store
    use_lkw_strict_composition(monkeypatch)
    # The strict fixture swaps in a file-backed store; this test uses the real resolver.
    monkeypatch.setattr(host_runtime_composition, "resolve_lkw_runtime_document_store", real_resolver)
    monkeypatch.setenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", "inmemory")
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    kwargs = {
        "environment": ApiEnvironment.DEV,
        "data_home": str(tmp_path / "data"),
        "document_store_backend": "inmemory",
    }
    with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store required"):
        create_local_workspace_backend_app(
            registry_projection=build_lkw_test_registry_projection(lkw_test_settings(**kwargs)),
            settings=lkw_test_settings(include_mcp=False, include_scheduler=False, **kwargs),
        )
