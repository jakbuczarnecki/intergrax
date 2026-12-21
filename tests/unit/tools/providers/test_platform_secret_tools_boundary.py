# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05: platform secret tools keep raw secrets out of tool results and stay tenant-bound (FRZ-SEC-03)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.integration_tool_profile import extend_tool_profile_for_integration
from intergrax.integrations.contracts.integration_profile import IntegrationCategory
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_loop import _trace_from_result
from intergrax.tools.core.tool_plan import PlannedToolCall
from intergrax.tools.execution_models import ToolExecutionResult, ToolModelObservation
from intergrax.tools.providers.platform.contracts import (
    PlatformDeleteSecretInput,
    PlatformGetSecretInput,
    PlatformGetSecretOutput,
    PlatformPutSecretInput,
)
from intergrax.tools.providers.platform.service import (
    SecretTenantScopeRequiredError,
    platform_delete_secret,
    platform_get_secret,
    platform_put_secret,
)
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = [pytest.mark.unit]

_FAKE_VALUE = "fake-not-a-real-secret-value-0001"


class _Store:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []

    def get_secret(self, path: str, *, version: str | None = None) -> str:
        self.calls.append(("get", path))
        return self.values[path]

    def put_secret(self, path: str, value: str) -> None:
        self.calls.append(("put", path))
        self.values[path] = value

    def delete_secret(self, path: str) -> None:
        self.calls.append(("delete", path))
        self.values.pop(path, None)


def _ctx(store: _Store, tenant: str | None = "tenant-a") -> ToolWiringContext:
    return ToolWiringContext(secrets_store=store, tenant_id=tenant)


def test_get_secret_result_never_carries_raw_value_in_observation_or_trace() -> None:
    store = _Store()
    store.values["tenants/tenant-a/db/pass"] = _FAKE_VALUE
    params = PlatformGetSecretInput(path="db/pass")
    out = platform_get_secret(_ctx(store), params)
    assert isinstance(out, PlatformGetSecretOutput)
    assert out.present is True
    assert "value" not in PlatformGetSecretOutput.model_fields

    result = ToolExecutionResult.ok(out)
    observation = ToolModelObservation.from_execution_result(result)
    trace = _trace_from_result(PlannedToolCall(step_id="s1", tool_id="platform.get_secret", input=params), result)
    invoker_preview = RuntimeToolInvoker._preview_output(out)

    assert _FAKE_VALUE not in observation.content
    assert _FAKE_VALUE not in (trace.output_preview or "")
    assert _FAKE_VALUE not in str(trace.arguments)
    assert _FAKE_VALUE not in invoker_preview


def test_get_secret_missing_reports_not_present() -> None:
    out = platform_get_secret(_ctx(_Store()), PlatformGetSecretInput(path="absent"))
    assert out.present is False


def test_secret_tools_refuse_without_runtime_tenant() -> None:
    store = _Store()
    ctx = _ctx(store, tenant=None)
    with pytest.raises(SecretTenantScopeRequiredError):
        platform_get_secret(ctx, PlatformGetSecretInput(path="k"))
    with pytest.raises(SecretTenantScopeRequiredError):
        platform_put_secret(ctx, PlatformPutSecretInput(path="k", value=_FAKE_VALUE))
    with pytest.raises(SecretTenantScopeRequiredError):
        platform_delete_secret(ctx, PlatformDeleteSecretInput(path="k"))
    assert store.calls == []


def test_cross_tenant_access_is_refused() -> None:
    store = _Store()
    store.values["tenants/tenant-b/k"] = _FAKE_VALUE
    ctx_a = _ctx(store, "tenant-a")
    for escape in ("../tenant-b/k", "/tenants/tenant-b/k", "x/../../tenant-b/k", "a\\..\\b", "a//b", "."):
        with pytest.raises(SecretTenantScopeRequiredError):
            platform_get_secret(ctx_a, PlatformGetSecretInput(path=escape))
        with pytest.raises(SecretTenantScopeRequiredError):
            platform_delete_secret(ctx_a, PlatformDeleteSecretInput(path=escape))
        with pytest.raises(SecretTenantScopeRequiredError):
            platform_put_secret(ctx_a, PlatformPutSecretInput(path=escape, value=_FAKE_VALUE))
    assert store.calls == []
    # Same caller path under another tenant resolves to a different store path.
    assert platform_get_secret(ctx_a, PlatformGetSecretInput(path="k")).present is False
    assert platform_get_secret(_ctx(store, "tenant-b"), PlatformGetSecretInput(path="k")).present is True


def test_put_and_delete_use_tenant_scoped_store_path() -> None:
    store = _Store()
    ctx = _ctx(store, "tenant:a/b")
    platform_put_secret(ctx, PlatformPutSecretInput(path="k", value=_FAKE_VALUE))
    assert list(store.values) == ["tenants/tenant%3Aa%2Fb/k"]
    platform_delete_secret(ctx, PlatformDeleteSecretInput(path="k"))
    assert store.values == {}


def test_secrets_store_does_not_auto_enable_secret_tools() -> None:
    class _Profile:
        def instance_for_category(self, category: IntegrationCategory) -> object | None:
            return object() if category is IntegrationCategory.SECRETS_STORE else None

        def slug_for_category(self, category: IntegrationCategory) -> str | None:
            return None

    extended = extend_tool_profile_for_integration(ToolProfile(), _Profile())  # type: ignore[arg-type]
    for tool_id in ("platform.get_secret", "platform.put_secret", "platform.delete_secret"):
        assert tool_id not in extended.enabled


_FAKE_A = "fake-not-a-real-secret-aaaa"
_FAKE_B = "fake-not-a-real-secret-bbbb"


def test_put_secret_input_dumps_never_contain_the_raw_value() -> None:
    import json

    params = PlatformPutSecretInput(path="apps/key", value=_FAKE_A)

    assert _FAKE_A not in json.dumps(params.model_dump())
    assert _FAKE_A not in json.dumps(params.model_dump(mode="json"))
    assert _FAKE_A not in params.model_dump_json()
    assert _FAKE_A not in repr(params)
    assert params.value.get_secret_value() == _FAKE_A


def test_put_secret_distinct_values_stay_distinguishable_in_dumps() -> None:
    """Approval digests and repeat fingerprints hash dumps: the mask must not equate two different values."""
    a = PlatformPutSecretInput(path="apps/key", value=_FAKE_A)
    b = PlatformPutSecretInput(path="apps/key", value=_FAKE_B)
    a2 = PlatformPutSecretInput(path="apps/key", value=_FAKE_A)

    assert a.model_dump() != b.model_dump()
    assert a.model_dump() == a2.model_dump()


def test_put_secret_json_schema_still_describes_a_write_only_password_string() -> None:
    schema = PlatformPutSecretInput.model_json_schema()["properties"]["value"]

    assert schema["type"] == "string"
    assert schema["format"] == "password"
    assert schema["writeOnly"] is True


def test_put_secret_revalidated_mask_is_not_the_original_value() -> None:
    """A dump fed back into validation must never yield the real value."""
    params = PlatformPutSecretInput(path="apps/key", value=_FAKE_A)

    again = PlatformPutSecretInput.model_validate(params.model_dump())

    assert again.value.get_secret_value() != _FAKE_A
