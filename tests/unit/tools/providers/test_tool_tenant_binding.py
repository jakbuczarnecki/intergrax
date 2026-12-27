# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P15: harness, cache and hitl tools bind the tenant from the trusted wiring context."""

from __future__ import annotations

import base64

import pytest
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.tools.core.run_tenant_handler import RunTenantRefusedError
from intergrax.tools.providers.cache.contracts import CacheGetInput, CacheListKeysInput, CacheSetInput
from intergrax.tools.providers.cache.service import cache_get, cache_list_keys, cache_set
from intergrax.tools.providers.harness.contracts import HarnessGetRunInput, HarnessListRunsInput
from intergrax.tools.providers.harness.service import harness_get_run, harness_list_runs
from intergrax.tools.providers.hitl.contracts import HitlListPendingInput, HitlSubmitResponseInput
from intergrax.tools.providers.hitl.service import hitl_list_pending, hitl_submit_response
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = pytest.mark.unit


class _Reader:
    def __init__(self) -> None:
        self.tenants: list[str] = []

    def read_run(self, run_id: str, tenant_id: str):
        self.tenants.append(tenant_id)
        raise KeyError(run_id)

    def list_runs(self, tenant_id: str, *, limit: int = 20):
        self.tenants.append(tenant_id)
        return []


class _Cache:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get(self, tenant_id: str, key: str):
        self.calls.append(tenant_id)
        return None

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds=None) -> None:
        self.calls.append(tenant_id)

    def list_keys(self, tenant_id: str, *, prefix: str = "", limit: int = 100):
        self.calls.append(tenant_id)
        return []


def test_harness_mismatch_refused_and_reader_untouched() -> None:
    reader = _Reader()
    ctx = ToolWiringContext(trace_reader=reader, tenant_id="tenant-a")
    with pytest.raises(TenantScopeRequiredError):
        harness_get_run(ctx, HarnessGetRunInput(run_id="r", tenant_id="tenant-b"))
    with pytest.raises(TenantScopeRequiredError):
        harness_list_runs(ctx, HarnessListRunsInput(tenant_id="tenant-b"))
    assert reader.tenants == []


def test_harness_matching_tenant_reaches_reader() -> None:
    reader = _Reader()
    ctx = ToolWiringContext(trace_reader=reader, tenant_id="tenant-a")
    assert harness_list_runs(ctx, HarnessListRunsInput(tenant_id="tenant-a")).total == 0
    assert reader.tenants == ["tenant-a"]


def test_harness_no_trusted_tenant_refused() -> None:
    ctx = ToolWiringContext(trace_reader=_Reader())
    with pytest.raises(TenantScopeRequiredError):
        harness_list_runs(ctx, HarnessListRunsInput(tenant_id="tenant-a"))


def test_cache_mismatch_refused_and_matching_works() -> None:
    cache = _Cache()
    ctx = ToolWiringContext(key_value_cache=cache, tenant_id="t1")
    payload = base64.b64encode(b"x").decode("ascii")
    with pytest.raises(TenantScopeRequiredError):
        cache_get(ctx, CacheGetInput(tenant_id="t2", key="k"))
    with pytest.raises(TenantScopeRequiredError):
        cache_set(ctx, CacheSetInput(tenant_id="t2", key="k", value_base64=payload))
    with pytest.raises(TenantScopeRequiredError):
        cache_list_keys(ctx, CacheListKeysInput(tenant_id="t2"))
    assert cache.calls == []
    cache_get(ctx, CacheGetInput(tenant_id="t1", key="k"))
    assert cache.calls == ["t1"]


def test_cache_no_trusted_tenant_refused() -> None:
    ctx = ToolWiringContext(key_value_cache=_Cache())
    with pytest.raises(TenantScopeRequiredError):
        cache_get(ctx, CacheGetInput(tenant_id="t1", key="k"))


def test_hitl_submit_for_other_tenant_refused_and_nothing_recorded() -> None:
    store = InMemoryHumanDecisionPersistence()
    ctx = ToolWiringContext(human_decision_store=store, tenant_id="tenant-1", run_tenant_id="tenant-1")
    with pytest.raises(RunTenantRefusedError):
        hitl_submit_response(
            ctx,
            HitlSubmitResponseInput(
                tenant_id="tenant-2",
                task_id="task-x",
                user_id="u",
                verdict="approve",
                response_text="ok",
            ),
        )
    assert store.list_for_task("task-x", "tenant-2") == []
    assert store.list_for_task("task-x", "tenant-1") == []
    with pytest.raises(RunTenantRefusedError):
        hitl_list_pending(ctx, HitlListPendingInput(tenant_id="tenant-2"))


def test_hitl_no_trusted_tenant_refused() -> None:
    ctx = ToolWiringContext(human_decision_store=InMemoryHumanDecisionPersistence())
    with pytest.raises(RunTenantRefusedError):
        hitl_list_pending(ctx, HitlListPendingInput(tenant_id="tenant-1"))
