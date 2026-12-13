# © Artur Czarnecki. All rights reserved.

"""Profile store durability is derived from the backend, not declared (AFS-W2-03-P12)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.profile_resolution.activation_store import (
    KvActiveEffectiveProfileRevisionStore,
)
from intergrax.applications._shared.profile_resolution.persistence import (
    DocumentStoreEffectiveProfileExecutionPinningStore,
    DocumentStoreEffectiveProfileRevisionStore,
    KvEffectiveProfileExecutionPinningStore,
    KvEffectiveProfileRevisionStore,
)
from intergrax.applications._shared.profile_resolution.wiring import (
    resolve_effective_profile_persistence_wiring,
)
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = pytest.mark.unit


class _KV(DistributedKVStore):
    def __init__(self, capability: object = None) -> None:
        self._capability = capability

    @property
    def survives_process_restart(self) -> bool:
        if self._capability is None:
            return super().survives_process_restart
        return self._capability  # type: ignore[return-value]

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return None

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        return None

    def delete(self, tenant_id: str, key: str) -> None:
        return None

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        return True


@pytest.mark.parametrize("capability", [None, False, 1, "yes"])
def test_non_durable_kv_backed_stores_report_false(capability: object) -> None:
    kv = _KV(capability)
    assert KvEffectiveProfileRevisionStore(kv).is_durable is False
    assert KvEffectiveProfileExecutionPinningStore(kv).is_durable is False
    assert KvActiveEffectiveProfileRevisionStore(kv).is_durable is False


def test_durable_kv_backed_stores_report_true() -> None:
    kv = _KV(True)
    assert KvEffectiveProfileRevisionStore(kv).is_durable is True
    assert KvEffectiveProfileExecutionPinningStore(kv).is_durable is True
    assert KvActiveEffectiveProfileRevisionStore(kv).is_durable is True


def test_non_durable_document_backed_stores_report_false() -> None:
    doc = InMemoryDocumentStore()
    assert DocumentStoreEffectiveProfileRevisionStore(doc).is_durable is False
    assert DocumentStoreEffectiveProfileExecutionPinningStore(doc).is_durable is False


def test_durable_document_backed_stores_report_true() -> None:
    doc = ProcessRestartQualificationDocumentStore()
    assert DocumentStoreEffectiveProfileRevisionStore(doc).is_durable is True
    assert DocumentStoreEffectiveProfileExecutionPinningStore(doc).is_durable is True


def test_production_refuses_non_durable_kv() -> None:
    with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store"):
        resolve_effective_profile_persistence_wiring(production_mode=True, kv_store=_KV())


def test_production_refuses_non_durable_document_store() -> None:
    with pytest.raises(EffectiveProfileRevisionError, match="durable effective profile revision store"):
        resolve_effective_profile_persistence_wiring(
            production_mode=True,
            document_store=InMemoryDocumentStore(),
        )


def test_production_accepts_durable_backends() -> None:
    kv = resolve_effective_profile_persistence_wiring(production_mode=True, kv_store=_KV(True))
    assert kv.revision_store.is_durable is True
    doc = resolve_effective_profile_persistence_wiring(
        production_mode=True,
        document_store=ProcessRestartQualificationDocumentStore(),
    )
    assert doc.pinning_store.is_durable is True


def test_non_production_unaffected_by_non_durable_backends() -> None:
    resolve_effective_profile_persistence_wiring(production_mode=False, kv_store=_KV())
    resolve_effective_profile_persistence_wiring(production_mode=False, document_store=InMemoryDocumentStore())
