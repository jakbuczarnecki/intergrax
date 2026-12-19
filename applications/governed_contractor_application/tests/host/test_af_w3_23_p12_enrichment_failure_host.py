# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P12 - host keeps external task id and SUCCEEDED outcome when enrichment reads fail."""

from __future__ import annotations

import pytest
from intergrax.contracts.enterprise_reliability.outcome import ExternalEffectOutcome
from intergrax.contracts.external_work import ExternalWorkErrorCode
from intergrax.contracts.provider_invocation import ProviderInvocationStatus
from intergrax.integrations.contracts.external_work import ExternalWorkError
from tests.unit.runtime.governance.gr3_test_support import default_gr3_identity_bundle

from applications.governed_contractor_application.tests.host.durable_provider_invocation_test_store import (
    DurableTestProviderInvocationStore,
)
from applications.governed_contractor_application.tests.host.test_gr7_a2_external_work_erl_bridge import (
    _TENANT,
    _create_step,
)
from applications.governed_contractor_application.tests.host.test_gr7_a3_durable_provider_invocation import (
    _runtime_with_store,
)
from external_contractor_adapter.tests.fakes.deterministic_external_work import (
    DeterministicExternalWorkFake,
)
from governed_contractor_application.host.lifecycle_states import GovernedExternalWorkHostState

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _FailingEnrichmentFake(DeterministicExternalWorkFake):
    def __init__(self, path: str) -> None:
        super().__init__()
        self._path = path

    def create_work(self, request):  # type: ignore[no-untyped-def]
        snapshot = super().create_work(request)
        if self._path == "quote_error":
            return snapshot.model_copy(update={"quote": None})
        return snapshot

    def get_quote(self, correlation):  # type: ignore[no-untyped-def]
        if self._path == "quote_error":
            raise ExternalWorkError("quote read failed", code=ExternalWorkErrorCode.PROVIDER_UNAVAILABLE)
        return super().get_quote(correlation)

    def get_timeline(self, correlation, *, limit=50):  # type: ignore[no-untyped-def]
        if self._path == "timeline_error":
            raise ExternalWorkError("timeline read failed", code=ExternalWorkErrorCode.TRANSIENT_REMOTE_FAILURE)
        if self._path == "unexpected":
            raise RuntimeError("boom")
        return super().get_timeline(correlation, limit=limit)


@pytest.mark.parametrize("path", ["timeline_error", "quote_error", "unexpected"])
def test_create_keeps_external_task_id_and_success_outcome_when_enrichment_fails(path: str) -> None:
    fake = _FailingEnrichmentFake(path)
    store = DurableTestProviderInvocationStore()
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    runtime = _runtime_with_store(fake, task_id, store)
    step, _ = _create_step(runtime, fake, task_id, run_id, attempt_id, execution_id)
    assert fake.create_calls == 1
    assert step.state is not GovernedExternalWorkHostState.EXECUTION_FAILED
    assert step.external_effect_outcome is ExternalEffectOutcome.SUCCESS
    assert step.adapter_result.snapshot is not None
    external_task_id = step.adapter_result.snapshot.correlation.external_task_id
    assert external_task_id
    inv_id = next(iter(store._invocations))  # noqa: SLF001
    outcome = store.get_outcome(inv_id, tenant_id=_TENANT)
    assert outcome is not None
    assert outcome.status is ProviderInvocationStatus.SUCCEEDED
    assert outcome.error_code is None
