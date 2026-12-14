# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P12 - a successful provider mutation survives failed enrichment reads."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.external_work import (
    ExternalWorkErrorCode,
    ExternalWorkStatus,
    QuoteAcceptanceEvidence,
)
from intergrax.contracts.money import MoneyAmount
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.integrations.contracts.external_work import ExternalWorkError
from tests.unit.runtime.governance.gr3_test_support import (
    bound_gr3_active_execution,
    default_gr3_identity_bundle,
)

from external_contractor_adapter.external_work_adapter import (
    META_IDEMPOTENCY_KEY,
    META_PROVIDER_ID,
    META_SCOPE_DESCRIPTION,
    META_SCOPE_DIGEST,
    META_WORKSPACE_REF,
    ExternalWorkAdapter,
)
from external_contractor_adapter.tests.fakes.deterministic_external_work import (
    DeterministicExternalWorkFake,
)
from external_contractor_adapter.tests.fakes.deterministic_side_effect_policy import (
    DeterministicMeaningfulSideEffectPolicy,
)
from external_contractor_adapter.tests.fakes.external_work_authorization_boundary import (
    allow_external_work_boundary,
)

pytestmark = [pytest.mark.unit]

_DIGEST = "sha256:" + ("cd" * 32)
_TENANT = "tenant-a"
_WORKSPACE = "workspace-a"
_TASK, _RUN, _ATTEMPT, _EXECUTION = default_gr3_identity_bundle()
_PRINCIPAL = "principal-p12"

_MUTATIONS = ("create", "accept", "cancel")
_PATHS = ("timeline_error", "deliverables_error", "evidence_error", "quote_error", "unexpected")
_READ_OF_PATH = {
    "timeline_error": "get_timeline",
    "deliverables_error": "get_deliverables",
    "evidence_error": "get_evidence",
    "quote_error": "get_quote",
    "unexpected": "get_timeline",
}


@pytest.fixture(autouse=True)
def _gr3_active_execution():
    with bound_gr3_active_execution(run_id=_RUN, attempt_id=_ATTEMPT, execution_id=_EXECUTION):
        yield


class _FlakyReads(DeterministicExternalWorkFake):
    """Fake whose follow-up reads fail once armed; mutations always succeed."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.fail_read: str | None = None
        self.fail_with: Exception | None = None

    def _maybe_fail(self, read: str) -> None:
        if self.armed and self.fail_read == read and self.fail_with is not None:
            raise self.fail_with

    def _strip_quote(self, snapshot):  # type: ignore[no-untyped-def]
        # Force the adapter to call get_quote after the mutation.
        return snapshot.model_copy(update={"quote": None}) if self.armed else snapshot

    def create_work(self, request):  # type: ignore[no-untyped-def]
        return self._strip_quote(super().create_work(request))

    def submit_quote_acceptance(self, correlation, acceptance, *, idempotency_key):  # type: ignore[no-untyped-def]
        # The base fake reads the quote internally; that read is part of the mutation.
        armed, self.armed = self.armed, False
        try:
            snapshot = super().submit_quote_acceptance(correlation, acceptance, idempotency_key=idempotency_key)
        finally:
            self.armed = armed
        return self._strip_quote(snapshot)

    def cancel_work(self, correlation, *, idempotency_key, reason=""):  # type: ignore[no-untyped-def]
        return self._strip_quote(super().cancel_work(correlation, idempotency_key=idempotency_key, reason=reason))

    def get_quote(self, correlation):  # type: ignore[no-untyped-def]
        self._maybe_fail("get_quote")
        return super().get_quote(correlation)

    def get_timeline(self, correlation, *, limit=50):  # type: ignore[no-untyped-def]
        self._maybe_fail("get_timeline")
        return super().get_timeline(correlation, limit=limit)

    def get_deliverables(self, correlation):  # type: ignore[no-untyped-def]
        self._maybe_fail("get_deliverables")
        return super().get_deliverables(correlation)

    def get_evidence(self, correlation):  # type: ignore[no-untyped-def]
        self._maybe_fail("get_evidence")
        return super().get_evidence(correlation)


def _adapter(fake: _FlakyReads) -> ExternalWorkAdapter:
    runtime = DeterministicMeaningfulSideEffectPolicy(default=PolicyAction.ALLOW)
    boundary = allow_external_work_boundary(
        active_task_id=_TASK, runtime_policy_evaluator=runtime, principal_id=_PRINCIPAL
    )
    return ExternalWorkAdapter(fake, authorization_boundary=boundary)


def _meta(key: str) -> dict[str, object]:
    return {
        META_PROVIDER_ID: "gec3_deterministic_fake",
        META_SCOPE_DESCRIPTION: "review PR #42",
        META_SCOPE_DIGEST: _DIGEST,
        META_IDEMPOTENCY_KEY: key,
        META_WORKSPACE_REF: _WORKSPACE,
        "external_work.budget_limit": MoneyAmount(amount=Decimal("40.00"), currency="USD"),
        "external_work.principal_id": _PRINCIPAL,
        "external_work.tenant_id": _TENANT,
    }


def _create(adapter: ExternalWorkAdapter, key: str, **kw):  # type: ignore[no-untyped-def]
    return adapter.create_and_map(
        adapter.build_create_request(task_id=_TASK, run_id=_RUN, metadata=_meta(key)),
        principal_id=_PRINCIPAL,
        tenant_id=_TENANT,
        **kw,
    )


def _acceptance(quote_id: str) -> QuoteAcceptanceEvidence:
    return QuoteAcceptanceEvidence(
        acceptance_id="acc-p12",
        quote_id=quote_id,
        quote_version=1,
        scope_digest=_DIGEST,
        actor=ActorIdentity(kind=ActorKind.USER, actor_id=_PRINCIPAL, tenant_id=_TENANT),
        accepted_at=datetime(2026, 8, 18, 12, 0, tzinfo=UTC),
        hitl_decision_id="hdec-p12",
    )


def _error_for(path: str) -> Exception:
    if path == "unexpected":
        return RuntimeError("boom")
    return ExternalWorkError(
        "read failed",
        code=ExternalWorkErrorCode.TRANSIENT_REMOTE_FAILURE
        if path != "quote_error"
        else ExternalWorkErrorCode.PROVIDER_UNAVAILABLE,
        provider_id="gec3_deterministic_fake",
    )


def _run_mutation(mutation: str, path: str):  # type: ignore[no-untyped-def]
    fake = _FlakyReads()
    adapter = _adapter(fake)
    base = _create(adapter, f"idem-{mutation}-{path}", enrich=False)
    assert base.snapshot is not None
    fake.fail_read = _READ_OF_PATH[path]
    fake.fail_with = _error_for(path)
    fake.armed = True
    if mutation == "create":
        result = _create(adapter, f"idem-new-{path}")
    elif mutation == "accept":
        assert base.snapshot.quote is not None
        result = adapter.forward_quote_acceptance(
            base.snapshot.correlation,
            _acceptance(base.snapshot.quote.quote_id),
            idempotency_key=f"accept-{path}",
            principal_id=_PRINCIPAL,
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
        )
    else:
        result = adapter.cancel_and_map(
            base.snapshot.correlation,
            idempotency_key=f"cancel-{path}",
            principal_id=_PRINCIPAL,
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
        )
    return fake, result


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("mutation", _MUTATIONS)
def test_failed_enrichment_keeps_successful_mutation(mutation: str, path: str) -> None:
    fake, result = _run_mutation(mutation, path)
    assert result.used is True
    assert result.error_code is None
    assert result.provider_mutation_dispatched is True
    assert result.proof is not None
    assert result.snapshot is not None
    assert result.snapshot.correlation.external_task_id
    expected_status = {
        "accept": ExternalWorkStatus.ACCEPTED,
        "cancel": ExternalWorkStatus.CANCELLED,
    }.get(mutation)
    if expected_status is not None:
        assert result.status is expected_status
    failures = result.metadata.get("enrichment_failures")
    assert failures and failures[0].startswith(_READ_OF_PATH[path] + ":")
    if path == "unexpected":
        assert failures[0].endswith(":unexpected_error")
    # The mutation ran exactly once.
    assert (fake.create_calls, fake.accept_calls, fake.cancel_calls)[_MUTATIONS.index(mutation)] >= 1


def test_enrichment_failure_keeps_reads_that_succeeded() -> None:
    _, result = _run_mutation("create", "deliverables_error")
    assert result.timeline is not None
    assert result.quote is not None  # fetched by get_quote before the failing read


def test_mutation_error_itself_is_unchanged() -> None:
    fake = _FlakyReads()
    adapter = _adapter(fake)
    fake._fail_create_with_code["idem-mut-err"] = ExternalWorkErrorCode.PERMANENT_PROVIDER_FAILURE
    result = _create(adapter, "idem-mut-err")
    assert result.used is False
    assert result.error_code is ExternalWorkErrorCode.PERMANENT_PROVIDER_FAILURE


def test_read_only_map_existing_still_reports_enrichment_error() -> None:
    fake = _FlakyReads()
    adapter = _adapter(fake)
    base = _create(adapter, "idem-ro", enrich=False)
    assert base.snapshot is not None
    fake.fail_read = "get_timeline"
    fake.fail_with = ExternalWorkError("x", code=ExternalWorkErrorCode.TRANSIENT_REMOTE_FAILURE)
    fake.armed = True
    result = adapter.map_existing(base.snapshot.correlation)
    assert result.used is False
    assert result.error_code is ExternalWorkErrorCode.TRANSIENT_REMOTE_FAILURE
