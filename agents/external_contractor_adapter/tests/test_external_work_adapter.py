# © Artur Czarnecki. All rights reserved.

"""GEC-3 — provider-neutral Tier-2 external work adapter tests."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.agent_run import AgentRunRequest, RequestIdentity
from intergrax.contracts.agent_run_enums import AgentRunStatus
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.external_work import (
    ExternalWorkCapability,
    ExternalWorkCreateRequest,
    ExternalWorkErrorCode,
    ExternalWorkStatus,
    QuoteAcceptanceEvidence,
)
from intergrax.contracts.money import MoneyAmount
from intergrax.contracts.provider_invocation_store import ProviderInvocationPersistenceError
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.dev_support.execution_identity_scope import canonical_agent_run_smoke_scope
from intergrax.integrations.contracts.external_work import (
    ExternalWorkError,
    ExternalWorkIntegration,
)
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

from external_contractor_adapter.external_contractor_adapter_agent import (
    ExternalContractorAdapterAgent,
)
from external_contractor_adapter.external_work_adapter import (
    META_ACCEPTANCE_IDEMPOTENCY_KEY,
    META_BUDGET_LIMIT,
    META_IDEMPOTENCY_KEY,
    META_PROVIDER_ID,
    META_QUOTE_ACCEPTANCE,
    META_SCOPE_DESCRIPTION,
    META_SCOPE_DIGEST,
    META_WORKSPACE_REF,
    ExternalWorkAdapter,
    adapt_from_step_metadata,
)
from external_contractor_adapter.tests.fakes.adapter_test_wiring import (
    EXTERNAL_WORK_TEST_RUN_ID as _RUN,
)
from external_contractor_adapter.tests.fakes.adapter_test_wiring import (
    EXTERNAL_WORK_TEST_TASK_ID as _TASK,
)
from external_contractor_adapter.tests.fakes.adapter_test_wiring import (
    allow_adapter,
)
from external_contractor_adapter.tests.fakes.deterministic_external_work import (
    DeterministicExternalWorkFake,
)
from external_contractor_adapter.tests.fakes.deterministic_side_effect_policy import (
    DeterministicMeaningfulSideEffectPolicy,
)

_DIGEST = "sha256:" + ("cd" * 32)
_T0 = datetime(2026, 7, 20, 14, 0, 0, tzinfo=UTC)
_AGENT_ROOT = Path(__file__).resolve().parents[1]
_ADAPTER_PY = _AGENT_ROOT / "external_work_adapter.py"
_AGENT_PY = _AGENT_ROOT / "external_contractor_adapter_agent.py"
_DOMAIN_PY = _AGENT_ROOT / "steps" / "domain_job.py"


def _meta(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        META_PROVIDER_ID: "gec3_deterministic_fake",
        META_SCOPE_DESCRIPTION: "review PR #42",
        META_SCOPE_DIGEST: _DIGEST,
        META_IDEMPOTENCY_KEY: "idem-gec3-1",
        META_BUDGET_LIMIT: MoneyAmount(amount=Decimal("40.00"), currency="USD"),
        META_WORKSPACE_REF: "workspace-a",
        "external_work.principal_id": "u1",
        "external_work.tenant_id": "tenant-a",
    }
    payload.update(overrides)
    return payload


def _allow_policy() -> DeterministicMeaningfulSideEffectPolicy:
    return DeterministicMeaningfulSideEffectPolicy(default=PolicyAction.ALLOW)


def _adapter(
    fake: DeterministicExternalWorkFake | None = None,
    *,
    policy: DeterministicMeaningfulSideEffectPolicy | None = None,
) -> ExternalWorkAdapter:
    adapter, _ = allow_adapter(fake or DeterministicExternalWorkFake(), policy=policy)
    return adapter


def _acceptance(**overrides: object) -> QuoteAcceptanceEvidence:
    payload: dict[str, object] = {
        "acceptance_id": "acc-gec3-1",
        "quote_id": "q-gec3-1",
        "quote_version": 1,
        "scope_digest": _DIGEST,
        "actor": ActorIdentity(kind=ActorKind.USER, actor_id="u1", tenant_id="tenant-a"),
        "accepted_at": _T0 + timedelta(minutes=3),
        "hitl_decision_id": "hdec_gec3",
    }
    payload.update(overrides)
    return QuoteAcceptanceEvidence.model_validate(payload)


@pytest.mark.unit
@pytest.mark.gate
def test_fake_conforms_to_protocol() -> None:
    fake: ExternalWorkIntegration = DeterministicExternalWorkFake()
    assert isinstance(fake, ExternalWorkIntegration)


@pytest.mark.unit
@pytest.mark.gate
def test_adapter_creation_and_dependency_injection() -> None:
    fake = DeterministicExternalWorkFake()
    policy = _allow_policy()
    adapter, _ = allow_adapter(fake, policy=policy)
    boundary = adapter.authorization_boundary
    assert isinstance(boundary, MeaningfulSideEffectAuthorizationBoundary)
    agent = ExternalContractorAdapterAgent(
        external_work=fake,
        authorization_boundary=boundary,
    )
    assert adapter.integration is fake
    assert adapter.authorization_boundary is boundary
    assert agent._external_work is fake
    assert agent._authorization_boundary is boundary


@pytest.mark.unit
@pytest.mark.gate
def test_request_snapshot_quote_timeline_deliverables_evidence_mapping() -> None:
    fake = DeterministicExternalWorkFake()
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(),
        message="ignored when scope present",
    )
    assert isinstance(request, ExternalWorkCreateRequest)
    assert request.task_id == _TASK
    assert request.idempotency_key == "idem-gec3-1"
    result = adapter.create_and_map(request, principal_id="u1", tenant_id="tenant-a")
    assert result.used is True
    assert result.reason == "mapped"
    assert result.status == ExternalWorkStatus.QUOTE_AVAILABLE
    assert result.snapshot is not None
    assert result.snapshot.correlation.task_id == _TASK
    assert result.snapshot.correlation.run_id == _RUN
    assert result.snapshot.correlation.external_task_id.startswith("ext-gec3-")
    assert result.quote is not None
    assert result.quote.quote_id == "q-gec3-1"
    assert len(result.timeline) == 2
    assert len(result.deliverables) == 1
    assert result.deliverables[0].resource_uri.startswith("workspace://")
    assert len(result.evidence) == 1
    assert result.evidence[0].provider_id == "gec3_deterministic_fake"


@pytest.mark.unit
@pytest.mark.gate
def test_correlation_and_idempotency_preserved() -> None:
    fake = DeterministicExternalWorkFake()
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "same-key"}),
    )
    first = adapter.create_and_map(request, enrich=False, principal_id="u1", tenant_id="tenant-a")
    second = adapter.create_and_map(request, enrich=False, principal_id="u1", tenant_id="tenant-a")
    assert fake.create_calls == 2  # invoked twice; provider returns same snapshot
    assert first.snapshot is not None and second.snapshot is not None
    assert first.snapshot.correlation.external_task_id == (second.snapshot.correlation.external_task_id)
    assert first.snapshot.correlation.idempotency_key == "same-key"
    assert first.snapshot.correlation.task_id == _TASK


@pytest.mark.unit
@pytest.mark.gate
def test_unsupported_capability_behavior() -> None:
    fake = DeterministicExternalWorkFake(
        capabilities=(ExternalWorkCapability.QUOTE_FIRST,),
    )
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-cap"}),
    )
    result = adapter.create_and_map(request, principal_id="u1", tenant_id="tenant-a")
    assert result.used is True
    assert ExternalWorkCapability.TIMELINE in result.unsupported_capabilities
    assert ExternalWorkCapability.DELIVERABLES in result.unsupported_capabilities
    assert ExternalWorkCapability.EVIDENCE_REFS in result.unsupported_capabilities
    assert result.timeline == ()
    assert result.deliverables == ()
    assert result.evidence == ()
    assert result.quote is not None


@pytest.mark.unit
@pytest.mark.gate
def test_structured_error_propagation() -> None:
    fake = DeterministicExternalWorkFake(unsupported_ops=frozenset({"create_work"}))
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-err"}),
    )
    result = adapter.create_and_map(request, principal_id="u1", tenant_id="tenant-a")
    assert result.used is False
    assert result.reason == "external_work_error"
    assert result.provider_mutation_dispatched is True
    assert result.error_code == ExternalWorkErrorCode.OPERATION_NOT_SUPPORTED
    assert result.error_message is not None
    assert "create_work" in result.error_message.lower() or "not supported" in result.error_message.lower()


@pytest.mark.unit
@pytest.mark.gate
@pytest.mark.parametrize(
    "fault",
    [RuntimeError("connection reset"), ProviderInvocationPersistenceError("outcome write failed")],
)
def test_unstructured_fault_after_dispatch_records_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    fault: Exception,
) -> None:
    fake = DeterministicExternalWorkFake()

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise fault

    monkeypatch.setattr(fake, "create_work", _raise)
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-post-dispatch"}),
    )
    result = adapter.create_and_map(request, principal_id="u1", tenant_id="tenant-a")
    assert result.used is False
    assert result.provider_mutation_dispatched is True
    assert result.reason == "external_work_error"
    assert result.error_code == ExternalWorkErrorCode.PROVIDER_OUTCOME_UNCERTAIN
    assert result.error_retryable is False
    assert result.error_message is not None
    assert str(fault) in result.error_message


@pytest.mark.unit
@pytest.mark.gate
def test_fault_before_dispatch_is_authorization_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = DeterministicExternalWorkFake()
    adapter = _adapter(fake)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("policy backend down")

    monkeypatch.setattr(adapter.authorization_boundary, "authorize_and_execute", _raise)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-pre-dispatch"}),
    )
    result = adapter.create_and_map(request, principal_id="u1", tenant_id="tenant-a")
    assert result.used is False
    assert result.reason == "side_effect_authorization_failed"
    assert result.provider_mutation_dispatched is False
    assert fake.create_calls == 0


@pytest.mark.unit
@pytest.mark.gate
def test_forward_quote_acceptance_does_not_decide() -> None:
    fake = DeterministicExternalWorkFake()
    adapter = _adapter(fake)
    request = adapter.build_create_request(
        task_id=_TASK,
        run_id=_RUN,
        metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-acc"}),
    )
    created = adapter.create_and_map(request, enrich=False, principal_id="u1", tenant_id="tenant-a")
    assert created.snapshot is not None and created.quote is not None
    acceptance = _acceptance(quote_id=created.quote.quote_id)
    forwarded = adapter.forward_quote_acceptance(
        created.snapshot.correlation,
        acceptance,
        idempotency_key="idem-accept-1",
        workspace_id="workspace-a",
    )
    assert forwarded.used is True
    assert forwarded.status == ExternalWorkStatus.ACCEPTED
    source = _ADAPTER_PY.read_text(encoding="utf-8")
    assert "submit_quote_acceptance" in source
    assert "Evidence ≠ authorization" in source or "does not decide" in source.lower()


@pytest.mark.unit
@pytest.mark.gate
def test_adapt_from_step_metadata_missing_integration() -> None:
    result = adapt_from_step_metadata(
        None,
        task_id=_TASK,
        run_id=_RUN,
        message="hi",
        metadata=_meta(),
    )
    assert result.used is False
    assert result.reason == "external_work_integration_missing"


@pytest.mark.unit
@pytest.mark.gate
def test_adapt_from_step_metadata_with_acceptance_forward() -> None:
    fake = DeterministicExternalWorkFake()
    policy = _allow_policy()
    # First create to learn quote id, then full path with acceptance in metadata.
    bootstrap = _adapter(fake, policy=policy).create_and_map(
        _adapter(fake, policy=policy).build_create_request(
            task_id=_TASK,
            run_id=_RUN,
            metadata=_meta(**{META_IDEMPOTENCY_KEY: "idem-meta-boot"}),
        ),
        enrich=False,
        principal_id="u1",
        tenant_id="tenant-a",
    )
    assert bootstrap.quote is not None
    result = adapt_from_step_metadata(
        fake,
        task_id=_TASK,
        run_id=_RUN,
        message="scope",
        metadata=_meta(
            **{
                META_IDEMPOTENCY_KEY: "idem-meta-boot",
                META_QUOTE_ACCEPTANCE: _acceptance(quote_id=bootstrap.quote.quote_id),
                META_ACCEPTANCE_IDEMPOTENCY_KEY: "idem-accept-meta",
            }
        ),
        authorization_boundary=allow_adapter(DeterministicExternalWorkFake(), policy=policy)[0].authorization_boundary,
    )
    assert result.used is True
    assert result.status == ExternalWorkStatus.ACCEPTED


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.gate
async def test_agent_run_with_injected_fake() -> None:
    fake = DeterministicExternalWorkFake()
    policy = _allow_policy()
    task_id = mint_task_id()
    run_id = mint_run_id()
    boundary = allow_adapter(
        DeterministicExternalWorkFake(),
        policy=policy,
        active_task_id=task_id,
    )[0].authorization_boundary
    agent = ExternalContractorAdapterAgent(
        external_work=fake,
        authorization_boundary=boundary,
    )
    with canonical_agent_run_smoke_scope("agent-smoke", tenant_id="t1", principal_id="u1"):
        result = await agent.run(
            AgentRunRequest(
                input="map external work",
                identity=RequestIdentity(tenant_id="t1", user_id="u1"),
                agent_id="external_contractor_adapter",
                metadata=_meta(
                    **{
                        "task_id": task_id,
                        "run_id": run_id,
                        META_IDEMPOTENCY_KEY: "idem-agent-run",
                        "external_work.principal_id": "u1",
                        "external_work.tenant_id": "tenant-a",
                        "external_work.workspace_ref": "workspace-a",
                    }
                ),
            )
        )
    assert result.status == AgentRunStatus.SUCCEEDED
    output = result.output
    assert isinstance(output, dict)
    domain = output.get("domain_summary")
    assert isinstance(domain, dict)
    assert domain.get("used") is True
    # GEC-4: quote without continuation evidence surfaces a blocker (not a decision).
    assert domain.get("reason") == "continuation_blocked"
    assert isinstance(domain.get("continuation"), dict)
    assert domain["continuation"].get("reason") == "quote"
    assert "external_contractor.adapt" in str(output)


@pytest.mark.unit
@pytest.mark.gate
def test_no_transport_or_application_imports() -> None:
    forbidden_modules = {
        "httpx",
        "requests",
        "aiohttp",
        "urllib",
        "urllib3",
        "http.client",
        "applications",
        "governed_contractor_application",
    }
    for path in (_ADAPTER_PY, _AGENT_PY, _DOMAIN_PY):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_modules, f"{path}: import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_modules, f"{path}: from {node.module}"


@pytest.mark.unit
@pytest.mark.gate
def test_no_provider_specific_branching() -> None:
    source = _ADAPTER_PY.read_text(encoding="utf-8")
    lowered = source.lower()
    for needle in (
        'provider == "a2a"',
        "provider == 'a2a'",
        'provider == "rest"',
        "provider == 'rest'",
        "provider.protocol",
        "if protocol ==",
    ):
        assert needle not in lowered


@pytest.mark.unit
@pytest.mark.gate
def test_external_work_error_is_structured_not_http() -> None:
    err = ExternalWorkError(
        "boom",
        code=ExternalWorkErrorCode.TRANSIENT_REMOTE_FAILURE,
        provider_id="gec3_deterministic_fake",
    )
    assert err.retryable is True
    assert not isinstance(err, OSError)
