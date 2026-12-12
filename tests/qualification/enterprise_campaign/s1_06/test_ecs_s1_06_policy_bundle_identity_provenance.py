"""ECS-S1-06: policy bundle and identity provenance on the real strict path (V-PROD).

One real strict GCA composition (activated registry projection, real asgi lifespan, real stores) is
shared by the live tests. Clauses covered here:

- recorded decisions carry the real bundle id, revision (version) and digest of an immutable bundle;
- a mutation of live policy after bundle creation does not change the bundle;
- tenant, principal, task, run, execution, attempt, artifact and revision identities agree across
  decision, run record and evidence;
- a synthetic bundle id is rejected.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.evaluated_policy_decision import EvaluatedPolicyDecision
from intergrax.contracts.execution_evidence.boundary_event import (
    ExecutionBoundaryEventV2,
    parse_governed_execution_boundary_event_json,
)
from intergrax.contracts.governed_execution_result import GovernedExecutionResultV2
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.governance.production_governance_composition import (
    ProductionGovernanceCompositionError,
    ProductionGovernanceInputs,
    compose_production_governance_service,
)
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from opentelemetry.exporter.otlp.proto.grpc import _log_exporter as grpc_log_exporter
from opentelemetry.exporter.otlp.proto.http import _log_exporter as http_log_exporter
from opentelemetry.sdk._logs.export import LogRecordExportResult
from pydantic import ValidationError
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support

from governed_contractor_application.host.runtime_policy_bundle_source import (
    load_runtime_policy_bundle_from_path,
)

pytestmark = [pytest.mark.integration]

_SYNTHETIC_ID = "synthetic.bundle.id"


@dataclass(frozen=True)
class _Live:
    fx: Any
    client: Any
    resources: Any
    harness: Any
    root: Path
    prerequisite: Any
    bundle: ImmutableRuntimePolicyBundle


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Live]:
    root = tmp_path_factory.mktemp("ecs_s1_06")
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", "tv-ecs-s1-06-" + secrets.token_urlsafe(32))
        fx = support.build_strict_http_invocation_qual_fixture(
            monkeypatch, root, revision_id="rev-ecs-s1-06", default_agent_id="external_contractor_adapter"
        )
        for module in (grpc_log_exporter, http_log_exporter):
            monkeypatch.setattr(module.OTLPLogExporter, "export", lambda *_: LogRecordExportResult.SUCCESS)
        bundle = support._qual_strict_http_policy_bundle()
        assert isinstance(bundle, ImmutableRuntimePolicyBundle)
        with support.strict_http_qualification_asgi_lifespan(fx) as client:
            prerequisite = support.post_strict_http_create_prerequisite(client, fx, idempotency_key="idem-s106-a")
            yield _Live(
                fx=fx,
                client=client,
                resources=fx.app.state.governed_external_work_host_session_resources,
                harness=fx.app.state.harness_runtime,
                root=root,
                prerequisite=prerequisite,
                bundle=bundle,
            )
    finally:
        support.close_registered_owned_strict_http_invocation_sessions()
        monkeypatch.undo()


def _result(live: _Live, execution_id: str | None = None) -> GovernedExecutionResultV2:
    result = live.resources.host_stores.execution_store.get_result(execution_id or live.prerequisite.execution_id)
    assert isinstance(result, GovernedExecutionResultV2)
    return result


def _identity(bundle: ImmutableRuntimePolicyBundle) -> tuple[str, str, str]:
    return (bundle.bundle_id, bundle.version, bundle.canonical_digest)


def _pre_llm_engines(live: _Live) -> dict[str, RuntimePolicyEngine]:
    execution = live.harness.execution
    return {
        "nexus_loop": execution._orchestration_executor._nexus_loop.policy_engine.runtime,
        "uaep": execution._agent_engine._uaep._policy_engine.runtime,
    }


# --- clause 1: recorded decisions carry the real id, revision and digest -------------------------


def test_recorded_decision_and_evidence_carry_the_real_bundle_identity(live: _Live) -> None:
    result = _result(live)
    decision = result.evaluated_policy_decision
    assert _identity(live.bundle) == (decision.bundle_id, decision.bundle_version, decision.bundle_digest)
    assert live.bundle.canonical_digest == live.bundle.compute_digest()
    assert decision.decision.has_attested_policy_bundle_refs()
    decision.assert_consistent_with_bundle(live.bundle)

    event = parse_governed_execution_boundary_event_json(
        live.resources.host_stores.execution_store.get_event_json(live.prerequisite.execution_id) or ""
    )
    assert isinstance(event, ExecutionBoundaryEventV2)
    assert (event.policy.bundle_id, event.policy.bundle_version, event.policy.bundle_digest) == _identity(live.bundle)


def test_pre_llm_default_allow_decision_carries_the_real_bundle_identity(live: _Live) -> None:
    engines = _pre_llm_engines(live)
    for name, engine in engines.items():
        decision = engine.evaluate_pre_llm(tenant_id=live.fx.tenant_id, principal_id="p-s106", message_count=1)
        assert decision.reason == "pre_llm_default_allow", name
        assert decision.action is PolicyAction.ALLOW, name
        assert (
            decision.policy_bundle_id,
            decision.policy_bundle_version,
            decision.policy_bundle_digest,
        ) == _identity(live.bundle), name


# --- clause 2: live policy mutation does not change the bundle -----------------------------------


def test_live_policy_mutation_after_bundle_creation_does_not_change_the_bundle(live: _Live) -> None:
    before_identity = _identity(live.bundle)
    before_dump = live.bundle.model_dump_json()
    stored_before = live.resources.host_stores.bundle_store.get_bundle(live.bundle.bundle_id, live.bundle.version)
    assert stored_before is not None
    assert stored_before.model_dump_json() == before_dump

    # Mutate the live runtime policy of the running strict host (a distinct, mutable object).
    live_policy = live.harness.env_wiring.policy_bundle
    assert not isinstance(live_policy, ImmutableRuntimePolicyBundle)
    live_policy.domain_fragments["ecs_s1_06_mutation"] = {"rule": "changed after bundle creation"}
    try:
        assert "ecs_s1_06_mutation" in live_policy.domain_fragments
        with pytest.raises(ValidationError):
            live.bundle.bundle_id = "mutated"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            live.bundle.rules[0].effect = "deny"  # type: ignore[misc]
        assert isinstance(live.bundle.rules, tuple)

        # The immutable bundle is unchanged, byte for byte, and its digest still recomputes.
        assert _identity(live.bundle) == before_identity
        assert live.bundle.model_dump_json() == before_dump
        assert live.bundle.compute_digest() == before_identity[2]
        stored_after = live.resources.host_stores.bundle_store.get_bundle(live.bundle.bundle_id, live.bundle.version)
        assert stored_after is not None
        assert stored_after.model_dump_json() == before_dump

        # Decisions evaluated after the mutation still carry the original identity.
        for engine in _pre_llm_engines(live).values():
            stamped = engine.evaluate_pre_llm(tenant_id=live.fx.tenant_id, principal_id="p-s106", message_count=1)
            assert (
                stamped.policy_bundle_id,
                stamped.policy_bundle_version,
                stamped.policy_bundle_digest,
            ) == before_identity
        later = support.post_strict_http_create_prerequisite(live.client, live.fx, idempotency_key="idem-s106-b")
        later_decision = _result(live, later.execution_id).evaluated_policy_decision
        assert (later_decision.bundle_id, later_decision.bundle_version, later_decision.bundle_digest) == (
            before_identity
        )
    finally:
        live_policy.domain_fragments.pop("ecs_s1_06_mutation", None)


def test_bundle_built_from_mutable_rule_sources_is_isolated_from_later_mutation() -> None:
    from datetime import UTC, datetime

    source_rule: dict[str, str] = {"rule_id": "r1", "effect": "allow", "match_action": "a1"}
    source_rules: list[dict[str, str]] = [source_rule]
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="b-s106", version="1", rules=source_rules, issued_at=datetime(2026, 1, 1, tzinfo=UTC)
    )
    digest = bundle.canonical_digest
    source_rule["effect"] = "deny"
    source_rules.append({"rule_id": "r2", "effect": "deny", "match_action": "a2"})
    assert bundle.canonical_digest == digest
    assert bundle.compute_digest() == digest
    assert [(r.rule_id, r.effect) for r in bundle.rules] == [("r1", "allow")]


# --- clause 3: identity agreement across decision, run record and evidence -----------------------


def test_identities_agree_across_decision_run_record_and_evidence(live: _Live) -> None:
    pre = live.prerequisite
    stores = live.resources.host_stores
    result = _result(live)
    decision = result.evaluated_policy_decision

    event = parse_governed_execution_boundary_event_json(stores.execution_store.get_event_json(pre.execution_id) or "")
    assert isinstance(event, ExecutionBoundaryEventV2)
    artifact = stores.bundle_store.get_bundle(decision.bundle_id, decision.bundle_version)
    assert artifact is not None

    # tenant
    records = SQLiteRunRecordStore(str(live.root / "post-run-records.db"), tenant_id=live.fx.tenant_id)
    record = records.get(live.fx.tenant_id, pre.create_run_id)
    with sqlite3.connect(live.root / "post-run-trace.db") as conn:
        trace_tags = [
            json.loads(raw)["tags"]
            for (raw,) in conn.execute("SELECT event_json FROM run_events WHERE run_id = ?", (pre.create_run_id,))
        ]
    assert trace_tags
    assert result.tenant_id == event.tenant_id == records.tenant_id == live.fx.tenant_id
    assert result.proof.tenant_id == result.tenant_id
    assert {tags["tenant_id"] for tags in trace_tags if "tenant_id" in tags} == {live.fx.tenant_id}
    # principal
    assert result.principal_id == event.principal_id == result.proof.principal_id == support._QUAL_PRINCIPAL
    # task
    assert str(result.task_id) == str(event.execution.task_id) == pre.create_task_id
    assert result.provider_invocation.task_id == result.proof.task_id == pre.create_task_id
    assert {tags["task_id"] for tags in trace_tags} == {pre.create_task_id}
    # run (decision, evidence, run record)
    assert str(result.run_id) == str(event.execution.run_id) == record.run_id == pre.create_run_id
    assert result.provider_invocation.run_id == result.proof.run_id == pre.create_run_id
    assert record.status == "completed"
    # execution and attempt
    assert str(result.execution_id) == str(event.execution.execution_id) == pre.execution_id
    assert str(result.attempt_id) == str(event.execution.attempt_id)
    # artifact (the stored immutable bundle) and revision (bundle version)
    assert _identity(artifact) == (decision.bundle_id, decision.bundle_version, decision.bundle_digest)
    assert (event.policy.bundle_id, event.policy.bundle_version, event.policy.bundle_digest) == _identity(artifact)
    assert artifact.compute_digest() == decision.bundle_digest
    assert event.policy.rule_id == decision.matched_rule_id == decision.decision.policy_rule_id
    assert event.policy.action is decision.decision.action


def test_cross_tenant_or_run_lookups_resolve_nothing(live: _Live) -> None:
    from intergrax.runtime.replay.sqlite_replay_store import ReplayRunNotFoundError, ReplayStoreTenantMismatchError

    records = SQLiteRunRecordStore(str(live.root / "post-run-records.db"), tenant_id=live.fx.tenant_id)
    with pytest.raises(ReplayStoreTenantMismatchError):
        records.get(f"{live.fx.tenant_id}-other", live.prerequisite.create_run_id)
    with pytest.raises(ReplayRunNotFoundError):
        records.get(live.fx.tenant_id, "run_00000000000000000000000000000000")


# --- clause 4: a synthetic bundle id is rejected --------------------------------------------------


def test_decision_with_synthetic_bundle_id_is_rejected(live: _Live) -> None:
    decision = _result(live).evaluated_policy_decision
    forged_stamp = decision.decision.model_copy(update={"policy_bundle_id": _SYNTHETIC_ID})
    with pytest.raises(ValueError, match="decision_bundle_id_mismatch"):
        EvaluatedPolicyDecision(
            decision=forged_stamp,
            bundle_id=decision.bundle_id,
            bundle_version=decision.bundle_version,
            bundle_digest=decision.bundle_digest,
            matched_rule_id=decision.matched_rule_id,
            evaluated_at=decision.evaluated_at,
            request_digest=decision.request_digest,
        )
    forged = decision.model_copy(update={"bundle_id": _SYNTHETIC_ID})
    with pytest.raises(ValueError, match="evaluated_bundle_id_mismatch"):
        forged.assert_consistent_with_bundle(live.bundle)
    partial = {"action": PolicyAction.ALLOW, "policy_bundle_id": _SYNTHETIC_ID}
    with pytest.raises(ValueError, match="policy_bundle_provenance_incomplete"):
        PolicyDecision(**partial)


def test_synthetic_bundle_id_is_rejected_at_engine_admission_and_governance_composition(live: _Live) -> None:
    swapped = live.bundle.model_copy(update={"bundle_id": _SYNTHETIC_ID})  # real digest, foreign id
    with pytest.raises(ValueError, match="bundle_canonical_digest_mismatch"):
        RuntimePolicyEngine(admitted_policy_bundle=swapped)
    with pytest.raises(ProductionGovernanceCompositionError, match="does not match recomputed digest"):
        compose_production_governance_service(
            ProductionGovernanceInputs(
                policy_bundle=swapped,
                replay_service=object(),
                metrics_engine=object(),
                history_evaluator=object(),
                replay_policy_config=ExecutionPolicyConfig(),
                metrics_store=object(),
                actions=(),
                history_window=20,
            )
        )
    with pytest.raises(ValueError, match="bundle_id_must_be_non_empty"):
        RuntimePolicyEngine(admitted_policy_bundle=live.bundle.model_copy(update={"bundle_id": " "}))


def test_synthetic_bundle_id_is_rejected_by_the_strict_bundle_source(live: _Live, tmp_path: Path) -> None:
    real = json.loads(live.bundle.model_dump_json())
    swapped = {**real, "bundle_id": _SYNTHETIC_ID}  # real digest kept: content does not match
    swapped_path = tmp_path / "swapped.json"
    swapped_path.write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its content"):
        load_runtime_policy_bundle_from_path(swapped_path)

    undigested = {**real, "bundle_id": _SYNTHETIC_ID, "canonical_digest": ""}
    undigested_path = tmp_path / "undigested.json"
    undigested_path.write_text(json.dumps(undigested), encoding="utf-8")
    with pytest.raises(ValueError, match="requires a canonical_digest"):
        load_runtime_policy_bundle_from_path(undigested_path)

    # A self-consistent bundle under a foreign id is not the pinned real bundle.
    foreign = build_immutable_runtime_policy_bundle(
        bundle_id=_SYNTHETIC_ID,
        version=live.bundle.version,
        rules=tuple(
            PolicyBundleRule(rule_id=r.rule_id, description=r.description, effect=r.effect, match_action=r.match_action)
            for r in live.bundle.rules
        ),
        issued_at=live.bundle.issued_at,
    )
    foreign_path = tmp_path / "foreign.json"
    foreign_path.write_text(foreign.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the pinned digest"):
        load_runtime_policy_bundle_from_path(foreign_path, expected_digest=live.bundle.canonical_digest)
    assert (
        load_runtime_policy_bundle_from_path(
            _write_real(tmp_path, live.bundle), expected_digest=live.bundle.canonical_digest
        )
        == live.bundle
    )


def _write_real(tmp_path: Path, bundle: ImmutableRuntimePolicyBundle) -> Path:
    path = tmp_path / "real.json"
    path.write_text(bundle.model_dump_json(), encoding="utf-8")
    return path
