# © Artur Czarnecki. All rights reserved.

"""Test-only world: a recorded REF-1 chain over the real SFX store and in-memory repositories."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryWorkItemRepository,
)

from agents.scenario_factory import contracts as c
from agents.scenario_factory.evaluation.contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from agents.scenario_factory.evaluation.service import REPORT_KIND, VERDICT_KIND, evaluation_artifact_id
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.safety import RecordedSafetyGates
from agents.scenario_factory.safety.results import GateResult, GateStatus, SafetyGate, SafetyReport
from agents.scenario_factory.tests.blueprint.support import TENANT, WORK_ITEM, WORKSPACE, Harness
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from agents.scenario_factory.tests.ref1_fixtures import AGENT, HUMAN, build

SCOPE = SfxScope(TENANT, WORKSPACE)
FOREIGN = SfxScope("tenant-other", WORKSPACE)
SCENARIO = "ref1"
AT = datetime(2026, 1, 20, tzinfo=UTC)
ACTOR = c.PrincipalRef(principal_id="user-requester", actor_kind="HUMAN")
TREE = "sha256:" + "c" * 64
BUNDLE = "sha256:" + "d" * 64
RUN = ("m-1", "cand-1", "run-1")


def later(minutes: int) -> datetime:
    return AT + timedelta(minutes=minutes)


def aid(kind: str) -> str:
    return sfx_artifact_id(SCENARIO, kind)


@dataclass
class Chain:
    records: dict[str, Any]
    verdict: ScenarioEvaluationVerdict | None = None

    def ref(self, name: str) -> c.ArtifactVersionRef:
        return self.records[name].artifact_ref()


class World:
    def __init__(self) -> None:
        self.harness = Harness()
        work_items = InMemoryWorkItemRepository()
        artifacts = self.harness.artifacts
        self.content = DictObjectStorage()
        self.records = SfxArtifactStore(
            work_items=work_items,
            artifacts=artifacts.artifact,
            versions=artifacts.version,
            publication=artifacts.publication,
            content=ObjectStorageArtifactContentStore(self.content),
            decision_bindings=self.harness.bindings,
        )
        self.records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id="user-author", at=AT)

    def put(self, record: c.SfxArtifactRecord) -> c.SfxArtifactRecord:
        self.records.append_envelope(SCOPE, record)
        return record

    def chain(
        self,
        *,
        bundle: str | None = BUNDLE,
        prod_q: bool = True,
        gates_pass: bool = True,
        verdict: str = "PASS",
        certified: bool = True,
        authors: Mapping[str, str] | None = None,
        first_spec_author: str | None = None,
        built: c.PackageIdentity | None = None,
    ) -> Chain:
        """``authors`` names the writer of single records; ``first_spec_author`` wrote specification version 1.

        ``built`` is the identity of a package that was really generated.
        """
        r: dict[str, Any] = {}

        def put(name: str, contract: type[Any], kind: str, **fields: Any) -> None:
            if authors and name in authors:
                fields["created_by"] = {"principal_id": authors[name], "actor_kind": "HUMAN"}
            r[name] = self.put(build(contract, artifact_id=aid(kind), **fields))

        put("problem", c.BusinessProblemStatement, "problem-statement")
        put("discovery", c.DiscoveryRecord, "discovery", problem_statement_ref=r["problem"].artifact_ref())
        found = r["discovery"].artifact_ref()
        if first_spec_author is not None:
            self.put(
                build(
                    c.BusinessScenarioSpecification,
                    artifact_id=aid("specification"),
                    discovery_record_ref=found,
                    created_by={"principal_id": first_spec_author, "actor_kind": "HUMAN"},
                )
            )
        put(
            "spec",
            c.BusinessScenarioSpecification,
            "specification",
            discovery_record_ref=found,
            version=1 if first_spec_author is None else 2,
        )
        put("resolution", c.CapabilityResolutionReport, "resolution", specification_ref=r["spec"].artifact_ref())
        put(
            "blueprint",
            c.ScenarioBlueprint,
            "blueprint",
            specification_ref=r["spec"].artifact_ref(),
            resolution_report_ref=r["resolution"].artifact_ref(),
        )
        blueprint = r["blueprint"]
        integration = {
            "integration_id": "erp",
            "kind": "LIVE_VENDOR" if prod_q else "FIXTURE_ADAPTER",
            "adapter_ref": "erp.adapter",
            "settings": {},
            "secret_refs": [],
            "network_egress": {"mode": "DENY_ALL", "allowlist": []},
            "prod_q_required": prod_q,
        }
        put(
            "plan",
            c.IntegrationSetupPlan,
            "integrations",
            blueprint_ref=blueprint.artifact_ref(),
            integrations=[integration],
        )
        put("test_plan", c.ScenarioTestPlan, "test-plan", blueprint_ref=blueprint.artifact_ref())
        put(
            "handoff",
            c.EngineeringHandoffRequest,
            "handoff",
            blueprint_ref=blueprint.artifact_ref(),
            blueprint_digest=blueprint.canonical_digest,
        )
        package = built or build(c.ScenarioCatalogEntry)
        identity = {
            "package_id": package.package_id,
            "package_version": package.package_version,
            "package_checksum": package.package_checksum,
        }
        put(
            "job",
            c.EngineeringJobRecord,
            "engineering-job",
            handoff_request_ref=r["handoff"].artifact_ref(),
            output={
                "package": identity,
                "generated_tree_digest": TREE,
                "delivery_manifest_digest": None,
                "evidence_bundle_digest": bundle,
            },
        )
        put(
            "qualification",
            c.ScenarioQualificationRecord,
            "qualification",
            package=identity,
            blueprint_digest=blueprint.canonical_digest,
            engineering_job_ref=r["job"].artifact_ref(),
            implementer=AGENT,
            verifier=HUMAN,
        )
        RecordedSafetyGates(self.records).record(
            SCOPE,
            SafetyReport(
                tree_digest=TREE,
                results=tuple(
                    GateResult(
                        gate=gate,
                        status=GateStatus.PASSED if gates_pass else GateStatus.FAILED,
                        tree_digest=TREE,
                        findings=(),
                        notes=(),
                    )
                    for gate in SafetyGate
                ),
            ),
            package_tree_digest=TREE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            created_by=ACTOR,
            created_at="2026-01-20T00:00:00.000000Z",
        )
        chain = Chain(r)
        chain.verdict = self._evaluate(r, identity, verdict)
        self._lifecycle(r, certified=certified)
        return chain

    def _lifecycle(self, r: dict[str, Any], *, certified: bool) -> None:
        """The whole chain up to the sandbox state, so ``LifecycleStore.history`` verifies it."""
        states = ("DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED", "APPROVED", "BUILDING", "BUILT", "SANDBOX_TESTED")
        previous: c.ScenarioLifecycleRecord | None = None
        for sequence, state in enumerate((*states, *(("SANDBOX_CERTIFIED",) if certified else ())), start=1):
            gated = state in ("APPROVED", "SANDBOX_CERTIFIED")
            record = build(
                c.ScenarioLifecycleRecord,
                artifact_id=aid("lifecycle"),
                version=sequence,
                sequence=sequence,
                previous_record_digest=None if previous is None else previous.canonical_digest,
                **{"from": None if previous is None else previous.to},
                to=state,
                subject_artifact_ref=r["blueprint"].artifact_ref() if state == "APPROVED" else None,
                decision_binding_ref=f"binding-{state.lower()}" if gated else None,
            )
            self.records.append_envelope(SCOPE, record)
            previous = record

    def _evaluate(self, r: dict[str, Any], identity: dict[str, str], result: str) -> ScenarioEvaluationVerdict:
        mission_id, candidate_id, run_id = RUN
        verdict = ScenarioEvaluationVerdict.sealed(
            mission_id=mission_id,
            candidate_id=candidate_id,
            run_id=run_id,
            criteria=[{"criterion_id": "REF1-O-02", "result": result, "evidence_refs": []}],
            overall=result,
        )
        self.put(
            ScenarioEvaluationReport.sealed(
                **{
                    name: dict(r["test_plan"])[name]
                    for name in c.SfxArtifactRecord.model_fields
                    if name not in ("canonical_digest", "artifact_id")
                },
                artifact_id=evaluation_artifact_id(SCENARIO, REPORT_KIND, *RUN),
                mission_id=mission_id,
                candidate_id=candidate_id,
                run_id=run_id,
                verdict_digest=verdict.canonical_digest,
                business_verdict=result,
                code_verdict="PASSED",
                blocked_reason=None,
                test_plan_ref=r["test_plan"].artifact_ref(),
                acceptance_truth_digest=BUNDLE,
                package=identity,
                package_tree_digest=TREE,
                engineering_evidence_digests=(),
                cases=(),
                all_test_results_pass=result == "PASS",
            )
        )
        self.records.publish(
            SCOPE,
            verdict,
            work_item_id=WORK_ITEM,
            artifact_id=evaluation_artifact_id(SCENARIO, VERDICT_KIND, *RUN),
            version=1,
            at=AT,
            principal_id="user-evaluator",
        )
        return verdict
