# © Artur Czarnecki. All rights reserved.

"""One composed Studio over the platform reference stores, walked through the API door.

Test doubles, each standing for an owner outside SFX: the sandbox runtime (``execute`` only),
the external scanners (semgrep, pip-audit),
the SEF-X delivery evidence,
the SEF-X handoff port where a test names it and the decision ledger's read side.
Everything else is the composed product.
"""

from __future__ import annotations

import base64
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog.reuse import PROBLEM_KIND
from agents.scenario_factory.customer import CustomerAccess
from agents.scenario_factory.discovery.interview import Assumption, submit_answer
from agents.scenario_factory.dossier.assembler import DossierRequest
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter
from agents.scenario_factory.intake.erasure import ObjectStorageContentEraser
from agents.scenario_factory.jobs import EngineeringJobService
from agents.scenario_factory.persistence import (
    LifecycleStore,
    ScenarioCheckpointStore,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.safety import SafetyGateService
from agents.scenario_factory.services.approvals import RecordedBlueprintApprovals
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.takeover.scenario_list import OperatorSignature, ScenarioList, ScenarioRow
from agents.scenario_factory.tests.blueprint.support import _UnusedRuntimeEvaluator
from agents.scenario_factory.tests.deployment.support import DurableStore
from agents.scenario_factory.tests.execution import support as execution
from agents.scenario_factory.tests.intake import support as intake
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from agents.scenario_factory.tests.resolution import support as resolution
from agents.scenario_factory.tests.safety.support import FakeScanners
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAssignmentRepository,
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeDecisionBindingRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkItemExecutionLinkRepository,
    InMemoryWorkItemRepository,
    InMemoryWorkspaceMembershipRepository,
    open_in_memory_artifact_repositories,
)
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.collaborative_work.repository import (
    CreateCollaborativeOperationPolicyProfileCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.collaborative_work import (
    CollaborativeOperationPolicyProfileStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
    work_item_resource_scope,
)
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.vendor_knowledge.tenant_connection_document_store import (
    DocumentStoreTenantConnectionRepository,
)

from scenario_studio_application.host.composition import (
    CollaborativeWorkResources,
    JobResources,
    SandboxResources,
    StudioResources,
    compose_ports,
)
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import api_client, bearer

TENANT = "tenant-a"
WORKSPACE = "workspace-a"
SCENARIO = "ref1"
WORK_ITEM = "work-item-ref1"
LISTED_PATH = "platform_proofs/scenarios/synthetic_orders"
MISSION_ID = "mission-1"
SCOPE = SfxScope(TENANT, WORKSPACE)
#: Opens the scenario, writes the artifacts and records the qualification.
OPERATOR = "user-operator"
#: A second human: approves the blueprint and certifies.
APPROVER = "user-approver"
#: A third human: authored nothing of the dossier, so releases it.
RELEASER = "user-releaser"
NOW = "2026-02-01T00:00:00.000000Z"


class SefDeliveryDouble:
    """Test double of SEF-X: the scaffold files, delivered with the evidence only SEF-X can state.

    ``failures`` are raised by the next hand-offs, in order.
    """

    def __init__(self, scaffold: Any) -> None:
        self._scaffold = scaffold
        self.failures: list[Exception] = []

    def hand_off(self, **hand_off: Any) -> Any:
        if self.failures:
            raise self.failures.pop(0)
        result = self._scaffold.hand_off(**hand_off)
        assert result.output is not None
        output = result.output.model_copy(
            update={"delivery_manifest_digest": "sha256:" + "d" * 64, "evidence_bundle_digest": "sha256:" + "e" * 64}
        )
        return result.model_copy(update={"output": output})


@dataclass(frozen=True)
class SandboxRuntimeDouble(execution.SandboxRuntimeBinding):
    """Test double of the runtime: it answers each case instead of executing the scenario task."""

    answer: str = ""

    async def execute(self, *, message: str, user_id: str, task_id: Any) -> Any:
        request = execution.ScenarioExecutionRequest(
            tenant_id=self.tenant_id, message=message, user_id=user_id, task_id=task_id
        )
        return await execution.Runtime(behaviour={message: self.answer}).execute(self.composition, request)


def _listed() -> ScenarioList:
    """A synthetic scenario list of one described scenario."""
    row = ScenarioRow(
        path=LISTED_PATH,
        kind="BUSINESS_SCENARIO",
        disposition="GENERATE",
        reason="synthetic",
        order=1,
        state="DESCRIPTION_ONLY",
        description_sources=(),
        missing=(),
        factory_record=None,
    )
    signature = OperatorSignature(signed_by=None, signed_on=None)
    return ScenarioList(schema_version="sfx.existing_scenario_list.v1", operator_signature=signature, rows=(row,))


def _composition(tenant_id: str) -> Any:
    """The execution double of a scenario composition of one tenant."""
    return execution.Composition(execution.environment(), tenant_id=tenant_id)


def _members() -> tuple[InMemoryWorkspaceMembershipRepository, InMemoryPrincipalAuthorityRepository]:
    memberships = InMemoryWorkspaceMembershipRepository()
    authority = InMemoryPrincipalAuthorityRepository()
    for user_id, role in (
        (OPERATOR, WorkspaceMembershipRole.MEMBER),
        (APPROVER, WorkspaceMembershipRole.MEMBER),
        (RELEASER, WorkspaceMembershipRole.MEMBER),
        ("user-observer", WorkspaceMembershipRole.OBSERVER),
    ):
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                membership_id=f"membership-{user_id}",
                principal_id=user_id,
                role=role,
                status=MembershipStatus.ACTIVE,
            )
        )
        authority.create(
            CreatePrincipalAuthorityGrantCommand(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                authority_grant_id=f"grant-{user_id}",
                principal_id=user_id,
                authority_scopes=(work_item_resource_scope(work_item_id=WORK_ITEM),),
            )
        )
    return memberships, authority


class Studio:
    """The composed ports and one scenario walked through the API door."""

    def __init__(self, root: Path, *, door: str = "STUDIO") -> None:
        # Outside ``root``: a test directory is too deep for the generated tree on Windows.
        self._generated = tempfile.TemporaryDirectory(prefix="sfx-", ignore_cleanup_errors=True)
        self.generated = Path(self._generated.name)
        artifacts = open_in_memory_artifact_repositories()
        work_items = InMemoryWorkItemRepository()
        bindings = InMemoryCollaborativeDecisionBindingRepository()
        memberships, authority = _members()
        profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
        profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
                authority_scope=work_item_resource_scope(work_item_id=WORK_ITEM),
                workspace_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                runtime_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                meaningful_side_effect_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
            )
        )
        policies = InMemoryCollaborativePolicyRepository()
        gate = CollaborativeWorkEnforcementGate(
            profile_repository=profiles,
            authority_resolver=CollaborativeWorkAuthorityResolver(
                membership_repository=memberships,
                delegation_repository=InMemoryAuthorityDelegationRepository(),
                principal_authority_repository=authority,
            ),
            policy_evaluator=CollaborativePolicyEvaluator(policies),
            runtime_policy_evaluator=_UnusedRuntimeEvaluator(),
        )
        self.human_records = InMemoryHumanDecisionPersistence()
        self._content = DictObjectStorage()
        resources = StudioResources(
            content_eraser=ObjectStorageContentEraser(self._content),
            customer_access=CustomerAccess(
                memberships=memberships, authority=authority, profiles=profiles, policies=policies
            ),
            write_ledger=InMemoryIdempotencyStore(),
            runtime_root=self.generated / "runtime",
            export_root=self.generated / "exports",
            tenant_connections=DocumentStoreTenantConnectionRepository(InMemoryDocumentStore()),
            decisions=PlatformApprovalDecisions(
                human_records=self.human_records,
                finalizations=InMemoryDecisionFinalizationPersistence(),
            ),
            collaborative_work=CollaborativeWorkResources(
                work_items=work_items,
                artifacts=artifacts.artifact,
                versions=artifacts.version,
                publication=artifacts.publication,
                content=ObjectStorageArtifactContentStore(self._content),
                decision_bindings=bindings,
                enforcement_gate=gate,
                memberships=memberships,
            ),
            jobs=JobResources(
                documents=DurableStore(root / "documents.jsonl"),
                checkpoints=SQLiteTaskCheckpointStore(db_path=root / "checkpoints.sqlite"),
                assignments=InMemoryAssignmentRepository(),
                execution_links=InMemoryWorkItemExecutionLinkRepository(),
                retry_policy=RetryPolicy(
                    max_retries=0,
                    initial_backoff_seconds=0.0,
                    backoff_multiplier=1.0,
                    max_backoff_seconds=None,
                    jitter=False,
                    retry_on_lock_conflict=False,
                    retry_on_handler_exception=False,
                ),
            ),
            sandbox=SandboxResources(
                runtimes=lambda tenant, _delivered: SandboxRuntimeDouble(_composition(tenant)),
                requests=execution.Requests(TENANT),
                replay=cast(Any, execution.Replay()),
                metrics=cast(Any, execution.Metrics()),
                measurement=execution.Source(),
            ),
            capability_catalog=resolution.catalog(),
            scenario_list=_listed(),
        )
        assert resources.jobs is not None
        jobs_resources = resources.jobs
        composed = compose_ports(
            resources,
            workspace_root=self._generated.name,
            job_worker_principal_id="worker-1",
            sandbox_budgets=execution.BUDGETS.model_dump_json(),
            host_tenant_id=TENANT,
        )
        #: What opening a customer in another workspace writes to.
        self.memberships = memberships
        assert composed.records is not None and composed.approvals is not None
        self.sef = SefDeliveryDouble(
            DeterministicScaffoldAdapter(RecordedBlueprintApprovals(composed.records, composed.approvals))
        )
        jobs = EngineeringJobService(
            records=composed.records,
            checkpoints=ScenarioCheckpointStore(jobs_resources.checkpoints),
            queue=DocumentStoreTaskQueue(jobs_resources.documents),
            assignments=jobs_resources.assignments,
            execution_links=jobs_resources.execution_links,
            port=self.sef,
            retry_policy=jobs_resources.retry_policy,
        )
        #: What the runtime double answers to every case.
        self.answer = "ACCEPTED"
        self.ports: SfxPorts = replace(
            composed,
            jobs=jobs,
            malware_scanner=intake.MarkerScannerDouble(),
            # semgrep and pip-audit are external tools: canned answers, real ruff.
            safety=SafetyGateService(runner=FakeScanners()),
            sandbox_runtime=lambda tenant, _delivered: SandboxRuntimeDouble(
                _composition(tenant),
                answer=self.answer,
            ),
        )
        self.records = composed.records
        self.door = door
        self.client = api_client(self.ports, door=door)

    # The door.

    def post(self, operation_id: str, user: str = OPERATOR, **body: Any) -> tuple[int, dict[str, Any]]:
        content: dict[str, Any] = {"workspace_id": WORKSPACE, **body}
        response = self.client.post(
            route_path(operation_id),
            json=content,
            params={"workspace": content["workspace_id"]},
            headers=bearer(TENANT, user),
        )
        return response.status_code, response.json()

    def ok(self, operation_id: str, user: str = OPERATOR, **body: Any) -> dict[str, Any]:
        status, result = self.post(operation_id, user, **body)
        assert status == 200, (operation_id, result)
        return result["record"]

    def on(self, operation_id: str, user: str = OPERATOR, **body: Any) -> dict[str, Any]:
        """``ok`` for a command that names the scenario."""
        return self.ok(operation_id, user, scenario_id=SCENARIO, **body)

    def refused(self, operation_id: str, user: str = OPERATOR, **body: Any) -> str:
        status, result = self.post(operation_id, user, **body)
        assert status != 200, (operation_id, result)
        return result["sfx.error"]["code"]

    def stored(self) -> tuple[str, ...]:
        """The key of every record body kept so far."""
        return tuple(sorted(self._content.objects))

    # What the lifecycle says.

    def states(self) -> list[str]:
        history = LifecycleStore(self.records).history(SCOPE, SCENARIO)
        return [record.to for record in history if record.event_kind == "TRANSITION"]

    def state(self) -> str:
        head = LifecycleStore(self.records).current(SCOPE, SCENARIO)
        assert head is not None
        return head.to

    # The walk, one step per method; each returns the record of its operation.

    def open(self) -> dict[str, Any]:
        return self.on(
            "sfx.open_scenario",
            work_item_id=WORK_ITEM,
            problem_text_untrusted="Invoices are checked by hand.",
            language="en",
            domain="finance",
            business_objective="Validate invoices",
            success_criteria=[{"criterion_id": "G1", "statement": "Every invoice is checked"}],
            data_classification="INTERNAL",
        )

    def discover(self) -> None:
        view = self.on("sfx.discovery_turn", action="START")
        for _ in range(30):
            if not view["next_question_id"]:
                return
            view = self.on(
                "sfx.discovery_turn", action="ANSWER", question_id=view["next_question_id"], answer="one line"
            )
        raise AssertionError("discovery does not finish")

    def assume(self, statement: str = "Invoices arrive as PDF files.") -> str:
        """Answer the goals question with one model assumption; no operation records assumptions."""
        view = self.on("sfx.discovery_turn", action="START")
        discovery = self.ports.discovery_records
        assert discovery is not None
        problem = self.records.current(SCOPE, sfx_artifact_id(SCENARIO, PROBLEM_KIND), c.BusinessProblemStatement)
        record = discovery.load_discovery(
            tenant_id=TENANT, workspace_id=WORKSPACE, artifact_id=view["discovery"]["artifact_id"]
        )
        assert problem is not None and record is not None
        discovery.append_discovery(
            submit_answer(
                SCOPE,
                problem,
                record,
                question_id=view["next_question_id"],
                answer="Match every invoice.",
                answered_by=c.PrincipalRef(principal_id=OPERATOR, actor_kind="HUMAN"),
                created_at=self.ports.clock().isoformat(),
                assumptions=(Assumption(statement, 6000),),
            )
        )
        return "assume:0-1"

    def specify(self, **edits: Any) -> dict[str, Any]:
        # Only an L2 blueprint runs in the sandbox.
        self.specification = self.on(
            "sfx.store_specification",
            scenario_slug="invoice_validation",
            edits={"authority_level_requested": "L2", **edits},
        )
        return self.specification

    def truth(self) -> dict[str, Any]:
        spec = self.specification
        return {
            "specification_ref": _ref(spec, "sfx.business_scenario_specification.v1"),
            "criteria": [
                {
                    "criterion_id": item["criterion_id"],
                    "oracle": {
                        "case_id": "oracle",
                        "kind": "NEGATIVE",
                        "description": item["statement"],
                        "fixture_ref": "fixture.invoice",
                        "expected_outcome": "ACCEPTED",
                    },
                }
                for item in spec["acceptance_criteria"]
            ],
        }

    def mission(self) -> None:
        self.on("sfx.store_mission", mission_id=MISSION_ID, execution_mode="MANUAL", acceptance_truth=self.truth())
        self.intake_fixture()

    def intake_fixture(self) -> dict[str, Any]:
        """The released input every case of the truth names."""
        source = {
            "source_id": "fixture.invoice",
            "source_kind": "JSON",
            "origin": "upload",
            "data_classification": "SYNTHETIC_LAB",
            "allowed_use_scope": "FIXTURE_ONLY",
            "content_base64": base64.b64encode(b'{"invoice":"1","total":"10.00"}').decode("ascii"),
        }
        return self.on("sfx.intake_sources", mission_id=MISSION_ID, sources=[source])

    def design_body(self) -> dict[str, Any]:
        return {"claims": _claims(), "agents": _agents(), "tools": _tools()}

    def design(self, *, role: str = "matches") -> dict[str, Any]:
        """Another ``role`` of the agent is another design."""
        body = self.design_body()
        body["agents"][0]["role"] = role
        self.blueprint = self.on("sfx.store_blueprint", **body)
        self.blueprint_ref = _ref(self.blueprint, "sfx.scenario_blueprint.v1")
        return self.blueprint

    def approval_body(self) -> dict[str, Any]:
        return {
            "blueprint_ref": self.blueprint_ref,
            "reviewed_digest": self.blueprint["canonical_digest"],
            "reason": "The design matches the stated goal.",
        }

    def approve(self) -> dict[str, Any]:
        self.approval = self.on("sfx.approve_blueprint", APPROVER, **self.approval_body())
        return self.approval

    def plan(self) -> dict[str, Any]:
        planning = {
            "specification": self.specification,
            "blueprint": self.blueprint,
            "acceptance_truth": self.truth(),
            "created_at": NOW,
            "created_by": {"principal_id": OPERATOR, "actor_kind": "HUMAN"},
        }
        self.test_plan = self.ok("sfx.plan_tests", approval_ref=self.approval["binding_id"], planning=planning)
        return self.test_plan

    def handoff(self, request_id: str = "handoff-1") -> dict[str, Any]:
        """A scaffold handoff request of the approved blueprint, authored by the operator."""
        blueprint = self.blueprint
        return c.EngineeringHandoffRequest.sealed(
            tenant_id=TENANT,
            workspace_id=WORKSPACE,
            work_item_id=WORK_ITEM,
            scenario_id=SCENARIO,
            artifact_id=f"sfx:{SCENARIO}:{request_id}",
            version=1,
            created_at=NOW,
            created_by={"principal_id": OPERATOR, "actor_kind": "HUMAN"},
            blueprint_ref=self.blueprint_ref,
            blueprint_digest=blueprint["canonical_digest"],
            approval_ref=self.approval["binding_id"],
            mode="DETERMINISTIC_SCAFFOLD",
            workspace_path=blueprint["workspace_path"],
            sef_intent_draft=None,
        ).model_dump(mode="json")

    def submit(self, request_id: str = "handoff-1") -> dict[str, Any]:
        self.job = self.ok("sfx.submit_engineering", request=self.handoff(request_id))
        return self.job

    def job_id(self) -> str:
        return self.job["artifact_id"].rsplit(":", 1)[1]

    def run_job(self) -> dict[str, Any]:
        self.job = self.on("sfx.run_job", job_id=self.job_id())
        return self.job

    def sandbox(self, run_id: str = "run-1") -> dict[str, Any]:
        self.on("sfx.check_safety", job_id=self.job_id())
        self.run_id = run_id
        return self.on("sfx.run_sandbox", **self.sandbox_body(run_id))

    def sandbox_body(self, run_id: str) -> dict[str, Any]:
        return {
            "job_id": self.job_id(),
            "run_id": run_id,
            "test_plan_ref": _ref(self.test_plan, "sfx.scenario_test_plan.v1"),
        }

    def evaluation_body(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id(),
            "run_id": self.run_id,
            "mission_id": MISSION_ID,
            "candidate_id": "candidate-1",
        }

    def evaluate(self) -> dict[str, Any]:
        return self.on("sfx.evaluate_run", acceptance_truth=self.truth(), **self.evaluation_body())

    def record_qualification(self, verdict: str = "PASS", check: str = "PASS") -> dict[str, Any]:
        self.qualification = self.on(
            "sfx.record_qualification",
            checks=[{"check_id": "HO-1", "status": check, "evidence_ref": "evidence-review"}],
            verdict=verdict,
            limitations=[],
            **self.evaluation_body(),
        )
        return self.qualification

    def certification_body(self) -> dict[str, Any]:
        return {
            "qualification_ref": _ref(self.qualification, "sfx.scenario_qualification_record.v1"),
            "reviewed_digest": self.qualification["canonical_digest"],
        }

    def certify(self) -> dict[str, Any]:
        self.certified = self.on("sfx.certify_sandbox", APPROVER, **self.certification_body())
        return self.certified

    def assemble(self) -> dict[str, Any]:
        self.assembly = self.ok("sfx.dossier_assemble", **self.dossier_body())
        return self.assembly

    def dossier_body(self) -> dict[str, Any]:
        """Stores the integration plan the dossier names."""
        plan = self.seed_integration_plan()
        request = DossierRequest.sealed(
            tenant_id=TENANT,
            workspace_id=WORKSPACE,
            scenario_id=SCENARIO,
            engineering_job_ref=_ref(self.job, "sfx.engineering_job_record.v1"),
            integration_plan_ref=plan.artifact_ref(),
            qualification_record_refs=(_ref(self.certified, "sfx.scenario_qualification_record.v1"),),
            mission_id=MISSION_ID,
            candidate_id="candidate-1",
            run_id=self.run_id,
            report_refs=(),
            adversarial_result_refs=(),
        )
        return request.model_dump(mode="json")

    def export_body(self) -> dict[str, Any]:
        dossier = self.assembly["dossier"]
        assert dossier is not None, self.assembly["missing"]
        return {
            "dossier_ref": _ref(dossier, "sfx.scenario_admission_dossier.v1"),
            "reviewed_digest": dossier["canonical_digest"],
            "reason": "The dossier is complete.",
        }

    def export(self) -> dict[str, Any]:
        return self.on("sfx.approve_dossier_export", RELEASER, **self.export_body())

    def walk_to(self, state: str) -> None:
        """Every step from the opening until the lifecycle reaches ``state``."""
        steps = (
            ("DRAFT", self.open),
            ("DISCOVERED", self.discover),
            ("SPECIFIED", self.specify),
            ("BLUEPRINTED", self._design_with_mission),
            ("APPROVED", self.approve),
            ("BUILDING", self._plan_and_submit),
            ("BUILT", self.run_job),
            ("SANDBOX_TESTED", self._test),
            ("SANDBOX_CERTIFIED", self._certify),
            ("ADMISSION_DOSSIER_READY", self._dossier),
        )
        for reached, step in steps:
            step()
            assert self.state() == reached, (self.state(), reached)
            if reached == state:
                return
        raise AssertionError(f"the walk does not reach {state}")

    def _design_with_mission(self) -> None:
        self.mission()
        self.design()

    def _plan_and_submit(self) -> None:
        self.plan()
        self.submit()

    def _test(self) -> None:
        self.sandbox()
        self.seed_candidate()
        self.evaluate()

    def _certify(self) -> None:
        self.record_qualification()
        self.certify()

    def _dossier(self) -> None:
        self.assemble()
        self.export()

    def iteration_body(self, candidate_id: str = "candidate-1") -> dict[str, Any]:
        return {"job_id": self.job_id(), "mission_id": MISSION_ID, "candidate_id": candidate_id}

    def seed_candidate(self, candidate_id: str = "candidate-1") -> dict[str, Any]:
        return self.on("sfx.record_iteration", **self.iteration_body(candidate_id))

    def integration_body(self) -> dict[str, Any]:
        specification = self.records.get(
            SCOPE, self.specification["artifact_id"], self.specification["version"], c.BusinessScenarioSpecification
        )
        assert specification is not None
        return {
            "blueprint_ref": _ref(self.blueprint, "sfx.scenario_blueprint.v1"),
            "integrations": [
                {
                    "integration_id": item.integration_id,
                    "kind": "FIXTURE_ADAPTER",
                    "adapter_ref": "erp.adapter",
                    "settings": {},
                    "secret_refs": [],
                    "network_egress": {"mode": "DENY_ALL", "allowlist": []},
                    "prod_q_required": False,
                }
                for item in specification.integrations_required
            ],
        }

    def seed_integration_plan(self) -> c.IntegrationSetupPlan:
        stored = self.on("sfx.store_integration_plan", **self.integration_body())
        plan = self.records.get(SCOPE, stored["artifact_id"], stored["version"], c.IntegrationSetupPlan)
        assert plan is not None
        return plan


def _ref(record: dict[str, Any], schema_id: str) -> dict[str, Any]:
    return {
        "artifact_id": record["artifact_id"],
        "version": record["version"],
        "schema_id": schema_id,
        "canonical_digest": record["canonical_digest"],
    }


def _claims() -> list[dict[str, Any]]:
    return [resolution.claim("BR-001", "rules.vat_check").model_dump(mode="json")]


def _agents() -> list[dict[str, Any]]:
    return [{"agent_id": "matcher", "role": "matches", "lifecycle_state": "experimental"}]


def _tools() -> list[dict[str, Any]]:
    return [{"tool_id": "tool:tools.ref1:rules.vat_check", "side_effect": "NONE"}]


def _at() -> Any:
    from datetime import datetime

    return datetime.fromisoformat(NOW)
