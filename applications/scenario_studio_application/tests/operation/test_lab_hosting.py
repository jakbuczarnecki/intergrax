# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: the delivered host, started from settings only, runs a due LAB diagnosis.

Only what a machine supplies is a test double: the language model, the sandbox host probe, the malware
scanner and the PostgreSQL job store. The records, the approval, the generated scaffold tree, the
decision file, the child process and the worker are the product's. All data is synthetic.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import SandboxBudgets
from agents.scenario_factory.deployment import (
    AdmissionGate,
    DeploymentOrder,
    DeploymentRefused,
    DeploymentService,
    IncidentService,
    RollbackTarget,
    ScenarioComposer,
    StartPlan,
    SuspensionBoard,
)
from agents.scenario_factory.engineering import generated_tree_digest
from agents.scenario_factory.execution.recorded import SandboxRunRecord
from agents.scenario_factory.jobs.workspace import job_directory
from agents.scenario_factory.measurement.service import LaunchGate, MeasurementPlanService
from agents.scenario_factory.persistence import SfxArtifactStore, sfx_artifact_id
from agents.scenario_factory.persistence.scope import OPPORTUNITY_SIGHTING_KIND
from agents.scenario_factory.scheduling import DiagnosisScheduleService, ScheduleOrder
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import APPROVER, evidence, principal
from agents.scenario_factory.tests.deployment.support import DurableStore, approval_of, terms
from agents.scenario_factory.tests.execution import support as execution
from agents.scenario_factory.tests.measurement.support import AnyApproval
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, at, open_scenario
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.scheduling.support import limits
from fastapi.testclient import TestClient
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.contracts.collaborative_work import WorkArtifactVersionRef
from intergrax.integrations.providers.relational_store.postgresql.config import (
    ENV_POSTGRESQL_DSN,
    ENV_POSTGRESQL_HOST,
    ENV_POSTGRESQL_TENANT_SCHEMA,
)
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore

from scenario_studio_application.host import factory
from scenario_studio_application.host import resources as host_resources
from scenario_studio_application.host.approval_rights import grant_approval_rights
from scenario_studio_application.host.composition import compose_ports
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.membership import add_membership
from scenario_studio_application.host.resources import build_host_resources
from scenario_studio_application.host.sandbox import SandboxEvidence
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.operation import host_worker
from scenario_studio_application.operation.config import configuration_problems
from scenario_studio_application.operation.lab_decisions import TEST_NOTE, FileTestDecisions
from scenario_studio_application.operation.lab_hosting import ScaffoldPackages, ScaffoldRuntimeBuilder
from scenario_studio_application.operation.store_access import open_data_dir
from scenario_studio_application.tests.support import FakeIdentityProvider

pytestmark = pytest.mark.unit

_DEPLOYMENT = "lab-diagnosis"
_DECISION = "decision-lab-1"
_JOB = "job-" + "1" * 32
_EARLIER_DECISION = "decision-lab-0"
_EARLIER_JOB = "job-" + "0" * 32
_BUDGETS = SandboxBudgets(
    max_llm_calls=10,
    max_tool_calls=10,
    max_total_tokens=100_000,
    max_wall_time_seconds=120,
    max_cost_minor_units=1000,
    currency="EUR",
)


@dataclass(frozen=True)
class Installation:
    """What the operator and earlier work left on the machine before the host is started."""

    data: Path
    workspace: Path
    decisions: Path
    decision: dict[str, Any]
    #: The decision of the version a rollback would return to; no test touches it.
    previous: dict[str, Any]
    job_record: c.EngineeringJobRecord

    def settings(self, **changes: Any) -> ScenarioStudioApplicationSettings:
        fields: dict[str, Any] = {
            "include_mcp": False,
            "host_tenant_id": SCOPE.tenant_id,
            "data_dir": str(self.data),
            "workspace_root": str(self.workspace),
            "sandbox_budgets": _BUDGETS.model_dump_json(),
            "measurement_repo_root": str(self.workspace.parent / "checkout"),
            "schedule_workspaces": frozenset({SCOPE.workspace_id}),
            "worker_interval_seconds": 1,
            "test_admission_decisions": str(self.decisions),
        }
        return ScenarioStudioApplicationSettings(**{**fields, **changes})

    def state(self, **changes: Any) -> None:
        """The operator writes the decision file; the application never does."""
        self.decisions.write_text(json.dumps([{**self.decision, **changes}, self.previous]), encoding="utf-8")


@pytest.fixture(autouse=True)
def _machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The doubles of what a real machine supplies."""
    bootstrap_application_integration_catalog()
    for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_TENANT_SCHEMA):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ENV_POSTGRESQL_HOST, "127.0.0.1")
    monkeypatch.setattr(
        host_resources,
        "create_postgresql_document_store",
        lambda *, tenant_schema: DurableStore(tmp_path / "jobs.jsonl"),
    )
    monkeypatch.setattr(factory, "resolve_discovery_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(factory, "build_malware_scanner", lambda _name: object())
    monkeypatch.setattr(host_worker, "profile_sandbox_host", lambda _profile: lambda: None)


@pytest.fixture
def outside() -> Iterator[Path]:
    """Outside the checkout: generated code is never written into the repository."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory).resolve()


def _publish(records: SfxArtifactStore, record_type: type[Any], artifact_id: str, **changes: Any) -> Any:
    record = record_type.sealed(
        **{
            **payloads()[record_type],
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "work_item_id": WORK_ITEM,
            "scenario_id": SCENARIO,
            "artifact_id": artifact_id,
            "version": records.current_version_number(SCOPE, artifact_id) + 1,
            **changes,
        }
    )
    records.append_envelope(SCOPE, record)
    return record


def _job_record(records: SfxArtifactStore, output: c.EngineeringJobOutput, job_id: str) -> c.EngineeringJobRecord:
    return _publish(
        records,
        c.EngineeringJobRecord,
        sfx_artifact_id(SCENARIO, "engineering-job", job_id),
        mode="DETERMINISTIC_SCAFFOLD",
        job_state="SUCCEEDED",
        sef_job_ref=None,
        output=output,
        failure=None,
    )


def _earlier_version(tree: Path, target: Path, output: c.EngineeringJobOutput) -> c.EngineeringJobOutput:
    """The version a rollback returns to: the same scaffold with one more data file."""
    shutil.copytree(tree, target)
    application = target / "applications" / output.package.package_id
    (application / "earlier.txt").write_text("earlier version", encoding="utf-8")
    package = output.package.model_copy(
        update={"package_version": "0.0.9", "package_checksum": generated_tree_digest(application)}
    )
    return output.model_copy(update={"package": package, "generated_tree_digest": generated_tree_digest(target)})


def _seed(ports: SfxPorts, documents: DurableStore, installation: Path, outside: Path) -> Installation:
    """A delivered scaffold diagnosis: job record, deployment, qualification, approval, schedule."""
    records, approvals = ports.records, ports.approvals
    assert records is not None and approvals is not None
    open_scenario(records)
    data, workspace = installation / "data", outside / "workspace"
    tree = job_directory(workspace, SCOPE, _JOB)
    tree.mkdir(parents=True)
    output = execution.build_world(tree, diagnostic=True).order.package
    job_record = _job_record(records, output, _JOB)
    earlier_output = _earlier_version(tree, job_directory(workspace, SCOPE, _EARLIER_JOB), output)
    earlier = earlier_output.package
    _job_record(records, earlier_output, _EARLIER_JOB)

    now = datetime.now(UTC)
    decision = {
        "decision_id": _DECISION,
        "kind": "TEST",
        "issued_by": {"principal_id": "simulated-test-owner", "actor_kind": "HUMAN"},
        "tenant_id": SCOPE.tenant_id,
        "environment_class": "LAB",
        "package": output.package.model_dump(mode="json"),
        "issued_at": (now - timedelta(days=1)).replace(microsecond=0).isoformat(),
        "expires_at": (now + timedelta(days=1)).replace(microsecond=0).isoformat(),
        "revoked": False,
    }
    previous = {**decision, "decision_id": _EARLIER_DECISION, "package": earlier.model_dump(mode="json")}
    seeded = Installation(data, workspace, outside / "test-decision.json", decision, previous, job_record)
    seeded.state()

    author = c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN")
    measurement_plan = MeasurementPlanService(records=records, clock=lambda: now).propose(
        SCOPE, work_item_id=WORK_ITEM, scenario_id=SCENARIO, terms=terms(), created_by=author
    )
    gate = AdmissionGate(source=FileTestDecisions(seeded.decisions), test_tenant_id=SCOPE.tenant_id)
    packages = ScaffoldPackages(records, workspace, _BUDGETS)
    evidence_stores = SandboxEvidence(
        events=SQLiteRuntimeEventStore(db_path=data / "runtime_events.sqlite"), replay_db=data / "replay.sqlite"
    )
    board = SuspensionBoard(documents)
    deployments = DeploymentService(
        records=records,
        gate=gate,
        composer=ScenarioComposer(
            packages=packages,
            builder=ScaffoldRuntimeBuilder(packages, evidence_stores),
            storage_root=data / "deployments",
            document_store=lambda _tenant: documents,
        ),
        board=board,
        launch_gate=LaunchGate(records=records, approvals=AnyApproval()),
        clock=lambda: datetime.now(UTC),
    )

    blueprint = _publish(
        records, c.ScenarioBlueprint, sfx_artifact_id(SCENARIO, "blueprint"), scenario_type="diagnostic"
    )
    _publish(
        records,
        c.ScenarioTestPlan,
        sfx_artifact_id(SCENARIO, "test-plan"),
        scenario_type="diagnostic",
        blueprint_ref=blueprint.artifact_ref(),
        test_cases=[
            {
                "test_id": "case-1",
                "kind": "POSITIVE",
                "description": "Synthetic LAB case: check the first invoice.",
                "fixture_ref": None,
                "expected_outcome": "The run completes.",
                "acceptance_criterion_ids": ["G1"],
            }
        ],
    )
    qualification = _publish(
        records,
        c.ScenarioQualificationRecord,
        sfx_artifact_id(SCENARIO, "qualification", "diagnosis"),
        package=output.package,
        blueprint_digest=blueprint.canonical_digest,
        verdict="PASS",
    )
    approval = approvals.approve(
        approval_kind="SANDBOX_CERTIFICATION",
        artifact=qualification,
        reviewed_digest=qualification.canonical_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            work_item_id=WORK_ITEM,
            work_artifact_id=qualification.artifact_id,
            work_artifact_version_id=f"{qualification.artifact_id}:v{qualification.version}",
        ),
        approver=evidence(tenant_id=SCOPE.tenant_id),
        principal=principal(tenant_id=SCOPE.tenant_id),
        contributors=(qualification.implementer,),
    )

    # The first occurrence lies shortly after the deployment, so it is due when the host runs.
    start_at = (datetime.now(UTC) + timedelta(seconds=3)).replace(microsecond=0)
    schedule = {"rule_id": "hourly", "interval_seconds": 3600, "cron": None, "timezone": "UTC"}
    deployments.deploy(
        SCOPE,
        DeploymentOrder(
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            deployment_id=_DEPLOYMENT,
            environment_class="LAB",
            package=output.package,
            decision_id=_DECISION,
            plan_approval=approval_of(measurement_plan),
            rollback=RollbackTarget(package=earlier, decision_id=_EARLIER_DECISION),
            start=StartPlan.model_validate(
                {
                    "schedule": {**schedule, "start_at": start_at.isoformat()},
                    "event_types": ("effect.measured",),
                    "person": True,
                }
            ),
        ),
        deployed_by=author,
    )
    DiagnosisScheduleService(
        records=records, approvals=approvals, incidents=IncidentService(records=records, board=board, clock=_now)
    ).schedule(
        SCOPE,
        ScheduleOrder(
            scenario_id=SCENARIO,
            deployment_id=_DEPLOYMENT,
            qualification_ref=qualification.artifact_ref(),
            blueprint_ref=blueprint.artifact_ref(),
            approval=approval,
            limits=limits(),
        ),
        scheduled_by=author,
        at=at(1),
    )
    time.sleep(max(0.0, (start_at - datetime.now(UTC)).total_seconds()))
    return seeded


def _now() -> datetime:
    return datetime.now(UTC)


def _with_ports(data: Path, workspace: Path | None, use: Any) -> Any:
    """The stores of the installation as the delivered host composes them, closed again."""
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    built = build_host_resources(ScenarioStudioApplicationSettings(data_dir=str(data)), environment)
    try:
        ports = compose_ports(
            built.resources,
            workspace_root=None if workspace is None else str(workspace),
            job_worker_principal_id=None,
            sandbox_budgets=_BUDGETS.model_dump_json(),
            sandbox_authority_level="L2",
            measurement_repo_root=None,
            malware_scanner=None,
            discovery_model=None,
        )
        assert built.resources.jobs is not None
        return use(ports, built.resources.jobs.documents)
    finally:
        built.close()


def _checkout(root: Path) -> None:
    """A clean source checkout for the measurement, independent of the state of this one."""
    root.mkdir()
    (root / "product.txt").write_text("synthetic", encoding="utf-8")
    author = ("-c", "user.name=lab", "-c", "user.email=lab@example.invalid", "-c", "commit.gpgsign=false")
    for arguments in (
        ("init", "-q"),
        ("remote", "add", "origin", "https://example.invalid/lab.git"),
        ("add", "-A"),
        (*author, "commit", "-q", "-m", "synthetic"),
    ):
        subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, timeout=60)


@pytest.fixture
def installed(tmp_path: Path, outside: Path) -> Installation:
    data = tmp_path / "data"
    _checkout(outside / "checkout")
    open_data_dir(str(data))()  # a new data directory gets its format, as at the first start
    add_membership(
        str(data), tenant_id=SCOPE.tenant_id, workspace_id=SCOPE.workspace_id, principal_id=APPROVER, role="member"
    )
    grant_approval_rights(str(data), tenant_id=SCOPE.tenant_id, workspace_id=SCOPE.workspace_id, principal_id=APPROVER)
    return _with_ports(data, outside / "workspace", lambda ports, docs: _seed(ports, docs, tmp_path, outside))


@dataclass(frozen=True)
class Seen:
    status: int
    body: dict[str, Any]


def _serve(settings: ScenarioStudioApplicationSettings, until: Any) -> Seen:
    """Start the host and read ``/ready`` until ``until`` holds."""
    app = create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider())
    deadline = time.monotonic() + 60
    with TestClient(app) as client:
        while True:
            answer = client.get("/ready")
            seen = Seen(answer.status_code, answer.json())
            if until(app, seen):
                return seen
            assert time.monotonic() < deadline, seen.body
            time.sleep(0.5)


def _stored(installation: Installation, read: Any) -> Any:
    return _with_ports(installation.data, None, lambda ports, _docs: read(ports.records))


def _artifacts(installation: Installation, kind: str) -> list[str]:
    ids = _stored(installation, lambda records: records.workspace_artifact_ids(SCOPE))
    return [item for item in ids if item.split(":")[2] == kind]


def test_the_delivered_host_runs_a_due_diagnosis_from_settings_and_is_ready(
    installed: Installation, caplog: pytest.LogCaptureFixture
) -> None:
    written = installed.decisions.read_bytes()
    recorded: list[datetime] = []

    def finished(app: Any, seen: Seen) -> bool:
        worker = app.state.scenario_studio_worker
        assert worker.fault is None
        if "scenario studio LAB run recorded" not in caplog.text:
            return False
        recorded.append(_now())
        # The cycle that ran the case has ended, so the portfolio has taken it.
        return seen.status == 200 and worker.last_cycle_at is not None and worker.last_cycle_at > recorded[0]

    caplog.set_level(logging.INFO)
    seen = _serve(installed.settings(), finished)

    assert seen.body["missing"] == []
    assert seen.body["admission"] == TEST_NOTE and "TEST" in TEST_NOTE
    assert "refused_starts" not in seen.body
    (sighting,) = _artifacts(installed, OPPORTUNITY_SIGHTING_KIND)
    assert sighting
    run = _stored(installed, _only_run)
    assert (run.code_verdict, run.result_label, run.environment_class) == ("PASSED", "SCAFFOLD_NOT_A_POC", "LAB")
    assert TEST_NOTE in caplog.text
    assert installed.decisions.read_bytes() == written


def _only_run(records: SfxArtifactStore) -> Any:
    ids = [item for item in records.workspace_artifact_ids(SCOPE) if item.split(":")[2] == "sandbox-run"]
    (artifact_id,) = ids
    found = records.get(SCOPE, artifact_id, 1, SandboxRunRecord)
    assert found is not None
    return found.run


def _refusal(installed: Installation, code: str) -> None:
    def refused(_app: Any, seen: Seen) -> bool:
        return code in seen.body.get("refused_starts", [])

    seen = _serve(installed.settings(), refused)

    assert code in seen.body["refused_starts"]
    assert _artifacts(installed, "sandbox-run") == []


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"decision_id": "decision-other"}, "sfx.deployment.decision_unknown"),
        ({"expires_at": "2026-01-02T00:00:00+00:00", "issued_at": "2026-01-01T00:00:00+00:00"},
         "sfx.deployment.decision_expired"),
        ({"revoked": True}, "sfx.deployment.decision_revoked"),
        ({"tenant_id": "tenant-b"}, "sfx.deployment.decision_tenant"),
        ({"kind": "ADMISSION"}, "sfx.deployment.production_closed"),
        ({"unexpected": 1}, "sfx.deployment.decision_source_invalid"),
    ],
    ids=["wrong", "expired", "revoked", "foreign-tenant", "production", "malformed"],
)  # fmt: skip
def test_a_decision_that_does_not_admit_refuses_the_start_and_names_the_cause(
    installed: Installation, changes: dict[str, Any], code: str
) -> None:
    installed.state(**changes)

    _refusal(installed, code)


def test_a_missing_decision_file_refuses_the_start_and_names_the_cause(installed: Installation) -> None:
    installed.decisions.unlink()

    _refusal(installed, "sfx.deployment.decision_source_missing")
    assert not installed.decisions.exists()


def test_a_package_that_is_not_the_scaffold_is_not_loaded(
    installed: Installation, caplog: pytest.LogCaptureFixture
) -> None:
    def rebuilt(ports: SfxPorts, _documents: Any) -> None:
        assert ports.records is not None
        _publish(
            ports.records,
            c.EngineeringJobRecord,
            installed.job_record.artifact_id,
            mode="AGENTIC_ENGINEERING",
            job_state="SUCCEEDED",
            task_checkpoint_ref=None,
            output=installed.job_record.output,
            failure=None,
        )

    _with_ports(installed.data, None, rebuilt)

    _serve(installed.settings(), lambda _app, _seen: "sfx.deployment.package_not_scaffold" in caplog.text)

    assert _artifacts(installed, "sandbox-run") == []


@pytest.mark.parametrize(
    ("unset", "named"),
    [
        ("test_admission_decisions", "SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS"),
        ("sandbox_budgets", "SCENARIO_STUDIO_SANDBOX_BUDGETS"),
        ("workspace_root", "SCENARIO_STUDIO_WORKSPACE_ROOT"),
    ],
)
def test_a_host_without_the_hosting_settings_serves_and_says_what_is_missing(
    tmp_path: Path, outside: Path, unset: str, named: str
) -> None:
    settings = Installation(
        tmp_path / "data", outside / "workspace", outside / "decision.json", {}, {}, None  # type: ignore[arg-type]
    ).settings(**{unset: None})  # fmt: skip
    app = create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider())

    with TestClient(app) as client:
        live, ready = client.get("/live"), client.get("/ready")

    assert live.status_code == 200 and ready.status_code == 503
    (worker,) = [item for item in ready.json()["missing"] if item["component"] == "worker"]
    assert named in worker["reason"] and "OD-P-05" in worker["reason"]
    assert "admission" not in ready.json()


@pytest.mark.parametrize("inside", ["data_dir", "workspace_root"])
def test_decisions_where_the_application_writes_compose_nothing(tmp_path: Path, outside: Path, inside: str) -> None:
    data, workspace = tmp_path / "data", outside / "workspace"
    base = data if inside == "data_dir" else workspace
    base.mkdir(parents=True)
    decisions = base / "decision.json"
    decisions.write_text("[]", encoding="utf-8")
    installation = Installation(data, workspace, decisions, {}, {}, None)  # type: ignore[arg-type]
    app = create_scenario_studio_application(settings=installation.settings(), identity_provider=FakeIdentityProvider())

    state = app.state.scenario_studio_worker

    assert any("keep them outside" in text for text in state.missing)
    env = {
        "SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS": str(decisions),
        f"SCENARIO_STUDIO_{inside.upper()}": str(base),
    }
    causes = [str(problem) for problem in configuration_problems(env)]
    assert any("keep it outside" in cause for cause in causes)


def test_the_configuration_check_refuses_a_decision_path_that_is_not_there(tmp_path: Path) -> None:
    env = {"SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS": str(tmp_path / "absent.json")}

    assert any("no file or directory there" in str(problem) for problem in configuration_problems(env))


def test_a_directory_of_decisions_is_read_whole_and_a_second_statement_refuses(tmp_path: Path) -> None:
    decision = {
        "decision_id": _DECISION,
        "kind": "TEST",
        "issued_by": {"principal_id": "simulated-test-owner", "actor_kind": "HUMAN"},
        "tenant_id": SCOPE.tenant_id,
        "environment_class": "LAB",
        "package": {"package_id": "p", "package_version": "1.0.0", "package_checksum": "sha256:" + "a" * 64},
        "issued_at": "2027-01-01T00:00:00+00:00",
        "expires_at": "2027-02-01T00:00:00+00:00",
        "revoked": False,
    }
    (tmp_path / "a.json").write_text(json.dumps([decision]), encoding="utf-8")
    source = FileTestDecisions(tmp_path)

    found = source.current(_DECISION)
    assert found is not None and found.kind == "TEST"
    assert source.current("decision-other") is None

    (tmp_path / "b.json").write_text(json.dumps({**decision, "revoked": True}), encoding="utf-8")
    with pytest.raises(DeploymentRefused, match="a second time"):
        source.current(_DECISION)
    (tmp_path / "b.json").write_bytes(b"[" * 300_000)
    with pytest.raises(DeploymentRefused, match="larger than"):
        source.current(_DECISION)
