# © Artur Czarnecki. All rights reserved.

"""The worker and the readiness of a composed host, or the plain statement of what it misses."""

from __future__ import annotations

from pathlib import Path

from agents.scenario_factory.blueprint import SandboxBudgets
from agents.scenario_factory.intake.masking import masked_logger
from agents.scenario_factory.services.ports import SfxPorts
from intergrax.integrations.registry.profile import IntegrationProfile

from scenario_studio_application.host.composition import CheckoutMeasurementSha, StudioResources
from scenario_studio_application.host.platform_sandbox import profile_sandbox_host
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.health import Readiness
from scenario_studio_application.operation.lab_decisions import TEST_NOTE
from scenario_studio_application.operation.lab_hosting import lab_scenario_hosting
from scenario_studio_application.operation.worker import (
    ScenarioHosting,
    SupervisedLoop,
    WorkerState,
    build_schedule_worker,
)

_LOGGER = masked_logger(__name__)


def compose_host_worker(
    settings: ScenarioStudioApplicationSettings,
    resources: StudioResources,
    ports: SfxPorts,
    hosting: ScenarioHosting | None,
    *,
    tenant_id: str,
) -> tuple[WorkerState, SupervisedLoop | None]:
    measurement = None if resources.sandbox is None else resources.sandbox.measurement
    if measurement is None and settings.measurement_repo_root is not None:
        measurement = CheckoutMeasurementSha(Path(settings.measurement_repo_root).resolve())
    work, jobs = resources.collaborative_work, resources.jobs
    records, approvals, data_dir = ports.records, ports.approvals, settings.data_dir
    unmet = ""
    if hosting is None:
        hosting, unmet = _lab_hosting(settings, resources, ports, tenant_id=tenant_id)
    missing = tuple(
        text
        for absent, text in (
            (hosting is None, unmet),
            (records is None or approvals is None or data_dir is None, "no record storage (SCENARIO_STUDIO_DATA_DIR)"),
            (jobs is None, "no durable document store for jobs (PostgreSQL)"),
            (measurement is None, "no measurement source (SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT)"),
            (not settings.schedule_workspaces, "no workspace named (SCENARIO_STUDIO_SCHEDULE_WORKSPACES)"),
        )
        if absent
    )
    if missing:
        _LOGGER.warning("scenario studio worker not started: %s", "; ".join(missing))
        return WorkerState(missing=missing), None
    assert hosting is not None and work is not None and jobs is not None
    assert records is not None and approvals is not None and data_dir is not None and measurement is not None
    worker = build_schedule_worker(
        hosting,
        tenant_id=tenant_id,
        workspaces=sorted(settings.schedule_workspaces),
        records=records,
        approvals=approvals,
        content=work.content,
        documents=jobs.documents,
        measurement=measurement,
        data_dir=Path(data_dir).resolve(),
    )
    state = WorkerState(starter=worker.starter, deployments=worker.deployments)
    return state, SupervisedLoop(worker, interval_seconds=settings.worker_interval_seconds, state=state)


def _lab_hosting(
    settings: ScenarioStudioApplicationSettings, resources: StudioResources, ports: SfxPorts, *, tenant_id: str
) -> tuple[ScenarioHosting | None, str]:
    """The LAB hosting of the settings, or the statement of what it needs."""
    work, records = resources.collaborative_work, ports.records
    decisions, workspace = settings.test_admission_decisions, settings.workspace_root
    budgets, data_dir = settings.sandbox_budgets, settings.data_dir
    needed = tuple(
        name
        for name, value in (
            ("SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS", decisions),
            ("SCENARIO_STUDIO_WORKSPACE_ROOT", workspace),
            ("SCENARIO_STUDIO_SANDBOX_BUDGETS", budgets),
            ("SCENARIO_STUDIO_DATA_DIR", data_dir),
        )
        if not value
    )
    if decisions is None or workspace is None or budgets is None or data_dir is None or not decisions:
        return None, (
            f"no scenario hosting: set {', '.join(needed)} (LAB, TEST decisions); "
            "production composition waits for OD-P-05"
        )
    if work is None or records is None:
        return None, "no scenario hosting: no record storage is composed"
    path = Path(decisions).resolve()
    if any(path.is_relative_to(Path(root).resolve()) for root in (data_dir, workspace)):
        return None, "no scenario hosting: the TEST decisions lie where the application writes; keep them outside"
    _LOGGER.warning("scenario studio LAB hosting: %s", TEST_NOTE)
    return (
        lab_scenario_hosting(
            tenant_id=tenant_id,
            decisions_path=path,
            records=records,
            content=work.content,
            workspace_root=Path(workspace),
            budgets=SandboxBudgets.model_validate_json(budgets),
            data_dir=Path(data_dir).resolve(),
        ),
        "",
    )


def host_readiness(
    settings: ScenarioStudioApplicationSettings,
    resources: StudioResources,
    ports: SfxPorts,
    profile: IntegrationProfile | None,
    *,
    model_bound: bool,
    scanner_bound: bool,
    worker: WorkerState,
    loop: SupervisedLoop | None,
) -> Readiness:
    jobs = resources.jobs
    return Readiness(
        data_dir=settings.data_dir,
        records_bound=ports.records is not None,
        jobs_probe=None if jobs is None else lambda: jobs.documents.get("sfx.readiness", "probe"),
        model_bound=model_bound,
        sandbox_probe=None if resources.sandbox is None else profile_sandbox_host(profile or IntegrationProfile()),
        scanner_bound=scanner_bound,
        worker=worker,
        loop=loop,
        admission_note=None if settings.test_admission_decisions is None else TEST_NOTE,
    )
