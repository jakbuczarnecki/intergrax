# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Debug HTTP API (Phase D.2–D.3, architecture §19, §35).

Task endpoints:

- ``GET /debug/tasks`` — list recent runs
- ``GET /debug/tasks/{run_id}`` — run metadata
- ``GET /debug/tasks/{task_id}/checkpoints`` — checkpoint history
- ``GET /debug/tasks/{run_id}/metrics`` — unified run metrics export

Notification delivery ledger (B.13):

- ``GET /debug/notifications/receipts`` — successful delivery receipts
- ``GET /debug/notifications/dead-letters`` — dead-letter queue rows

Experiment registry:

- ``GET /debug/experiments`` — list experiments
- ``POST /debug/experiments`` — register experiment
- ``GET /debug/experiments/{experiment_id}`` — experiment details
- ``POST /debug/experiments/{experiment_id}/decision`` — keep/improve/pause/delete
- ``POST /debug/experiments/{experiment_id}/runs/{run_id}`` — link run
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.debug.formatters import build_trace_payload
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.debug.models import (
    CheckpointItem,
    CheckpointListResponse,
    DeliveryReceiptItem,
    DeliveryReceiptListResponse,
    ExperimentDeletedResponse,
    ExperimentListResponse,
    HumanResponseResult,
    RunDetailResponse,
    RunListResponse,
    RunMetricsResponse,
    RunSummaryItem,
    RuntimeEventItem,
    RuntimeEventListResponse,
    SubmitHumanResponseRequest,
    TaskProgressResponse,
    TraceResponse,
)
from intergrax.debug.progress_service import TaskProgressService
from intergrax.debug.store import (
    open_default_task_checkpoint_persistence,
    open_runtime_event_persistence,
    open_task_checkpoint_persistence,
    resolve_trace_db_path,
    resolve_trace_reader,
)
from intergrax.experiments.composition import resolve_experiment_persistence
from intergrax.experiments.models import (
    ExperimentDecision,
    ExperimentRecord,
    RegisterExperimentRequest,
    SetExperimentDecisionRequest,
)
from intergrax.experiments.persistence_contract import ExperimentPersistence
from intergrax.experiments.store import resolve_experiments_db_path
from intergrax.http_auth.harness_auth import (
    _harness_auth_state_from_request,
    _local_dev_auth_bypass_allowed,
    require_harness_api_key,
    resolve_harness_authenticated_principal,
    resolve_harness_authenticated_principal_for_state,
)
from intergrax.http_auth.harness_principal import harness_principal_to_approver_evidence
from intergrax.runtime.cancellation.resume_admission import CheckpointNotResumableError
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.transport_read import RuntimeEventView, read_task_runtime_event_views
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import UnusableHumanAnswerError
from intergrax.runtime.interactions.intake_service import InteractionIntakeService
from intergrax.runtime.interactions.models import InteractionIntakeResponse
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.long_running.checkpoint_resume_validation import CheckpointResumeValidationError
from intergrax.runtime.long_running.checkpoint_revision import StaleCheckpointWriteError
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointReader
from intergrax.runtime.metrics.export import export_run_metrics
from intergrax.runtime.notifications.deliveries.delivery_ledger_protocol import DeliveryLedger


def _trace_reader_factory(
    db_path: Path | None,
    trace_store: RunTraceReader | None = None,
) -> Callable[[], RunTraceReader]:
    if trace_store is not None:

        def _open_injected() -> RunTraceReader:
            return trace_store

        return _open_injected

    resolved = resolve_trace_db_path(str(db_path) if db_path is not None else None)

    def _open() -> RunTraceReader:
        try:
            return resolve_trace_reader(db_path=resolved)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return _open


def _experiment_store_factory(
    experiments_db_path: Path | None,
    implementation: ExperimentPersistence | None = None,
) -> Callable[[], ExperimentPersistence]:
    if implementation is not None:

        def _open_injected() -> ExperimentPersistence:
            return implementation

        return _open_injected

    resolved = resolve_experiments_db_path(str(experiments_db_path) if experiments_db_path is not None else None)

    def _open() -> ExperimentPersistence:
        return resolve_experiment_persistence(experiments_db=resolved)

    return _open


def _runtime_event_store_factory(
    runtime_events_db_path: Path | None,
    implementation: RuntimeEventPersistence | None,
) -> Callable[[], RuntimeEventPersistence | None]:
    def _open() -> RuntimeEventPersistence | None:
        return open_runtime_event_persistence(
            db_path=runtime_events_db_path,
            implementation=implementation,
        )

    return _open


def _checkpoint_store_factory(
    checkpoints_db_path: Path | None,
    implementation: TaskCheckpointReader | None,
) -> Callable[[], TaskCheckpointReader | None]:
    def _open() -> TaskCheckpointReader | None:
        if implementation is not None:
            return implementation
        if checkpoints_db_path is not None:
            return open_task_checkpoint_persistence(db_path=checkpoints_db_path)
        return open_default_task_checkpoint_persistence()

    return _open


_LABORATORY_DEFAULT_TENANT = "default"


def _resolve_laboratory_query_tenant(query_tenant: str | None, *, default: str | None) -> str:
    if query_tenant is None:
        if default is None:
            raise HTTPException(status_code=422, detail="tenant_id_required")
        return default
    explicit = query_tenant.strip()
    if not explicit:
        raise HTTPException(
            status_code=403,
            detail="tenant query must not be empty",
        )
    return explicit


def _resolve_debug_route_tenant(
    request: Request,
    *,
    query_tenant: str | None,
    x_api_key: str | None = None,
    authorization: str | None = None,
    laboratory_default: str | None = _LABORATORY_DEFAULT_TENANT,
) -> str:
    """Resolve authoritative tenant for tenant-scoped debug handlers."""
    state = _harness_auth_state_from_request(request)
    credential_authority_configured = state is not None and (
        state.resolved_api_key is not None or state.identity_provider is not None
    )
    auth_required = state is not None and state.require_api_key
    tenant_authority_required = state is not None and state.tenant_required

    if auth_required and not credential_authority_configured:
        raise HTTPException(
            status_code=403,
            detail="Authenticated tenant authority is required",
        )

    if _local_dev_auth_bypass_allowed(state) and not tenant_authority_required:
        return _resolve_laboratory_query_tenant(query_tenant, default=laboratory_default)

    principal = resolve_harness_authenticated_principal_for_state(
        harness_auth=state,
        x_api_key=x_api_key,
        authorization=authorization,
    )
    if principal is not None:
        if query_tenant is None:
            return principal.tenant_id
        explicit = query_tenant.strip()
        if not explicit:
            raise HTTPException(
                status_code=403,
                detail="tenant query must not be empty",
            )
        if explicit != principal.tenant_id:
            raise HTTPException(
                status_code=403,
                detail="tenant query conflicts with authenticated principal",
            )
        return principal.tenant_id

    if tenant_authority_required or auth_required:
        raise HTTPException(
            status_code=403,
            detail="Authenticated tenant authority is required",
        )
    return _resolve_laboratory_query_tenant(query_tenant, default=laboratory_default)


def debug_intake_tenant_authority(request: Request) -> str:
    """Tenant of a laboratory debug intake: the verified principal, else the named ``tenant`` query.

    There is no default tenant, and the payload never chooses one.
    """
    return _resolve_debug_route_tenant(
        request,
        query_tenant=request.query_params.get("tenant"),
        x_api_key=request.headers.get("x-api-key"),
        authorization=request.headers.get("authorization"),
        laboratory_default=None,
    )


def _debug_tenant_scope(
    request: Request,
    tenant: str | None = Query(default=None, description="Tenant id filter"),
    x_api_key: Annotated[str | None, Header(alias="X-Api-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    return _resolve_debug_route_tenant(
        request,
        query_tenant=tenant,
        x_api_key=x_api_key,
        authorization=authorization,
    )


def _refuse_tenant_read_of_delivery_ledger(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-Api-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """The delivery ledger records no tenant, so no tenant authority can be served from it.

    Only unauthenticated local development reads it.
    """
    state = _harness_auth_state_from_request(request)
    if state is None or (_local_dev_auth_bypass_allowed(state) and not state.tenant_required):
        return
    principal = resolve_harness_authenticated_principal_for_state(
        harness_auth=state,
        x_api_key=x_api_key,
        authorization=authorization,
    )
    if principal is not None or state.tenant_required or state.require_api_key:
        raise HTTPException(status_code=403, detail="delivery ledger cannot be scoped to a tenant")


def _assert_body_tenant_compatible(
    request: Request,
    *,
    body_tenant: str,
    resolved_tenant: str,
    x_api_key: str | None = None,
    authorization: str | None = None,
) -> None:
    state = _harness_auth_state_from_request(request)
    if _local_dev_auth_bypass_allowed(state):
        return
    principal = resolve_harness_authenticated_principal_for_state(
        harness_auth=state,
        x_api_key=x_api_key,
        authorization=authorization,
    )
    if principal is None:
        return
    explicit = (body_tenant or "").strip()
    if not explicit:
        return
    if explicit != resolved_tenant:
        raise HTTPException(
            status_code=403,
            detail="tenant_id in request body conflicts with authenticated principal",
        )


def _runtime_event_item(view: RuntimeEventView) -> RuntimeEventItem:
    return RuntimeEventItem(
        event_id=view.event_id,
        event_type=view.event_type,
        task_id=view.task_id,
        run_id=view.run_id,
        tenant_id=view.tenant_id,
        phase=view.phase,
        severity=view.severity,
        timestamp=view.timestamp,
        payload=dict(view.payload),
    )


def create_debug_router(
    *,
    db_path: Path | None = None,
    experiments_db_path: Path | None = None,
    experiment_store: ExperimentPersistence | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    runtime_event_store: RuntimeEventPersistence | None = None,
    checkpoint_store: TaskCheckpointReader | None = None,
    trace_store: RunTraceReader | None = None,
    hitl_service: DebugHitlResumeService | None = None,
    interaction_service: InteractionIntakeService | None = None,
    delivery_ledger: DeliveryLedger | None = None,
) -> APIRouter:
    router = APIRouter(
        prefix="/debug",
        tags=["debug"],
        dependencies=[Depends(require_harness_api_key)],
    )
    get_reader = _trace_reader_factory(db_path, trace_store)
    get_experiments = _experiment_store_factory(experiments_db_path, experiment_store)
    get_runtime_events = _runtime_event_store_factory(runtime_events_db_path, runtime_event_store)
    get_checkpoints = _checkpoint_store_factory(checkpoints_db_path, checkpoint_store)
    progress_service: TaskProgressService | None = None
    if checkpoint_store is not None:
        progress_service = TaskProgressService(
            checkpoint_store,
            runtime_event_store=runtime_event_store,
        )

    @router.get("/tasks", response_model=RunListResponse)
    def list_tasks(
        tenant: str = Depends(_debug_tenant_scope),
        limit: int = Query(default=20, ge=1, le=200, description="Max rows"),
        reader: RunTraceReader = Depends(get_reader),
    ) -> RunListResponse:
        runs = reader.list_runs(tenant, limit=limit)
        return RunListResponse(
            tenant_id=tenant,
            count=len(runs),
            runs=[RunSummaryItem.from_summary(run) for run in runs],
        )

    @router.get("/tasks/{run_id}", response_model=RunDetailResponse)
    def show_task(
        run_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        reader: RunTraceReader = Depends(get_reader),
    ) -> RunDetailResponse:
        try:
            persisted = reader.read_run(run_id, tenant)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return RunDetailResponse.from_persisted(persisted)

    @router.get("/tasks/{run_id}/trace", response_model=TraceResponse)
    def task_trace(
        run_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        include_runtime: bool = Query(
            default=False,
            description="Include unified RuntimeEvent journal (trace bridge + persisted events)",
        ),
        reader: RunTraceReader = Depends(get_reader),
        store: RuntimeEventPersistence | None = Depends(get_runtime_events),
    ) -> TraceResponse:
        try:
            persisted = reader.read_run(run_id, tenant)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        payload = build_trace_payload(
            persisted,
            include_runtime=include_runtime,
            runtime_store=store if include_runtime else None,
        )
        return TraceResponse(
            run_id=str(payload["run_id"]),
            tenant_id=persisted.metadata.tenant_id,
            trace_events=list(payload["trace_events"]),
            runtime_events=payload.get("runtime_events"),
        )

    @router.get("/tasks/{run_id}/metrics", response_model=RunMetricsResponse)
    def task_metrics(
        run_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        reader: RunTraceReader = Depends(get_reader),
    ) -> RunMetricsResponse:
        try:
            persisted = reader.read_run(run_id, tenant)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return RunMetricsResponse.from_export(export_run_metrics(persisted))

    @router.get("/tasks/{task_id}/events", response_model=RuntimeEventListResponse)
    def task_runtime_events(
        task_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        limit: int = Query(default=200, ge=1, le=2000, description="Max events"),
        store: RuntimeEventPersistence | None = Depends(get_runtime_events),
    ) -> RuntimeEventListResponse:
        if store is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Runtime event persistence is not configured. "
                    "Pass runtime_event_store / runtime_events_db_path to create_debug_app "
                    "or set INTERGRAX_RUNTIME_EVENTS_DB."
                ),
            )
        views = read_task_runtime_event_views(store, task_id=task_id, tenant_id=tenant, limit=limit)
        return RuntimeEventListResponse(
            task_id=task_id,
            tenant_id=tenant,
            count=len(views),
            events=[_runtime_event_item(view) for view in views],
        )

    @router.get("/tasks/{task_id}/checkpoints", response_model=CheckpointListResponse)
    def task_checkpoints(
        task_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        reader: TaskCheckpointReader | None = Depends(get_checkpoints),
    ) -> CheckpointListResponse:
        if reader is None:
            raise HTTPException(
                status_code=503,
                detail="Checkpoint persistence is not configured.",
            )
        rows = reader.list_for_task(task_id, tenant)
        return CheckpointListResponse(
            task_id=task_id,
            tenant_id=tenant,
            count=len(rows),
            checkpoints=[
                CheckpointItem(
                    checkpoint_id=row.checkpoint_id,
                    task_id=row.task_id,
                    tenant_id=row.tenant_id,
                    resume_token=row.resume_token,
                    task_state=row.task_state.value,
                    progress_message=row.progress_message,
                    notify_channel=row.notify_channel,
                    created_at_utc=row.created_at_utc,
                    has_runtime_checkpoint=row.runtime is not None,
                )
                for row in rows
            ],
        )

    @router.get("/tasks/{task_id}/progress", response_model=TaskProgressResponse)
    def task_progress(
        task_id: str,
        tenant: str = Depends(_debug_tenant_scope),
    ) -> TaskProgressResponse:
        if progress_service is None:
            raise HTTPException(
                status_code=503,
                detail="Checkpoint persistence is not configured.",
            )
        result = progress_service.get_progress(task_id, tenant)
        if result.checkpoint_count == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No progress/checkpoints found for task '{task_id}'.",
            )
        return result

    @router.post("/tasks/{task_id}/human-response", response_model=HumanResponseResult)
    async def submit_human_response(
        request: Request,
        task_id: str,
        body: SubmitHumanResponseRequest,
        tenant: str = Depends(_debug_tenant_scope),
        x_api_key: Annotated[str | None, Header(alias="X-Api-Key")] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> HumanResponseResult:
        if hitl_service is None:
            raise HTTPException(
                status_code=503,
                detail=("HITL resume is not configured. Pass registry=AgentRegistry(...) to create_debug_app."),
            )
        principal = resolve_harness_authenticated_principal(
            request,
            x_api_key=x_api_key,
            authorization=authorization,
        )
        approver = harness_principal_to_approver_evidence(principal) if principal is not None else None
        try:
            verdict = HumanResponseVerdict(body.response.strip().lower())
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported human verdict: {body.response!r}",
            ) from exc
        try:
            result = await hitl_service.resume_with_human_response(
                task_id,
                tenant,
                verdict=verdict,
                response_text=body.response,
                resume_token=body.resume_token,
                approver=approver,
            )
        except UnusableHumanAnswerError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except CheckpointResumeValidationError as exc:
            raise HTTPException(status_code=409, detail="checkpoint_restore_validation_failed") from exc
        except CheckpointNotResumableError as exc:
            raise HTTPException(status_code=409, detail="checkpoint_not_resumable") from exc
        except StaleCheckpointWriteError as exc:
            raise HTTPException(status_code=409, detail="checkpoint_write_conflict") from exc
        except ValueError as exc:
            message = str(exc)
            if message.startswith("No checkpoint found"):
                raise HTTPException(status_code=404, detail=message) from exc
            raise HTTPException(status_code=409, detail=message) from exc

        return HumanResponseResult(
            task_id=result.task_id,
            run_id=result.run_id,
            state=result.state.value,
            answer=result.answer,
            resume_token=result.summary.resume_token,
            checkpoint_id=result.summary.checkpoint_id,
        )

    if interaction_service is not None:
        router.include_router(
            create_interaction_intake_router(
                interaction_service,
                tags=["debug"],
                execute_default=False,
            ),
            prefix="/interactions",
        )
    else:

        @router.post("/interactions/intake", response_model=InteractionIntakeResponse)
        async def interaction_intake_unconfigured() -> InteractionIntakeResponse:
            raise HTTPException(
                status_code=503,
                detail=("Interaction intake is not configured. Pass registry=AgentRegistry(...) to create_debug_app."),
            )

    @router.get("/experiments", response_model=ExperimentListResponse)
    def list_experiments(
        limit: int = Query(default=20, ge=1, le=200),
        decision: ExperimentDecision | None = Query(default=None),
        tenant: str = Depends(_debug_tenant_scope),
        store: ExperimentPersistence = Depends(get_experiments),
    ) -> ExperimentListResponse:
        records = store.list_experiments(limit=limit, decision=decision, tenant_id=tenant)
        return ExperimentListResponse(
            count=len(records),
            experiments=[record.model_dump(mode="json") for record in records],
        )

    @router.post("/experiments", response_model=ExperimentRecord, status_code=201)
    def register_experiment(
        request: Request,
        body: RegisterExperimentRequest,
        tenant: str = Depends(_debug_tenant_scope),
        x_api_key: Annotated[str | None, Header(alias="X-Api-Key")] = None,
        authorization: Annotated[str | None, Header()] = None,
        store: ExperimentPersistence = Depends(get_experiments),
    ) -> ExperimentRecord:
        _assert_body_tenant_compatible(
            request,
            body_tenant=body.tenant_id,
            resolved_tenant=tenant,
            x_api_key=x_api_key,
            authorization=authorization,
        )
        scoped = body.model_copy(update={"tenant_id": tenant})
        return store.register(scoped)

    @router.get("/experiments/{experiment_id}", response_model=ExperimentRecord)
    def show_experiment(
        experiment_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        store: ExperimentPersistence = Depends(get_experiments),
    ) -> ExperimentRecord:
        try:
            return store.get(experiment_id, tenant_id=tenant)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/experiments/{experiment_id}/decision")
    def decide_experiment(
        experiment_id: str,
        body: SetExperimentDecisionRequest,
        tenant: str = Depends(_debug_tenant_scope),
        store: ExperimentPersistence = Depends(get_experiments),
    ) -> ExperimentRecord | ExperimentDeletedResponse:
        try:
            record = store.set_decision(
                experiment_id,
                body.decision,
                notes=body.notes,
                tenant_id=tenant,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if body.decision == ExperimentDecision.DELETE:
            return ExperimentDeletedResponse(experiment_id=experiment_id)
        return record

    @router.post("/experiments/{experiment_id}/runs/{run_id}", response_model=ExperimentRecord)
    def link_experiment_run(
        experiment_id: str,
        run_id: str,
        tenant: str = Depends(_debug_tenant_scope),
        store: ExperimentPersistence = Depends(get_experiments),
    ) -> ExperimentRecord:
        try:
            return store.link_run(experiment_id, run_id, tenant_id=tenant)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _receipt_items(receipts) -> DeliveryReceiptListResponse:
        return DeliveryReceiptListResponse(
            count=len(receipts),
            receipts=[
                DeliveryReceiptItem(
                    delivery_id=item.delivery_id,
                    destination=item.destination,
                    task_id=item.task_id,
                    channel=item.channel,
                    status=item.status,
                    attempts=item.attempts,
                    delivered_at_utc=item.delivered_at_utc,
                    last_error=item.last_error,
                    payload_summary=dict(item.payload_summary),
                )
                for item in receipts
            ],
        )

    @router.get(
        "/notifications/receipts",
        response_model=DeliveryReceiptListResponse,
        dependencies=[Depends(_refuse_tenant_read_of_delivery_ledger)],
    )
    def list_delivery_receipts(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> DeliveryReceiptListResponse:
        if delivery_ledger is None:
            raise HTTPException(status_code=503, detail="Delivery ledger is not configured.")
        return _receipt_items(delivery_ledger.list_receipts(limit=limit))

    @router.get(
        "/notifications/dead-letters",
        response_model=DeliveryReceiptListResponse,
        dependencies=[Depends(_refuse_tenant_read_of_delivery_ledger)],
    )
    def list_delivery_dead_letters(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> DeliveryReceiptListResponse:
        if delivery_ledger is None:
            raise HTTPException(status_code=503, detail="Delivery ledger is not configured.")
        return _receipt_items(delivery_ledger.list_dead_letters(limit=limit))

    return router
