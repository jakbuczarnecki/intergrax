# © Artur Czarnecki. All rights reserved.

"""Shared helpers for DIAG-FINAL external OpenTelemetry E2E proof."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
    _test_policy_bundle,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.diagnostic_read_wiring import (
    build_diagnostic_read_service,
    resolve_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.harness_host_composition import (
    resolve_harness_host_event_bus,
    resolve_harness_host_plugin_bootstrap_target,
)
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.plugin_bootstrap import bootstrap_application_plugins
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.providers.relational_store.sqlite.paths import ENV_RUNTIME_EVENTS_DB
from intergrax.runtime.diagnostics.problem_lifecycle import (
    Problem,
    ProblemId,
    ProblemLifecycleEngine,
    validate_problem_id,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    backing_execution_continuation_state_store,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.observability.export_boundary import FORBIDDEN_EXPORT_CONTENT_FIELDS
from intergrax.runtime.observability.export_health import (
    ObservabilityExporterHealthRegistry,
    ObservabilityExporterHealthSnapshot,
    ObservabilityExporterHealthStatus,
)
from intergrax.runtime.observability.operator_wiring import (
    ObservabilityExportOperatorConfig,
    OtlpExportOperatorConfig,
    build_observability_export_runtime_plugin,
)
from intergrax.runtime.observability.persistence_conformance import sample_runtime_event
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    run_request_json,
)
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host import environment_profile, factory, main, wiring
from governed_contractor_application.host.factory import create_governed_contractor_backend_app
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)
from governed_contractor_application.tests.governed_contractor_ac3_projection import (
    build_governed_contractor_test_registry_projection,
)

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "diag_final_otel"
_COMPOSE_PROJECT = "diag-final-otel-proof"
_COLLECTOR_OUTPUT_DIR = _FIXTURES_DIR / "collector-output"
_COLLECTOR_OUTPUT_FILE = _COLLECTOR_OUTPUT_DIR / "diag-final-received.jsonl"
_DEFAULT_OTLP_ENDPOINT = "http://127.0.0.1:14318/v1/logs"
_ROUTE_PREFIX = "/v1/governed_contractor"
# STRICT serving binds execution to one authoritative tenant: the activated environment.
STRICT_DIAG_FINAL_TENANT = _GCA_ENV
_FORBIDDEN_PRIVACY_SUBSTRINGS = (
    "secret prompt",
    "raw body",
    "diag-final collector available",
    "diag-final collector unavailable",
    "diag-final collector recovered",
    "diag-final restart persistence",
)


def external_otlp_proof_required() -> bool:
    raw = os.environ.get("INTERGRAX_EXTERNAL_OTLP_PROOF_REQUIRED", "").strip().lower()
    return raw in {"1", "true", "yes"}


def require_docker_for_external_otlp_proof() -> None:
    if docker_daemon_available():
        return
    if external_otlp_proof_required():
        pytest.fail("docker daemon unavailable for required external OTLP proof")
    pytest.skip("docker daemon unavailable for DIAG-FINAL external OTLP proof")


@dataclass(frozen=True, slots=True)
class DiagFinalHostComposition:
    """Resolved PRODUCT host used by the external OTLP proof."""

    app: FastAPI
    client: TestClient
    runtime: HarnessHostRuntime
    document_store: InMemoryDocumentStore
    observability_export: ObservabilityExportOperatorConfig
    health_registry: ObservabilityExporterHealthRegistry
    exporter_id: str


@dataclass(frozen=True, slots=True)
class DiagFinalCollectorStack:
    """Running local OpenTelemetry Collector stack for the proof."""

    endpoint: str
    output_host_path: Path
    compose_file: Path


def docker_cli_available() -> bool:
    return shutil.which("docker") is not None


def docker_daemon_available() -> bool:
    if not docker_cli_available():
        return False
    completed = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return completed.returncode == 0


def _run_compose(*args: str, timeout: float | None = 120) -> subprocess.CompletedProcess[str]:
    command = [
        "docker",
        "compose",
        "-p",
        _COMPOSE_PROJECT,
        "-f",
        str(_FIXTURES_DIR / "docker-compose.yml"),
        *args,
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _collector_reachable() -> bool:
    try:
        with httpx.Client(timeout=2.0) as client:
            response = client.post(
                _DEFAULT_OTLP_ENDPOINT,
                json={"resourceLogs": []},
                headers={"Content-Type": "application/json"},
            )
        return response.status_code < 500
    except Exception:
        return False


def _collector_container_id() -> str:
    completed = _run_compose("ps", "-q", "otel-collector", timeout=30)
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError(
            f"diag-final otel collector container not running:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )
    return completed.stdout.strip().splitlines()[0]


def prepare_collector_output() -> Path:
    """Fresh output file that the collector's non-root container user can write.

    The bind mount keeps host ownership, so on Linux the directory and file need
    world write access; the proof output holds only the synthetic proof records.
    """
    _COLLECTOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _COLLECTOR_OUTPUT_DIR.chmod(0o777)
    _COLLECTOR_OUTPUT_FILE.unlink(missing_ok=True)
    _COLLECTOR_OUTPUT_FILE.touch()
    _COLLECTOR_OUTPUT_FILE.chmod(0o666)
    return _COLLECTOR_OUTPUT_FILE


def start_collector_stack(tmp_path: Path) -> DiagFinalCollectorStack:
    output_host_path = prepare_collector_output()

    up = _run_compose("up", "-d", timeout=180)
    if up.returncode != 0:
        raise RuntimeError(
            f"failed to start diag-final otel collector:\nstdout={up.stdout}\nstderr={up.stderr}",
        )

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _collector_reachable():
            break
        time.sleep(0.5)
    else:
        logs = _run_compose("logs", "--no-color", "otel-collector", timeout=30)
        raise RuntimeError(
            "diag-final otel collector endpoint did not become reachable:\n"
            f"collector logs:\n{logs.stdout}\n{logs.stderr}",
        )

    _collector_container_id()

    return DiagFinalCollectorStack(
        endpoint=_DEFAULT_OTLP_ENDPOINT,
        output_host_path=output_host_path,
        compose_file=_FIXTURES_DIR / "docker-compose.yml",
    )


def stop_collector_stack() -> None:
    _run_compose("down", "-v", timeout=120)


def refresh_collector_output(stack: DiagFinalCollectorStack) -> str:
    if not stack.output_host_path.exists():
        return ""
    return stack.output_host_path.read_text(encoding="utf-8")


def parse_collector_otlp_records(collector_text: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in collector_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            # Collector NDJSON may be mid-flush while the polling loop reads the file.
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _otlp_log_record_attribute_maps(record: dict[str, object]) -> list[dict[str, object]]:
    maps: list[dict[str, object]] = []
    resource_logs = record.get("resourceLogs")
    if not isinstance(resource_logs, list):
        return maps
    for resource_log in resource_logs:
        if not isinstance(resource_log, dict):
            continue
        scope_logs = resource_log.get("scopeLogs")
        if not isinstance(scope_logs, list):
            continue
        for scope_log in scope_logs:
            if not isinstance(scope_log, dict):
                continue
            log_records = scope_log.get("logRecords")
            if not isinstance(log_records, list):
                continue
            for log_record in log_records:
                if not isinstance(log_record, dict):
                    continue
                attributes = log_record.get("attributes")
                if not isinstance(attributes, list):
                    continue
                mapped: dict[str, object] = {}
                for attribute in attributes:
                    if not isinstance(attribute, dict):
                        continue
                    key = attribute.get("key")
                    value = attribute.get("value")
                    if not isinstance(key, str) or not isinstance(value, dict):
                        continue
                    if "stringValue" in value:
                        mapped[key] = value["stringValue"]
                    elif "intValue" in value:
                        mapped[key] = value["intValue"]
                    elif "boolValue" in value:
                        mapped[key] = value["boolValue"]
                maps.append(mapped)
    return maps


def _otlp_attribute_map(record: dict[str, object]) -> dict[str, object]:
    maps = _otlp_log_record_attribute_maps(record)
    if not maps:
        return {}
    return maps[-1]


def collector_records_for_run(
    collector_text: str,
    *,
    run_id: str,
) -> list[dict[str, object]]:
    matched: list[dict[str, object]] = []
    for record in parse_collector_otlp_records(collector_text):
        attrs = _otlp_attribute_map(record)
        if attrs.get("intergrax.run_id") == run_id or run_id in json.dumps(record, ensure_ascii=False):
            matched.append(record)
    return matched


def assert_collector_identity_matches_runtime_event(
    collector_text: str,
    *,
    terminal_event: RuntimeEvent,
) -> dict[str, object]:
    records = collector_records_for_run(collector_text, run_id=str(terminal_event.run_id))
    assert records, f"collector did not receive export for run_id={terminal_event.run_id!r}"

    event_id = str(terminal_event.event_id)
    attribute_maps = [
        attrs
        for record in records
        for attrs in _otlp_log_record_attribute_maps(record)
        if attrs.get("intergrax.run_id") == str(terminal_event.run_id)
    ]
    assert attribute_maps, "collector export missing intergrax.run_id attribute"

    matching = [attrs for attrs in attribute_maps if attrs.get("intergrax.event_id") == event_id]
    assert matching, f"collector export missing event_id={event_id!r}"

    terminal_matches = [
        attrs for attrs in matching if attrs.get("intergrax.event_type") == terminal_event.event_type.value
    ]
    assert len(terminal_matches) == 1, "expected exactly one canonical HOS export per RuntimeEvent"
    chosen = terminal_matches[0]

    assert chosen.get("intergrax.run_id") == str(terminal_event.run_id)
    assert chosen.get("intergrax.attempt_id") == str(terminal_event.attempt_id)
    assert chosen.get("intergrax.execution_id") == str(terminal_event.execution_id)
    assert chosen.get("intergrax.task_id") == str(terminal_event.task_id)
    assert chosen.get("intergrax.record_kind") == "runtime_event"
    assert chosen.get("intergrax.event_type")
    return chosen


def assert_collector_hos_privacy(
    collector_text: str,
    *,
    extra_forbidden_substrings: tuple[str, ...] = (),
) -> None:
    serialized_values: list[str] = []
    for record in parse_collector_otlp_records(collector_text):
        resource_logs = record.get("resourceLogs")
        if not isinstance(resource_logs, list):
            continue
        for resource_log in resource_logs:
            if not isinstance(resource_log, dict):
                continue
            scope_logs = resource_log.get("scopeLogs")
            if not isinstance(scope_logs, list):
                continue
            for scope_log in scope_logs:
                if not isinstance(scope_log, dict):
                    continue
                log_records = scope_log.get("logRecords")
                if not isinstance(log_records, list):
                    continue
                for log_record in log_records:
                    if not isinstance(log_record, dict):
                        continue
                    body = log_record.get("body")
                    if isinstance(body, dict):
                        body_value = body.get("stringValue")
                        if isinstance(body_value, str):
                            serialized_values.append(body_value)
                    attributes = log_record.get("attributes")
                    if isinstance(attributes, list):
                        for attribute in attributes:
                            if not isinstance(attribute, dict):
                                continue
                            value = attribute.get("value")
                            if isinstance(value, dict) and "stringValue" in value:
                                string_value = value["stringValue"]
                                if isinstance(string_value, str):
                                    serialized_values.append(string_value)

    combined = "\n".join(serialized_values)
    forbidden_attribute_keys = {f"intergrax.{field_name}" for field_name in FORBIDDEN_EXPORT_CONTENT_FIELDS}
    for record in parse_collector_otlp_records(collector_text):
        for attrs in _otlp_log_record_attribute_maps(record):
            for key in attrs:
                assert key not in forbidden_attribute_keys, f"forbidden export attribute key: {key}"
    for substring in (*_FORBIDDEN_PRIVACY_SUBSTRINGS, *extra_forbidden_substrings):
        assert substring not in combined, f"raw content leaked to collector: {substring!r}"


def stop_collector_process_only() -> None:
    completed = _run_compose("stop", "otel-collector", timeout=60)
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to stop diag-final otel collector:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )


def start_collector_process_only() -> None:
    completed = _run_compose("start", "otel-collector", timeout=60)
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to start diag-final otel collector:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _collector_reachable():
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("diag-final otel collector endpoint did not become reachable after start")

    _collector_container_id()


def assert_collector_unreachable() -> None:
    assert not _collector_reachable(), "collector OTLP endpoint must be unreachable during outage"


def collector_text_has_event_id(collector_text: str, event_id: str) -> bool:
    """True only when a fully parsed log record carries ``intergrax.event_id == event_id``.

    A raw substring match is not enough: a half-flushed NDJSON line that already contains the id
    is skipped by ``parse_collector_otlp_records`` and would make the identity assertions fail.
    """
    for record in parse_collector_otlp_records(collector_text):
        for attrs in _otlp_log_record_attribute_maps(record):
            if attrs.get("intergrax.event_id") == event_id:
                return True
    return False


def collector_text_has_run_id(collector_text: str, run_id: str) -> bool:
    """True only when a fully parsed log record carries ``intergrax.run_id == run_id``."""
    for record in parse_collector_otlp_records(collector_text):
        for attrs in _otlp_log_record_attribute_maps(record):
            if attrs.get("intergrax.run_id") == run_id:
                return True
    return False


def wait_for_collector_event_id(
    stack: DiagFinalCollectorStack,
    event_id: str,
    *,
    timeout_seconds: float = 60.0,
) -> str:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        text = refresh_collector_output(stack)
        if collector_text_has_event_id(text, event_id):
            return text
        time.sleep(0.5)
    raise AssertionError(
        f"collector did not receive export for event_id={event_id!r} within {timeout_seconds}s",
    )


def wait_for_collector_run_id(
    stack: DiagFinalCollectorStack,
    run_id: str,
    *,
    timeout_seconds: float = 60.0,
) -> str:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        text = refresh_collector_output(stack)
        if collector_text_has_run_id(text, run_id):
            return text
        time.sleep(0.5)
    raise AssertionError(
        f"collector did not receive export for run_id={run_id!r} within {timeout_seconds}s",
    )


def build_observability_export_config(endpoint: str) -> ObservabilityExportOperatorConfig:
    return ObservabilityExportOperatorConfig(
        enabled=True,
        export_content=False,
        backend_id="otlp",
        otlp=OtlpExportOperatorConfig(
            endpoint=endpoint,
            service_name="diag-final-e2e",
            service_version="proof",
            environment="integration",
            timeout_seconds=0.5,
        ),
    )


def attach_retry_violation_injector(
    runtime: HarnessHostRuntime,
    *,
    tenant_id: str | tuple[str, ...],
) -> None:
    runtime_store = runtime.observability.runtime_event_store
    if runtime_store is None:
        raise ValueError("diag-final proof requires RuntimeEvent persistence")
    tenant_ids = (tenant_id,) if isinstance(tenant_id, str) else tenant_id

    def _handler(event: RuntimeEvent) -> None:
        if event.event_type is not RuntimeEventType.TASK_COMPLETED:
            return
        if event.tenant_id not in tenant_ids:
            return
        runtime_store.append(
            sample_runtime_event(
                tenant_id=event.tenant_id,
                task_id=event.task_id,
                run_id=event.run_id,
                attempt_id=event.attempt_id,
                execution_id=event.execution_id,
            ).model_copy(
                update={
                    "event_type": RuntimeEventType.RETRY_SCHEDULED,
                    "phase": ExecutionPhase.RETRY_HANDLING,
                    "timestamp": event.timestamp,
                },
            ),
            tenant_id=event.tenant_id,
        )

    resolve_harness_host_event_bus(runtime).subscribe(
        _handler,
        event_types={RuntimeEventType.TASK_COMPLETED},
        priority=10,
        subscription_id="diag_final.retry_violation_injector",
    )


def _durable_continuation_store_for_diag_final() -> object:
    backing = ExecutionContinuationDurableBacking()
    backing_execution_continuation_state_store(backing)
    return execution_continuation_state_store_from_durable_export(
        export_durable_continuation_state(backing),
    )


def build_diag_final_product_host(
    *,
    tmp_path: Path,
    document_store: InMemoryDocumentStore,
    observability_export: ObservabilityExportOperatorConfig,
    tenant_id: str | tuple[str, ...],
    inject_violation: bool = True,
) -> DiagFinalHostComposition:
    health_registry = ObservabilityExporterHealthRegistry()
    exporter_id = observability_export.backend_id
    platform = build_reference_production_platform_persistence(db_path=tmp_path / "platform_kv.db")
    continuation_store = _durable_continuation_store_for_diag_final()
    app = create_governed_contractor_backend_app(
        registry_projection=build_governed_contractor_test_registry_projection(),
        settings=GovernedContractorBackendSettings.from_env(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "runtime_events.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        document_store=document_store,
        key_value_cache=platform.kv_store,
        execution_continuation_state_store=continuation_store,
        observability_export=None,
    )
    runtime = app.state.harness_runtime
    if observability_export.enabled:
        export_plugin = build_observability_export_runtime_plugin(
            observability_export,
            health_registry=health_registry,
        )
        if export_plugin is not None:
            bootstrap_application_plugins(
                [export_plugin],
                orchestration_host=resolve_harness_host_plugin_bootstrap_target(runtime),
            )
    if inject_violation:
        attach_retry_violation_injector(runtime, tenant_id=tenant_id)
    return DiagFinalHostComposition(
        app=app,
        client=TestClient(app),
        runtime=runtime,
        document_store=document_store,
        observability_export=observability_export,
        health_registry=health_registry,
        exporter_id=exporter_id,
    )


@contextmanager
def strict_diag_final_product_host(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    document_store: InMemoryDocumentStore,
    inject_violation: bool = True,
    tenant_id: str = STRICT_DIAG_FINAL_TENANT,
    otlp_endpoint: str | None = None,
    observability_export: ObservabilityExportOperatorConfig | None = None,
    runtime_events_db: Path | None = None,
) -> Iterator[DiagFinalHostComposition]:
    """Sanctioned STRICT GCA serving session over ``document_store``.

    OTLP uses the strict test recording transport (no network export) unless
    ``otlp_endpoint`` names a real receiver; the host then exports to it through
    the strict composition itself. ``observability_export`` additionally installs the
    operator export plugin on the running host so its exporter health is observable.
    A session binds exactly one tenant, the activated environment ``tenant_id``; a
    proof over several tenants opens one session per tenant over the same
    ``document_store``, each with its own ``tmp_path``. ``runtime_events_db`` lets a
    restarted session reopen the event store of an earlier one.
    """
    with monkeypatch.context() as environment_patch:
        # The strict host keeps RuntimeEvents under one default path; each
        # session needs its own event store.
        environment_patch.setenv(ENV_RUNTIME_EVENTS_DB, str(runtime_events_db or tmp_path / "runtime_events.db"))
        if tenant_id != STRICT_DIAG_FINAL_TENANT:
            _deploy_gca_into_environment(environment_patch, tenant_id)
        with _strict_diag_final_session(
            monkeypatch=environment_patch,
            tmp_path=tmp_path,
            document_store=document_store,
            inject_violation=inject_violation,
            tenant_id=tenant_id,
            otlp_endpoint=otlp_endpoint,
            observability_export=observability_export,
            runtime_events_db=runtime_events_db,
        ) as composition:
            yield composition


def _deploy_gca_into_environment(monkeypatch: pytest.MonkeyPatch, environment_id: str) -> None:
    """Give the GCA product environment profile another environment id.

    The product ships one environment id and STRICT serving uses it as the
    execution tenant, so a second tenant is a second deployment of the same
    product profile under its own environment id. Nothing else of the profile changes.
    """
    build_profile = environment_profile.build_governed_contractor_environment_profile

    def _build(settings: GovernedContractorBackendSettings):
        return build_profile(settings).model_copy(update={"profile_id": environment_id})

    for module in (environment_profile, factory, main, wiring):
        monkeypatch.setattr(module, "build_governed_contractor_environment_profile", _build)


@contextmanager
def _strict_diag_final_session(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    document_store: InMemoryDocumentStore,
    inject_violation: bool,
    tenant_id: str,
    otlp_endpoint: str | None = None,
    observability_export: ObservabilityExportOperatorConfig | None = None,
    runtime_events_db: Path | None = None,
) -> Iterator[DiagFinalHostComposition]:
    install_strict_serving_test_environment(monkeypatch, tmp_path, otlp_endpoint=otlp_endpoint)
    session = _open_with_activation(
        tmp_path,
        environment=replace(_gca_environment(), application_environment_id=tenant_id),
        platform_document_store=document_store,
    )
    try:
        settings = strict_serving_settings(
            tmp_path,
            execution_tenant_id=tenant_id,
            runtime_policy_bundle=_test_policy_bundle(),
        )
        if runtime_events_db is not None:
            # STRICT settings carry an explicit event store path (it wins over the environment), so a
            # restarted session reopens the earlier store only through the settings.
            settings = replace(settings, runtime_events_db_path=runtime_events_db)
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(
                settings,
                execution_tenant_id=tenant_id,
            ),
        )
        runtime = app.state.harness_runtime
        try:
            if inject_violation:
                attach_retry_violation_injector(runtime, tenant_id=tenant_id)
            export_config = observability_export or ObservabilityExportOperatorConfig(enabled=False)
            health_registry = ObservabilityExporterHealthRegistry()
            if export_config.enabled:
                export_plugin = build_observability_export_runtime_plugin(
                    export_config,
                    health_registry=health_registry,
                )
                if export_plugin is not None:
                    bootstrap_application_plugins(
                        [export_plugin],
                        orchestration_host=resolve_harness_host_plugin_bootstrap_target(runtime),
                    )
            with TestClient(app) as client:
                yield DiagFinalHostComposition(
                    app=app,
                    client=client,
                    runtime=runtime,
                    document_store=document_store,
                    observability_export=export_config,
                    health_registry=health_registry,
                    exporter_id=export_config.backend_id if export_config.enabled else "otlp",
                )
        finally:
            runtime.close()
    finally:
        close_strict_serving_session(session)


def execute_strict_host_run(
    composition: DiagFinalHostComposition,
    *,
    message: str,
    tenant_id: str = STRICT_DIAG_FINAL_TENANT,
) -> dict[str, object]:
    response = composition.client.post(
        f"{_ROUTE_PREFIX}/run",
        json=run_request_json(
            tenant_id,
            message=message,
            idempotency_key=uuid.uuid4().hex,
        ),
        headers=strict_http_auth_headers(),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload.get("state") == "completed", payload
    assert payload.get("run_id")
    return payload


def wait_for_exporter_health_snapshot(
    composition: DiagFinalHostComposition,
    *,
    expected_status: ObservabilityExporterHealthStatus,
    timeout_seconds: float = 30.0,
    min_consecutive_failures: int | None = None,
    min_recovery_count: int | None = None,
) -> ObservabilityExporterHealthSnapshot:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        snapshot = composition.health_registry.get(composition.exporter_id)
        if snapshot is None:
            time.sleep(0.1)
            continue
        if snapshot.status is not expected_status:
            time.sleep(0.1)
            continue
        if min_consecutive_failures is not None and snapshot.consecutive_failures < min_consecutive_failures:
            time.sleep(0.1)
            continue
        if min_recovery_count is not None and snapshot.recovery_count < min_recovery_count:
            time.sleep(0.1)
            continue
        return snapshot
    raise AssertionError(
        "exporter health snapshot did not reach "
        f"status={expected_status.value!r} for exporter_id={composition.exporter_id!r} "
        f"within {timeout_seconds}s",
    )


def execute_host_run(
    composition: DiagFinalHostComposition,
    *,
    tenant_id: str,
    message: str,
) -> dict[str, object]:
    response = composition.client.post(
        f"{_ROUTE_PREFIX}/run",
        json={
            "tenant_id": tenant_id,
            "user_id": "diag-final-proof",
            "message": message,
            "capability": "external_contractor.adapt",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload.get("state") == "completed", payload
    assert payload.get("run_id")
    return payload


def build_read_service(composition: DiagFinalHostComposition):
    deps = resolve_host_diagnostic_read_dependencies(composition.runtime)
    return build_diagnostic_read_service(deps)


def build_host_problem_lifecycle_engine(
    composition: DiagFinalHostComposition,
) -> ProblemLifecycleEngine:
    """Construct lifecycle engine over the host's shared platform diagnostic persistence."""
    deps = resolve_host_diagnostic_read_dependencies(composition.runtime)
    return ProblemLifecycleEngine(
        deps.problem_persistence,
        deps.occurrence_persistence,
    )


def resolve_problem_via_host_lifecycle(
    composition: DiagFinalHostComposition,
    *,
    tenant_id: str,
    problem_id: str | ProblemId,
    resolved_at: datetime | None = None,
) -> Problem:
    """Explicit resolve through the same public lifecycle contract as host diagnostics."""
    lifecycle = build_host_problem_lifecycle_engine(composition)
    return lifecycle.resolve(
        tenant_id=tenant_id,
        problem_id=validate_problem_id(problem_id),
        resolved_at=resolved_at or datetime.now(UTC),
    )


def assert_runtime_event_truth(
    composition: DiagFinalHostComposition,
    *,
    tenant_id: str,
    run_id: str,
    task_id: str,
) -> RuntimeEvent:
    store = composition.runtime.observability.runtime_event_store
    assert store is not None
    events = store.list_for_run(run_id, tenant_id=tenant_id)
    terminal = [event for event in events if event.event_type is RuntimeEventType.TASK_COMPLETED]
    assert terminal, "expected terminal TASK_COMPLETED RuntimeEvent"
    assert terminal[0].tenant_id == tenant_id
    assert terminal[0].task_id == task_id
    assert terminal[0].run_id == run_id
    return terminal[0]


def assert_problem_truth(
    composition: DiagFinalHostComposition,
    *,
    tenant_id: str,
    run_id: str,
) -> str:
    read_service = build_read_service(composition)
    listed = read_service.list_problems(tenant_id=tenant_id)
    assert listed.total_count >= 1, "expected central diagnostic Problem"
    for problem in listed.problems:
        detail = read_service.get_problem(
            tenant_id=tenant_id,
            problem_id=problem.problem_id,
        )
        assert detail is not None
        occurrence_run_ids: set[str] = set()
        for occurrence in detail.occurrences:
            execution = occurrence.subject_ref.execution()
            if execution is not None:
                occurrence_run_ids.add(str(execution.run_id))
        if run_id in occurrence_run_ids:
            return str(problem.problem_id)
    raise AssertionError(f"no central Problem occurrence for run_id={run_id!r}")


def write_proof_artifact(
    artifact_dir: Path,
    *,
    run_id: str,
    task_id: str,
    attempt_id: str,
    execution_id: str,
    event_id: str,
    problem_id: str,
    terminal_event_type: str,
    collector_received: bool,
    collector_excerpt: str,
    collector_available: bool,
    restart_verified: bool,
    identity_verified: bool,
    privacy_verified: bool,
    real_collector_recovery_verified: bool = False,
    health_degraded_verified: bool = False,
    health_recovered_verified: bool = False,
    outage_event_replay_absent: bool = False,
    recovery_run_id: str | None = None,
    recovery_event_id: str | None = None,
) -> Path:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "diag-final-e2e-proof.json"
    artifact_path.write_text(
        json.dumps(
            {
                "proof_id": "HARDEN-3F-EXTERNAL-OTLP",
                "run_id": run_id,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "execution_id": execution_id,
                "event_id": event_id,
                "problem_id": problem_id,
                "terminal_runtime_event_type": terminal_event_type,
                "collector_received_export": collector_received,
                "collector_available_after_vendor_failure": collector_available,
                "restart_persistence_verified": restart_verified,
                "identity_correlation_verified": identity_verified,
                "hos_privacy_verified": privacy_verified,
                "real_collector_recovery_verified": real_collector_recovery_verified,
                "health_degraded_verified": health_degraded_verified,
                "health_recovered_verified": health_recovered_verified,
                "outage_event_replay_absent": outage_event_replay_absent,
                "recovery_run_id": recovery_run_id,
                "recovery_event_id": recovery_event_id,
                "verification_summary": {
                    "real_docker_collector_success_verified": collector_received,
                    "real_docker_collector_outage_verified": health_degraded_verified,
                    "real_docker_collector_restart_verified": real_collector_recovery_verified,
                    "real_hos_export_after_restart_verified": real_collector_recovery_verified,
                    "process_local_exporter_health_recovery_verified": health_recovered_verified,
                    "no_replay_verified": outage_event_replay_absent,
                },
                "collector_excerpt": collector_excerpt[:2000],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return artifact_path


@pytest.fixture(scope="module")
def diag_final_collector_stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DiagFinalCollectorStack]:
    require_docker_for_external_otlp_proof()
    tmp_path = tmp_path_factory.mktemp("diag-final-collector")
    stack = start_collector_stack(tmp_path)
    try:
        yield stack
    finally:
        stop_collector_stack()
