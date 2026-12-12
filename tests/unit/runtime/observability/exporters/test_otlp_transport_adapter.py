# © Artur Czarnecki. All rights reserved.

"""W5-E — OTLP transport adapter qualification."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Sequence
from typing import Literal
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.runtime_event_delivery_wiring import (
    resolve_application_runtime_event_delivery_wiring,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.contracts.event_delivery import (
    EventDeliveryPolicy,
    ObservabilityExportPayload,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.observability_export import (
    ConfigurationError,
    ExporterKind,
    ObservabilityExportProfile,
    OtlpExportConfiguration,
    OtlpProtocol,
    OtlpTransportError,
    OtlpTransportPort,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.payload_registry import runtime_event_with_payload
from intergrax.runtime.events.payloads.spine_families import TaskProgressPayloadV1
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.observability.event_delivery import (
    BoundedEventSink,
    InternalDeliveryMetrics,
    NoopEventExportSink,
    ObservabilityExportSinkFactory,
    OtlpEventExportSink,
    RuntimeEventExportSink,
)
from intergrax.runtime.observability.export_boundary import (
    FORBIDDEN_EXPORT_CONTENT_FIELDS,
    envelope_from_runtime_event,
    envelope_is_content_safe,
)
from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
    validate_otlp_export_configuration,
)
from intergrax.runtime.observability.exporters.otlp.otlp_transport import (
    OtlpTransport,
    runtime_event_to_otlp_log_record,
)
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import KeyValue

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_EXPORT_SCOPE_NAME = "intergrax.runtime.event_delivery"
_FORBIDDEN_CONTENT_SENTINELS = frozenset({f"__forbidden_{field}__" for field in FORBIDDEN_EXPORT_CONTENT_FIELDS})
_MESSAGE_FORBIDDEN_SENTINEL = "__forbidden_message__"


def _otlp_attribute_string_map(attributes: Iterable[KeyValue]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for kv in attributes:
        value = kv.value
        if value.HasField("string_value"):
            mapped[kv.key] = value.string_value
        elif value.HasField("int_value"):
            mapped[kv.key] = str(value.int_value)
        elif value.HasField("bool_value"):
            mapped[kv.key] = str(value.bool_value)
    return mapped


def _assert_forbidden_sentinel_present_in_input(event: RuntimeEvent) -> None:
    typed = TaskProgressPayloadV1.from_envelope(event.payload)
    assert typed.message == _MESSAGE_FORBIDDEN_SENTINEL
    assert envelope_is_content_safe(envelope_from_runtime_event(event))


def _collector_witness_event() -> RuntimeEvent:
    typed = TaskProgressPayloadV1(
        progress_kind="qualification.w5e",
        message=_MESSAGE_FORBIDDEN_SENTINEL,
    )
    return runtime_event_with_payload(_event(), typed)


def _assert_collector_request_matches_runtime_event(
    request: ExportLogsServiceRequest,
    event: RuntimeEvent,
) -> None:
    envelope = envelope_from_runtime_event(event)
    assert envelope_is_content_safe(envelope)
    resource_attrs = _otlp_attribute_string_map(request.resource_logs[0].resource.attributes)
    assert resource_attrs.get("service.name") == "intergrax"
    scope_logs = request.resource_logs[0].scope_logs
    assert scope_logs
    assert scope_logs[0].scope.name == _EXPORT_SCOPE_NAME
    log_record = scope_logs[0].log_records[0]
    body = log_record.body.string_value
    assert body == event.event_type.value
    attrs = _otlp_attribute_string_map(log_record.attributes)
    assert attrs.get("intergrax.event_type") == event.event_type.value
    assert attrs.get("intergrax.run_id") == str(event.run_id)
    assert attrs.get("intergrax.event_id") == str(event.event_id)
    assert attrs.get("intergrax.task_id") == str(event.task_id)
    assert attrs.get("intergrax.attempt_id") == str(event.attempt_id)
    assert attrs.get("intergrax.execution_id") == str(event.execution_id)
    exported_blob = " ".join((*attrs.values(), body))
    for sentinel in _FORBIDDEN_CONTENT_SENTINELS:
        assert sentinel not in exported_blob


def _event() -> RuntimeEvent:
    return RuntimeEvent(
        event_type=RuntimeEventType.TASK_PROGRESS,
        phase=ExecutionPhase.STEP_EXECUTION,
        event_kind="qualification.w5e",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _http_server_host_port(server_address: object) -> tuple[str, int]:
    assert isinstance(server_address, tuple)
    assert len(server_address) >= 2
    host, port = server_address[0], server_address[1]
    return str(host), int(port)


@pytest.mark.parametrize(
    ("profile", "expected_type"),
    [
        (
            ObservabilityExportProfile(enabled=False, exporter_kind=ExporterKind.NOOP),
            NoopEventExportSink,
        ),
        (
            ObservabilityExportProfile(enabled=True, exporter_kind=ExporterKind.OTLP),
            OtlpEventExportSink,
        ),
    ],
)
def test_factory_selection(profile: ObservabilityExportProfile, expected_type: type) -> None:
    sink = ObservabilityExportSinkFactory().create(profile)
    assert isinstance(sink, expected_type)


def test_runtime_event_maps_to_otlp_log_record() -> None:
    event = _event()
    record = runtime_event_to_otlp_log_record(event)
    assert record.body
    attrs = record.attributes or {}
    assert attrs.get("intergrax.event_type") == event.event_type.value
    assert attrs.get("intergrax.run_id") == event.run_id


def test_otlp_close_is_idempotent() -> None:
    config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=1.0,
    )
    transport = OtlpTransport(config)
    force_flush = MagicMock()
    shutdown = MagicMock()
    transport._provider.force_flush = force_flush
    transport._provider.shutdown = shutdown
    transport.close()
    transport.close()
    force_flush.assert_called_once()
    shutdown.assert_called_once()


def test_flush_before_close_on_transport() -> None:
    config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=1.0,
    )
    transport = OtlpTransport(config)
    force_flush = MagicMock()
    shutdown = MagicMock()
    transport._provider.force_flush = force_flush
    transport._provider.shutdown = shutdown
    transport.close()
    force_flush.assert_called()
    shutdown.assert_called()


@pytest.mark.asyncio
async def test_transport_failure_isolated_from_runtime_export_bridge() -> None:
    class FailingTransport(OtlpTransportPort):
        def export(self, payload: ObservabilityExportPayload) -> None:
            _ = payload
            raise OtlpTransportError("simulated otlp outage")

        def flush(self) -> None:
            return

        def close(self) -> None:
            return

    metrics = InternalDeliveryMetrics(exporter_kind="otlp")
    sink = OtlpEventExportSink(transport=FailingTransport())
    bridge = RuntimeEventExportSink(sink, delivery_metrics=metrics)
    bounded = BoundedEventSink(bridge, EventDeliveryPolicy(max_capacity=16))
    bus = RuntimeEventBus(event_sink=bounded, delivery_metrics=metrics)
    handler_calls = 0

    def _handler(_event: RuntimeEvent) -> None:
        nonlocal handler_calls
        handler_calls += 1

    bus.subscribe(_handler, event_types={RuntimeEventType.TASK_PROGRESS})
    await bus.publish(_event())
    await asyncio.sleep(0.05)
    assert handler_calls == 1
    snap = metrics.snapshot()
    assert snap.export_failed_total >= 1
    bus.close()


@pytest.mark.parametrize(
    ("endpoint", "timeout"),
    [
        ("", 1.0),
        ("http://collector", 0.0),
        ("http://collector", -1.0),
    ],
)
def test_configuration_validation_rejects_invalid(endpoint: str, timeout: float) -> None:
    config = OtlpExportConfiguration(
        endpoint=endpoint,
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=timeout,
    )
    with pytest.raises(ConfigurationError):
        validate_otlp_export_configuration(config)


def test_otlp_transport_export_invokes_sdk_with_readable_log_record() -> None:
    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.sdk._logs import ReadableLogRecord
    from opentelemetry.sdk._logs.export import LogRecordExportResult

    config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=1.0,
    )
    transport = OtlpTransport(config)
    calls: list[tuple[ReadableLogRecord, ...]] = []

    def _recording_export(
        _self: object,
        batch: Sequence[ReadableLogRecord],
    ) -> LogRecordExportResult:
        calls.append(tuple(batch))
        return LogRecordExportResult.SUCCESS

    transport._exporter.export = _recording_export.__get__(
        transport._exporter,
        type(transport._exporter),
    )
    transport.export(observability_export_payload_from_runtime_event(_event()))
    assert len(calls) == 1
    assert isinstance(calls[0][0], ReadableLogRecord)


def test_otlp_transport_export_raises_on_sdk_rejection() -> None:
    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.sdk._logs import ReadableLogRecord
    from opentelemetry.sdk._logs.export import LogRecordExportResult

    config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=1.0,
    )
    transport = OtlpTransport(config)

    def _failing_export(
        batch: Sequence[ReadableLogRecord],
    ) -> Literal[LogRecordExportResult.FAILURE]:
        _ = batch
        return LogRecordExportResult.FAILURE

    transport._exporter.export = _failing_export
    with pytest.raises(OtlpTransportError):
        transport.export(observability_export_payload_from_runtime_event(_event()))


def test_otlp_transport_passes_timeout_seconds_to_http_and_grpc_exporters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, list[float]] = {"http": [], "grpc": []}

    def _fake_http_exporter(*, endpoint: str, timeout: float) -> MagicMock:
        captured["http"].append(timeout)
        exporter = MagicMock()
        exporter.export = MagicMock(return_value=None)
        return exporter

    def _fake_grpc_exporter(
        *, endpoint: str, timeout: float, insecure: bool | None = None, **_kwargs: object
    ) -> MagicMock:
        captured["grpc"].append(timeout)
        exporter = MagicMock()
        exporter.export = MagicMock(return_value=None)
        return exporter

    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.http._log_exporter.OTLPLogExporter",
        _fake_http_exporter,
    )
    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.grpc._log_exporter.OTLPLogExporter",
        _fake_grpc_exporter,
    )
    monkeypatch.setattr(
        "intergrax.runtime.observability.exporters.otlp.otlp_transport.require_otlp_observability_dependency_profile",
        lambda: None,
    )

    http_config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=2.5,
    )
    grpc_config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4317",
        protocol=OtlpProtocol.GRPC,
        timeout_seconds=3.75,
    )
    OtlpTransport(http_config)
    OtlpTransport(grpc_config)
    assert captured["http"] == [2.5]
    assert captured["grpc"] == [3.75]


def test_otlp_sdk_http_protobuf_exports_to_local_collector_and_decodes_request() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse

    bodies: list[bytes] = []
    status_codes: list[int] = []
    request_paths: list[str] = []

    class _CollectorHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request_paths.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            bodies.append(self.rfile.read(length))
            status_codes.append(200)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            response = ExportLogsServiceResponse()
            body = response.SerializeToString()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CollectorHandler)
    host, port = _http_server_host_port(server.server_address)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport: OtlpTransport | None = None
    try:
        event = _collector_witness_event()
        _assert_forbidden_sentinel_present_in_input(event)
        config = OtlpExportConfiguration(
            endpoint=f"http://{host}:{port}/v1/logs",
            protocol=OtlpProtocol.HTTP_PROTOBUF,
            timeout_seconds=2.0,
        )
        transport = OtlpTransport(config)
        transport.export(observability_export_payload_from_runtime_event(event))
        assert status_codes == [200]
        assert request_paths == ["/v1/logs"]
        request = ExportLogsServiceRequest()
        request.ParseFromString(bodies[0])
        _assert_collector_request_matches_runtime_event(request, event)
    finally:
        if transport is not None:
            transport.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_otlp_sdk_grpc_exports_to_local_collector() -> None:
    from concurrent.futures import ThreadPoolExecutor

    import grpc
    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.proto.collector.logs.v1 import logs_service_pb2_grpc
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse

    collected: list[ExportLogsServiceRequest] = []

    class _LogsServicer(logs_service_pb2_grpc.LogsServiceServicer):
        def Export(self, request: ExportLogsServiceRequest, context: grpc.ServicerContext):
            collected.append(request)
            return ExportLogsServiceResponse()

    executor = ThreadPoolExecutor(max_workers=2)
    server = grpc.server(executor)
    logs_service_pb2_grpc.add_LogsServiceServicer_to_server(_LogsServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    transport: OtlpTransport | None = None
    try:
        event = _collector_witness_event()
        _assert_forbidden_sentinel_present_in_input(event)
        config = OtlpExportConfiguration(
            endpoint=f"http://127.0.0.1:{port}",
            protocol=OtlpProtocol.GRPC,
            timeout_seconds=3.0,
        )
        transport = OtlpTransport(config)
        transport.export(observability_export_payload_from_runtime_event(event))
        assert len(collected) == 1
        _assert_collector_request_matches_runtime_event(collected[0], event)
    finally:
        if transport is not None:
            transport.close()
        server.stop(grace=0)
        executor.shutdown(wait=False, cancel_futures=True)


def test_otlp_sdk_http_collector_terminal_rejection_fail_closed() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )

    class _RejectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(400)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RejectHandler)
    host, port = _http_server_host_port(server.server_address)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport: OtlpTransport | None = None
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://{host}:{port}/v1/logs",
            protocol=OtlpProtocol.HTTP_PROTOBUF,
            timeout_seconds=2.0,
        )
        transport = OtlpTransport(config)
        with pytest.raises(OtlpTransportError):
            transport.export(observability_export_payload_from_runtime_event(_event()))
    finally:
        if transport is not None:
            transport.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_otlp_sdk_grpc_collector_terminal_rejection_fail_closed() -> None:
    from concurrent.futures import ThreadPoolExecutor

    import grpc
    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.proto.collector.logs.v1 import logs_service_pb2_grpc

    class _RejectServicer(logs_service_pb2_grpc.LogsServiceServicer):
        def Export(self, request: ExportLogsServiceRequest, context: grpc.ServicerContext):
            _ = request
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "terminal collector rejection")

    executor = ThreadPoolExecutor(max_workers=2)
    server = grpc.server(executor)
    logs_service_pb2_grpc.add_LogsServiceServicer_to_server(_RejectServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    transport: OtlpTransport | None = None
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://127.0.0.1:{port}",
            protocol=OtlpProtocol.GRPC,
            timeout_seconds=2.0,
        )
        transport = OtlpTransport(config)
        with pytest.raises(OtlpTransportError):
            transport.export(observability_export_payload_from_runtime_event(_event()))
    finally:
        if transport is not None:
            transport.close()
        server.stop(grace=0)
        executor.shutdown(wait=False, cancel_futures=True)


def test_otlp_sdk_bounded_transport_failure_raises_otlp_transport_error() -> None:
    import socket

    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    sock.bind(("127.0.0.1", 0))
    _, unused_port = sock.getsockname()
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://127.0.0.1:{unused_port}/v1/logs",
            protocol=OtlpProtocol.HTTP_PROTOBUF,
            timeout_seconds=0.5,
        )
        transport = OtlpTransport(config)
        try:
            started = time.monotonic()
            with pytest.raises(OtlpTransportError):
                transport.export(observability_export_payload_from_runtime_event(_event()))
            elapsed = time.monotonic() - started
            assert elapsed <= 3.0
        finally:
            transport.close()
    finally:
        sock.close()


@pytest.mark.parametrize(
    "endpoint",
    (
        "http://127.0.0.1:4317",
        "https://collector.example:4317",
        "collector.example:4317",
    ),
)
def test_otlp_transport_grpc_constructor_passes_endpoint_without_insecure_default(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
) -> None:
    captured: dict[str, object] = {}

    def _fake_grpc_exporter(*, endpoint: str, timeout: float, **kwargs: object) -> MagicMock:
        captured["endpoint"] = endpoint
        captured["kwargs"] = kwargs
        exporter = MagicMock()
        exporter.export = MagicMock(return_value=None)
        return exporter

    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.grpc._log_exporter.OTLPLogExporter",
        _fake_grpc_exporter,
    )
    monkeypatch.setattr(
        "intergrax.runtime.observability.exporters.otlp.otlp_transport.require_otlp_observability_dependency_profile",
        lambda: None,
    )
    config = OtlpExportConfiguration(
        endpoint=endpoint,
        protocol=OtlpProtocol.GRPC,
        timeout_seconds=4.0,
    )
    transport = OtlpTransport(config)
    try:
        assert captured["endpoint"] == endpoint
        kwargs = captured["kwargs"]
        assert isinstance(kwargs, dict)
        assert "insecure" not in kwargs
    finally:
        transport.close()


def test_wiring_injects_otlp_transport_when_endpoint_configured() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="w5.e.otlp")
    env.observability_profile = env.observability_profile.model_copy(
        update={
            "bounded_event_delivery_enabled": True,
            "observability_exporter_kind": ExporterKind.OTLP,
            "otlp_export_endpoint": "http://127.0.0.1:4318/v1/logs",
        },
    )
    wiring = resolve_application_runtime_event_delivery_wiring(env)
    assert wiring.otlp_transport is not None
    assert isinstance(wiring.event_export_sink, OtlpEventExportSink)
