# © Artur Czarnecki. All rights reserved.

"""W5-E — OTLP transport adapter qualification."""

from __future__ import annotations

import asyncio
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
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.observability.event_delivery import (
    BoundedEventSink,
    InternalDeliveryMetrics,
    NoopEventExportSink,
    ObservabilityExportSinkFactory,
    OtlpEventExportSink,
    RuntimeEventExportSink,
)
from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
    validate_otlp_export_configuration,
)
from intergrax.runtime.observability.exporters.otlp.otlp_transport import (
    OtlpTransport,
    runtime_event_to_otlp_log_record,
)
from testing_support.runtime_events import runtime_event_test_identity

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _event() -> RuntimeEvent:
    return RuntimeEvent(
        event_type=RuntimeEventType.TASK_PROGRESS,
        phase=ExecutionPhase.STEP_EXECUTION,
        event_kind="qualification.w5e",
        **runtime_event_test_identity(),
    )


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

    def _recording_export(_self, batch) -> LogRecordExportResult:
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
    from opentelemetry.sdk._logs.export import LogRecordExportResult

    config = OtlpExportConfiguration(
        endpoint="http://127.0.0.1:4318/v1/logs",
        protocol=OtlpProtocol.HTTP_PROTOBUF,
        timeout_seconds=1.0,
    )
    transport = OtlpTransport(config)
    transport._exporter.export = lambda _batch: LogRecordExportResult.FAILURE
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
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
        ExportLogsServiceRequest,
        ExportLogsServiceResponse,
    )

    bodies: list[bytes] = []
    status_codes: list[int] = []

    class _CollectorHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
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

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CollectorHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://{host}:{port}/v1/logs",
            protocol=OtlpProtocol.HTTP_PROTOBUF,
            timeout_seconds=2.0,
        )
        transport = OtlpTransport(config)
        payload = observability_export_payload_from_runtime_event(_event())
        transport.export(payload)
        transport.close()
        assert status_codes == [200]
        request = ExportLogsServiceRequest()
        request.ParseFromString(bodies[0])
        resource_attrs = {a.key: a.value.string_value for a in request.resource_logs[0].resource.attributes}
        assert resource_attrs.get("service.name") == "intergrax"
        assert request.resource_logs[0].scope_logs[0].log_records
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_otlp_sdk_grpc_exports_to_local_collector() -> None:
    from concurrent.futures import ThreadPoolExecutor

    import grpc
    from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
        observability_export_payload_from_runtime_event,
    )
    from opentelemetry.proto.collector.logs.v1 import logs_service_pb2_grpc
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
        ExportLogsServiceRequest,
        ExportLogsServiceResponse,
    )

    class _LogsServicer(logs_service_pb2_grpc.LogsServiceServicer):
        def Export(self, request: ExportLogsServiceRequest, context: grpc.ServicerContext):
            assert request.resource_logs
            return ExportLogsServiceResponse()

    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    logs_service_pb2_grpc.add_LogsServiceServicer_to_server(_LogsServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://127.0.0.1:{port}",
            protocol=OtlpProtocol.GRPC,
            timeout_seconds=3.0,
        )
        transport = OtlpTransport(config)
        transport.export(observability_export_payload_from_runtime_event(_event()))
        transport.close()
    finally:
        server.stop(grace=0)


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
            self.send_response(503)
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RejectHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = OtlpExportConfiguration(
            endpoint=f"http://{host}:{port}/v1/logs",
            protocol=OtlpProtocol.HTTP_PROTOBUF,
            timeout_seconds=2.0,
        )
        transport = OtlpTransport(config)
        with pytest.raises(OtlpTransportError):
            transport.export(observability_export_payload_from_runtime_event(_event()))
        transport.close()
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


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
