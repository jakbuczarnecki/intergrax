"""ECS-S1-02: flush-before-close and idempotent close against real OTLP collectors.

The SDK objects are real; spies only record call order and call through.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import grpc
import pytest
from intergrax.contracts.event_delivery import ObservabilityExportPayload
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.observability_export import (
    OtlpExportConfiguration,
    OtlpProtocol,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.observability.event_delivery.runtime_event_delivery import (
    observability_export_payload_from_runtime_event,
)
from intergrax.runtime.observability.exporters.otlp.otlp_transport import OtlpTransport
from opentelemetry.proto.collector.logs.v1 import logs_service_pb2_grpc
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)


def _payload() -> ObservabilityExportPayload:
    event = RuntimeEvent(
        event_type=RuntimeEventType.TASK_PROGRESS,
        phase=ExecutionPhase.STEP_EXECUTION,
        event_kind="qualification.ecs_s1_02",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    return observability_export_payload_from_runtime_event(event)


def _spy_provider(transport: OtlpTransport, calls: list[str]) -> None:
    provider = transport._provider
    real_flush = provider.force_flush
    real_shutdown = provider.shutdown

    def flush(*args: object, **kwargs: object) -> bool:
        calls.append("flush")
        return real_flush(*args, **kwargs)

    def shutdown(*args: object, **kwargs: object) -> None:
        calls.append("shutdown")
        real_shutdown(*args, **kwargs)

    provider.force_flush = flush  # type: ignore[method-assign]
    provider.shutdown = shutdown  # type: ignore[method-assign]


def _exercise(transport: OtlpTransport, received: Callable[[], int]) -> None:
    calls: list[str] = []
    _spy_provider(transport, calls)
    transport.export(_payload())
    assert received() == 1
    transport.close()
    transport.close()
    assert calls == ["flush", "shutdown"]
    transport.export(_payload())
    assert received() == 1  # export after close is a no-op, no second delivery


def test_http_collector_flush_before_shutdown_and_idempotent_close() -> None:
    hits: list[int] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            hits.append(1)
            body = ExportLogsServiceResponse().SerializeToString()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        transport = OtlpTransport(
            OtlpExportConfiguration(
                endpoint=f"http://127.0.0.1:{port}/v1/logs",
                protocol=OtlpProtocol.HTTP_PROTOBUF,
                timeout_seconds=2.0,
            )
        )
        _exercise(transport, lambda: len(hits))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_grpc_collector_flush_before_shutdown_and_idempotent_close() -> None:
    collected: list[ExportLogsServiceRequest] = []

    class _Servicer(logs_service_pb2_grpc.LogsServiceServicer):
        def Export(self, request: ExportLogsServiceRequest, context: grpc.ServicerContext):
            collected.append(request)
            return ExportLogsServiceResponse()

    executor = ThreadPoolExecutor(max_workers=2)
    server = grpc.server(executor)
    logs_service_pb2_grpc.add_LogsServiceServicer_to_server(_Servicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        transport = OtlpTransport(
            OtlpExportConfiguration(
                endpoint=f"http://127.0.0.1:{port}",
                protocol=OtlpProtocol.GRPC,
                timeout_seconds=3.0,
            )
        )
        _exercise(transport, lambda: len(collected))
    finally:
        server.stop(grace=0)
        executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.parametrize("protocol", [OtlpProtocol.HTTP_PROTOBUF, OtlpProtocol.GRPC])
def test_no_collector_close_does_not_raise(protocol: OtlpProtocol) -> None:
    transport = OtlpTransport(
        OtlpExportConfiguration(
            endpoint="http://127.0.0.1:1",
            protocol=protocol,
            timeout_seconds=0.5,
        )
    )
    transport.close()
    transport.close()
