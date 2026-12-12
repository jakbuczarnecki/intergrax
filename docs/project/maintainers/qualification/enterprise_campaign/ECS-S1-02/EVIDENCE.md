# ECS-S1-02 OTLP transport collectors: evidence record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (item ECS-S1-02, gap class G-EVD). Requirement: R02.

## Revision and reuse

- Tested revision: a3ca484201a870039925a07d756c21c3fc34400a (development tip) plus the new test file below (committed in this PR).
- Last independent qualification (EC-02, 33 tests): 33214c615.
- `git diff --stat 33214c615 HEAD -- intergrax/runtime/observability/exporters/otlp tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py`: empty output (transport package and its test file unchanged).
- Reuse classification: REUSE for the transport code and the existing test file (unchanged since 33214c615), re-executed on the current revision; NEW for the lifecycle file. Acceptance of reuse stays subject to ECS-S5-01 equality rules.

## Commands and exit codes

- `uv run pytest tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py tests/qualification/enterprise_campaign/s1_02/test_ecs_s1_02_real_collector_lifecycle.py -q`: exit 0, 25 passed (single run, no xdist).
- The first run of the new file failed (2 tests) on a test-authoring error (nonexistent `RuntimeEventType.RUN_STARTED`); fixed in the test, no product change.

## R02 element to test map

E = tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py; N = tests/qualification/enterprise_campaign/s1_02/test_ecs_s1_02_real_collector_lifecycle.py.

| R02 element | Test | Collector |
|---|---|---|
| real SDK export, collector success, serialization (HTTP) | E::test_otlp_sdk_http_protobuf_exports_to_local_collector_and_decodes_request | real HTTP (protobuf decode) |
| real SDK export, collector success, serialization (gRPC) | E::test_otlp_sdk_grpc_exports_to_local_collector | real gRPC server |
| resource and scope preservation, canonical identity, attribute preservation | the two tests above via `_assert_collector_request_matches_runtime_event` (service.name, scope name, run/task/attempt/execution/event ids) | real |
| redacted sentinel absent from exported payloads | the same two tests: sentinel present in input, `sentinel not in exported_blob` | real |
| record mapping | E::test_runtime_event_maps_to_otlp_log_record, E::test_otlp_transport_export_invokes_sdk_with_readable_log_record | SDK seam |
| explicit result | E::test_otlp_transport_export_raises_on_sdk_rejection plus the two rejection tests below | SDK seam, real |
| HTTP 400 fails closed | E::test_otlp_sdk_http_collector_terminal_rejection_fail_closed | real HTTP returning 400 |
| gRPC INVALID_ARGUMENT fails closed | E::test_otlp_sdk_grpc_collector_terminal_rejection_fail_closed | real gRPC abort |
| unused port fails within 3 s at 0.5 s timeout | E::test_otlp_sdk_bounded_transport_failure_raises_otlp_transport_error (`elapsed <= 3.0`) | reserved unused port |
| timeout units | E::test_otlp_transport_passes_timeout_seconds_to_http_and_grpc_exporters, E::test_configuration_validation_rejects_invalid | SDK seam |
| SDK-owned gRPC endpoint, no forced insecure flag | E::test_otlp_transport_grpc_constructor_passes_endpoint_without_insecure_default (3 endpoint forms, no `insecure` kwarg); real gRPC export through an `http://` endpoint in E::test_otlp_sdk_grpc_exports_to_local_collector | seam plus real |
| flush before close, idempotent close (unit) | E::test_flush_before_close_on_transport, E::test_otlp_close_is_idempotent | mock provider, not collector-bound |
| flush before close, idempotent close against real collectors (gap closed) | N::test_http_collector_flush_before_shutdown_and_idempotent_close, N::test_grpc_collector_flush_before_shutdown_and_idempotent_close (real provider, call-through spies: order flush then shutdown, shutdown once, export after close delivers nothing) | real HTTP, real gRPC |
| close without reachable collector | N::test_no_collector_close_does_not_raise (HTTP, gRPC) | none |
| no false pass or silent loss | rejection and unused-port tests raise `OtlpTransportError`; E::test_transport_failure_isolated_from_runtime_export_bridge | real |

Only element lacking a real-collector test: flush before close and idempotent close; added in N. No product defect found; no product file changed.
