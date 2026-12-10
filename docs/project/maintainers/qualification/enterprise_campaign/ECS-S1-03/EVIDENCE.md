# ECS-S1-03 P2C admission seven-case contract: evidence record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (item ECS-S1-03, gap class G-EVD). Requirement: R03. Prior: EC-03 proven at 33214c615.

## Revision and command

- Tested revision: c4f150893cdb9475df8afaabcdddfd07efc01f42 (development tip at start) plus the new test file in this PR.
- `uv run pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py tests/qualification/enterprise_campaign/s1_03/test_ecs_s1_03_otlp_nonblocking_admission.py -q`: exit 0, 11 passed (single run, no xdist).
- Earlier iterations of the new file failed on test-authoring assumptions (a 30 s probe hold exceeded the 5 s critical completion timeout; failing-collector expectation, see Finding); no product change.

## Seven cases (existing file, real strict HTTP admission path, OTLP endpoint configured, recording transport only at the OtlpTransportPort seam)

All PASSED: g00 baseline ancestor; 01 right tenant admitted, occupancy 1 during delegate, 0 after; 02 admission denied, delegate not called, in-flight 0; 03 release after success; 04 release after delegate failure; 05 identity and scope continuity; 06 wrong request tenant rejected (400), admission seam not reached, delegate not called, in-flight 0.

## New tests (s1_03)

- slow OTLP export (1 s per export, below the 5 s critical timeout): valid admission returns 200 COMPLETED, in-flight 0.
- failing OTLP export: admission occurred and delegate ran, in-flight 0, bounded response (see Finding).
- in-flight 0 after delegate failure and after admission denial, with slow and with failing OTLP.

## Finding (decision needed, no product change made)

A collector failure on a CRITICAL runtime event fails the run closed (HTTP 502 `run_error: CriticalEventDeliveryError`) even though admission and the delegate succeeded. This is the ADR_HARNESS_W5 critical fail-closed floor (`RuntimeEventBus` is the sole owner of `CriticalEventDeliveryError`). The spec acceptance text "OTLP delivery latency or failure does not block a valid admission" holds for latency and for admission itself, but not for end-to-end success under a failing collector. Making it hold needs an ADR-level change (critical events best-effort for OTLP), a requirement change not made here. A slow export above the critical completion timeout (5 s) likewise fails closed.
