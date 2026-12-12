# ECS-S1-03 P2C admission seven-case contract: evidence record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (item ECS-S1-03, gap class G-EVD). Requirement: R03. Prior: EC-03 proven at 33214c615.

## Decision recorded

- The critical-event fail-closed requirement stays in force (ADR_HARNESS_W5: `RuntimeEventBus` is the sole owner of `CriticalEventDeliveryError`). Neither the specification nor the ADR is changed; no assertion is weakened; no product code is changed.
- Acceptance clause 2 ("OTLP delivery latency or failure does not block a valid admission") is read as "admission is not blocked or delayed by OTLP". The final execution result is reported separately and is not claimed to be a success under a failing collector.

## Revision and command

- Base revision: b1eac1bef7977975ae23fb06dbd4eee38db40ac9 (development tip at start) plus the test changes in this PR.
- `uv run pytest tests/qualification/enterprise_campaign/s1_03 tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py -q --durations=5`: exit 0, 13 passed, 152.05 s (single run, no xdist). The first test of the run took 97 s (cold start); later tests 4-7 s.

## Admission versus execution outcome

Admission observable (real strict HTTP admission path, OTLP endpoint configured, recording transport only at the `OtlpTransportPort` seam): the inner delegate is reached exactly once while the physical serving-unit admission reports occupancy 1 (lease acquired, decision ACCEPTED), within a 4.0 s bound measured from request start (below the 5 s critical completion timeout).

| Case | Admission outcome | Execution outcome | In-flight after | Exit |
|---|---|---|---|---|
| p2c_01 right tenant, valid OTLP | ACCEPTED (occupancy 1 during delegate) | 200 COMPLETED | 0 | pass |
| p2c_02 admission closed | DENIED (delegate not called) | 502 run_error | 0 | pass |
| p2c_03 release after success | ACCEPTED | 200 COMPLETED | 0 | pass |
| p2c_04 release after delegate failure | ACCEPTED | 502 run_error (delegate failure) | 0 | pass |
| p2c_05 identity and scope continuity | ACCEPTED, identity/scope bound | 200 COMPLETED | 0 | pass |
| p2c_06 wrong request tenant | not reached (400) | 400, delegate not called | 0 | pass |
| g00 baseline ancestor | n/a | n/a | n/a | pass |
| OTLP slow (1 s per export) | ACCEPTED, within 4.0 s bound, occupancy 1 | 200 COMPLETED | 0 | pass |
| OTLP failing collector | ACCEPTED, within 4.0 s bound, occupancy 1 | 502 `run_error: CriticalEventDeliveryError` (fail-closed, unchanged) | 0 | pass |
| OTLP slow/failing, then delegate failure | ACCEPTED | 502 run_error | 0 | pass |
| OTLP slow/failing, then admission closed | DENIED (delegate not called) | 502 run_error | 0 | pass |

Tests: `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` (seven cases, unchanged), `tests/qualification/enterprise_campaign/s1_03/test_ecs_s1_03_otlp_nonblocking_admission.py` (unchanged), and the new `test_ecs_s1_03_admission_vs_execution_outcome.py` asserting (a) admission, (b) execution and (c) in-flight 0 separately for slow and failing OTLP.

## Limits

- A slow export above the 5 s critical completion timeout likewise fails the execution closed; not exercised here.
- The admission timing bound is a coarse margin, not a measured latency distribution.

## Acceptance is not claimed here; an independent reviewer must verify

1. The reading of clause 2 as "admission not blocked" (with fail-closed execution reported apart) is acceptable to the requirement owner.
2. Entering the delegate with occupancy 1 is a sufficient observable of an ACCEPTED admission decision on the real path.
3. The 4.0 s bound is adequate evidence that OTLP did not delay the decision.
4. The seven P2C cases still carry their fail-closed, identity, authorization and ownership-release assertions (files unchanged).
5. The run reproduces at the stated revision (13 passed, exit 0).
