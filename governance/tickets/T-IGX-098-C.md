# T-IGX-098-C — EC04-DELTA-02 Package A observability (OTLP / P2C / R6)

## Scope

EC04-DELTA-02 Package A (R02–R04). OD-EC-03-05 A: real OTLP SDK transport witness, P2C seven-node contract, R6 sandbox root lifecycle fixes. Owner ticket distinct from T-IGX-097-B GCA scope.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package A)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — OD-EC-03-05 A.

## Write set

```text
intergrax/runtime/observability/exporters/otlp/otlp_transport.py
tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py
tests/unit/runtime/observability/test_otlp_http_transport.py
tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py
tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py
governance/tickets/T-IGX-098-C.md
```

## Checkpoint — EC04-CONTROLLED-FALLBACK-04 (R02–R04)

R02/R04 witness: `test_otlp_transport_adapter.py` local HTTP+gRPC collectors; `LogRecordExportResult.SUCCESS` in `otlp_transport.py`. R03: P2C 7/7. R04: `create_governed_contractor_process_app` factory shutdown oracle.

## Lifecycle state

validation_complete