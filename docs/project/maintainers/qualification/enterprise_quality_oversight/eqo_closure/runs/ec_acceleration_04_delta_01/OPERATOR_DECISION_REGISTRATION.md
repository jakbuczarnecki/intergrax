# EC04-DELTA-01 — operator decision registration

SESSION_NAME: `INTEGRAX | ENTERPRISE CAMPAIGN EQO | PRE-FCS | IGX-SDD | EC04 DELTA-01 AUTHORIZED DELIVERY`

Registration channel: owner ticket checkpoints and qualification run evidence (no alternate decision registry).

## Binding operator decision (2026-11-29)

Operator approval: **APPROVED_WITH_EXACT_SCOPE**

- OD-EC-02-01 — recommended scope
- OD-EC-02-02 — option A
- OD-EC-02-03 — option A
- OD-EC-03-04 — option A
- OD-EC-03-05 — option A (OTLP adapter + external-boundary P2C/R6 isolation; no admission weakening)

Authorized GCA write-set extension: `applications/governed_contractor_application/host/factory.py`, `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py`

Authorized P2C correction: `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` — `_p2c_recording_otlp_transport` at `OtlpTransportPort` only.

Delegated execution: `governance/tickets/T-IGX-097-B.md` checkpoint **EC04-DELTA-01-PACKAGE-A-B-PUBLICATION-01**.