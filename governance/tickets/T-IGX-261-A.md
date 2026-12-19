# T-IGX-261-A | repair stale strict HTTP wiring in prod_q gates

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development e359eb985

## Scope

Seven tests in the dim13, dim8 and p3a gates failed on a clean `origin/development`. Root cause: stale test wiring, no product gap.

- EC-W3-10 made `environment_profile_builder` a required argument of the shared p2_c helper and updated only the p2_c caller.
- dim8 and p3a kept private copies of the profile builder and patch helper. They never gained the LOG notification binding the product host builder composes; STRICT posture correctly refuses to start without it. They also lacked the inbound verifier environment, the OTLP qualification endpoint and the recording OTLP transport.

Change: the p2_c helper owns the verifier environment and the recording OTLP transport; one `tmp_path` wrapper composes the canonical qualification profile; dim8, p3a, dim10, dim13 and dim14 use it. No assertion is changed and no test is skipped.

## Write set

- `governance/tickets/T-IGX-261-A.md`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim10_asgi_runtime_identity_continuity_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim14_stale_physical_unit_fail_closed_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim8_cross_tenant_integrated_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_a_cross_tenant_strict.py`

## Out of scope

- Identity qualification `test_h10_...`: fails on development before this change (`CriticalEventDeliveryError`); with the shared fake transport it fails later (`mapped` missing from an empty answer). The other 41 tests in that module pass.
- Some gate processes do not exit after all tests pass: the non-daemon `dependency-admission-boundary` thread is left running when a strict serving session is not drained.

## Lifecycle state

quality_gate

## Review

Independent review pending.
