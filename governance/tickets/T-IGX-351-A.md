# T-IGX-351-A | Package B serving command exits 2 when serving and session close both fail

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 700e690da

## Scope

When serving failed and the command-owned session close also failed, a plain `ExceptionGroup` escaped `main()`, so the process exited 1 with a traceback instead of the documented failure exit 2. `test_pb_s13_uvicorn_normal_return_surfaces_close_failure` was red on the base.

- The command raises `PackageBStrictProductionServingCommandFailureGroup`, which is both an `ExceptionGroup` (both errors stay members, as `test_pb_s08` and `test_pb_s10` require) and a command error (`test_pb_s13`, exit 2).
- Its message, printed by `main()`, names both failures, expands a nested close group and redacts secret-shaped messages.
- Session close and writer release are unchanged; no second release mechanism.
- `test_pb_s14` is added for the exit code and the stderr content. Existing test expectations are unchanged.

## Write set

- `applications/governed_contractor_application/host/package_b_strict_production_serving_command.py`
- `governance/tickets/T-IGX-351-A.md`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`

## Out of scope

`KeyboardInterrupt` or `SystemExit` combined with a failing close keeps raising a `BaseExceptionGroup`.

## Lifecycle state

ready_for_audit

## Review

Independent review pending.

Review: PASS @ 3d2f4baa7880e2c87fa58f8f6c7c541acde2931c
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
