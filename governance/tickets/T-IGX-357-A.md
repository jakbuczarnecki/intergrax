# T-IGX-357-A | Package B serving failure text hides DSN and inline passwords

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 453e317af

## Scope

Review finding on T-IGX-351-A (PR #1151): the failure text did not hide a password in an embedded DSN (`scheme://user:pass@host`) or `password=...` inside a sentence.

- `name=value` fragments go through the existing `sanitize_credential_error_message`.
- Each URL inside the message goes through the existing `redact_secret_shaped_values`; only the locating of URLs is local. An unparsable URL is replaced by the redaction marker.

## Write set

- `applications/governed_contractor_application/host/package_b_strict_production_serving_command.py`
- `governance/tickets/T-IGX-357-A.md`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`

## Out of scope

The single-failure path of `main()` (no close failure) prints the command error text unchanged, as before T-IGX-351-A.

## Lifecycle state

ready_for_audit

## Review

Independent review pending.
