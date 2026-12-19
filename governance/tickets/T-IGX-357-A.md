# T-IGX-357-A | Package B serving failure text hides DSN and inline passwords

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 453e317af

## Scope

Review finding on T-IGX-351-A (PR #1151): the failure text did not hide a password in an embedded DSN (`scheme://user:pass@host`) or `password=...` inside a sentence.

- `name=value` fragments go through the existing `sanitize_credential_error_message`.
- Each URL inside the message goes through the existing `redact_secret_shaped_values`; only the locating of URLs is local. An unparsable URL is replaced by the redaction marker.

- The error print in `main()`, the command's only one, applies the same redaction, also when serving fails and the session close succeeds.

## Write set

- `applications/governed_contractor_application/host/package_b_strict_production_serving_command.py`
- `governance/tickets/T-IGX-357-A.md`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`

## Out of scope

Tracebacks of errors that escape `main()` (interrupts, unexpected errors while opening the session) are unchanged.

## Lifecycle state

ready_for_audit

## Review

Independent review pending.

Review: PASS @ 9c13a0ba1d34415b0ae37ef2a4b8f6496ba43dea
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
