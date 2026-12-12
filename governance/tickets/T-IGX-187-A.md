# T-IGX-187-A | recurrence loader: the non-array error names the rules file

Mandate: governance/mandates/M-001.yaml
Implementer session: local_6d31b099-8e8f-4de1-93de-d5ec9167786b

## Scope

`load_recurrence_rules_file` reports "recurrence rules file must contain a JSON array" without the file path, unlike
the unreadable-file and invalid-JSON errors of the same loader. Append the path in the same form and add a regression
test. No change to which inputs are accepted.

## Test contract

- `uv run pytest tests/unit/applications/test_harness_host_recurrence_wiring.py` (the new test is red before the change)

## Write set

- `intergrax/runtime/long_running/recurrence_source.py`
- `tests/unit/applications/test_harness_host_recurrence_wiring.py`
- `governance/tickets/T-IGX-187-A.md`

## Out of scope

Other recurrence loader or scheduler behaviour.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
