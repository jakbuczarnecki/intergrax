# T-IGX-180-A | wire recurrence into the harness host scheduler composition

Mandate: governance/mandates/M-001.yaml
Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

## Scope

Wire `intergrax/runtime/long_running/recurrence.py` into the canonical host composition
(`wire_harness_host_long_running_scheduler`), closing the "library capability, NOT wired" gap (F-D7-05) for
recurrence. A host-configured recurrence source (explicit `recurrence_rules` or the JSON array file named by
`INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE`) starts each chain on the existing scheduler ledger through
`RecurrenceMaterializer` and enables successor materialization in `LongRunningScheduler`. Hosts without recurrence
configuration are unchanged. Invalid configuration (unreadable file, bad JSON, invalid rule, duplicate rule id,
rules with a disabled scheduler) raises `RecurrenceError` before any occurrence is persisted. No new subsystem,
vendor or production configuration.

## Test contract

- `uv run pytest tests/unit/applications/test_harness_host_recurrence_wiring.py`
- `uv run ruff check` / `ruff format --check` on the changed files.

## Write set

- `intergrax/runtime/long_running/recurrence_source.py` (new)
- `intergrax/runtime/long_running/wiring.py`
- `intergrax/applications/_shared/harness_host_auxiliary_wiring.py`
- `tests/unit/applications/test_harness_host_recurrence_wiring.py` (new)
- `governance/tickets/T-IGX-180-A.md`

## Out of scope

Roadmaps and plans (the `docs/project/maintainers/plans/BACKGROUND_TASKS.md` recurrence status row needs a later
docs update), scaffold templates, retry/DLQ wiring, merge.

## Lifecycle state

quality_gate

## Review
