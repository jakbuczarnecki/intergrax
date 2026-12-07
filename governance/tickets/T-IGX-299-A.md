# T-IGX-299-A | classify the ADAS durable stores in the STATE-X closed-world inventory

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development fa54a2345

## Scope

PR #1116 (T-IGX-292-A) added `sqlite_experience_store.py` without classifying it, so the STATE-X closed-world inventory failed on import and blocked collection of the tests that use it.

- `SQLiteAdasExperienceStore`: `non_authoritative_projection` (procedural projection of canonical source memory).
- `SQLiteAdasAggregateAccounting` (same PR): the name-based scanner did not discover it. The class suffix `AggregateAccounting` is added to discovery and the class is classified `outside_state_x` (experiment plane; Execution stays the budget authority).
- `w2_store.py` (T-IGX-310-A, merged while this package was open, also unclassified): `outside_state_x` (experiment plane).
- No product code, family or exclusion is changed.

## Test contract

- `uv run pytest -q tests/qualification/state_x tests/qualification/trace_x/test_trace_x_p5_r2_p2_persistence_gates.py tests/unit/runtime/adaptive/agent_design_search/test_sqlite_experience_store.py tests/unit/runtime/adaptive/agent_design_search/test_sqlite_aggregate_accounting.py`

## Residual gaps

- `SQLiteAgentDesignArchive`, `SQLitePromotionOperationJournal` and `SQLiteAdasTrialJournal` are durable but still not discovered by the name-based scanner.
- The classified ADAS stores have no platform backup or restore consistency and no host composition.
- If aggregate accounting becomes a production admission gate, its STATE-X family needs a decision.

## Write set

- `governance/tickets/T-IGX-299-A.md`
- `tests/qualification/state_x/_state_x_closed_world_durable_state_support.py`
- `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`
- `tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py`

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ 4f8af0266543f638a49013552ebf04c419617de5
Reviewer session: cli_ad6baa72-a58e-4d1a-a301-cddee68d951c
