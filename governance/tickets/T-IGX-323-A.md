# T-IGX-323-A | EBH-5 SQLite annex: register the unaccounted touchpoints

## Authorization

Mandate: governance/mandates/M-000.yaml

Operator chat order 2026-12-07 ("Tak, zleć poprawkę"): fix the EBH-5 SQLite architecture gates failing on
`development`.

Implementer session: local_97984410-c2c2-4c65-99af-585a8277c8a7

## Scope

Eight modules under `intergrax/` call `sqlite3.connect` without an annex record. Each gets one record; gate logic,
assertions and allow rules are unchanged.

- Added by PR 1131: `promotion_approvals.py`, `promotion_registration.py` (ADAS).
- Predating PR 1131, same kind of gap: `w2_store.py` (PR 1129), `sqlite_experience_store.py` and
  `sqlite_aggregate_accounting.py` (PR 1116), `sqlite_trial_journal.py` (PR 1125), `promotion_journal.py` (PR 1114),
  `runtime/replay/sqlite_replay_store.py` (PR 1016).

Classification: the ADAS stores are `INTERNAL` like the W1 ADAS archive (no application composes them); the replay
stores are `FIXED_SUBSTRATE` because the governed contractor host composes them for strict post-run governance.
The pinned record count moves from 41 to 49.

## Test contract

- `uv run pytest tests/qualification/ebh_5/test_ebh_5_l2_integrity_gates.py
  tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py
  tests/qualification/ebh_6/test_ebh_6_mechanical_exit_gates.py
  tests/qualification/ebh_6/test_ebh_6_e01_e02_audit_findings_evidence.py
  tests/qualification/pdc_x/p6_repair/test_p6r_d8_composition.py`

## Write set

- `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py`
- `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py`
- `governance/tickets/T-IGX-323-A.md`

## Out of scope

Other red EBH-5/EBH-6 tests of `development`: missing `duckdb` in the local environment, application-services typing
debt registry drift, and the `governance-G` / `execution-G` class gates.

## Lifecycle state

quality_gate

## Review

Review: PASS @ 825305acb4fc623560a28b99ad92ca3c8508469b
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
