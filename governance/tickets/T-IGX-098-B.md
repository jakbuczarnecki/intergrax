# T-IGX-098-B — EC04-DELTA-02 Package C (COMPAT-X / REPLAY-X)

## Scope

EC04-DELTA-02 Package C (R10–R12). OD-EC-02-02 option A: exact COMPAT-X membership delta in `accepted_shim_delta_replay_x_05549f9.json`; EC03 replay disposition wiring; stale `intergrax/runtime/__init__.py` row removal; mechanical gates with exact residuals for RED witnesses.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package C; precedent T-IGX-041-L, T-IGX-066-A)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — OD-EC-02-02 A.

## Write set

```text
tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json
tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py
tests/qualification/roadmap_replay_x/_ec03_prod_delta.py
tests/qualification/roadmap_replay_x/_prod_delta_disposition.py
tests/qualification/roadmap_replay_x/_w06_eqo_prod_delta.py
tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py
governance/tickets/T-IGX-098-B.md
```

## Test contract

```text
uv run pytest tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py tests/qualification/compat_x/test_compat_x_deprecation_r5_p0_gates.py -q
uv run pytest tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q
```

## Out of scope

Classifier/discovery changes; DUP-X re-pin; GCA product deltas.

## Owner checkpoint — EC04-R11 LKW replay disposition (EC-0004)

- Promoted exactly one authoritative EC03 path to PASS accounting: `applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py` with path-exact qualification head `5d0b6c67bf960283cde669daf9ec878d3466a202` (T-IGX-075-D owner witness). Accepted/residual: 21/5 (was 20/6); JSONL membership 26 unchanged.
- Negative controls: stale EC03 head and cross-path LKW head fail closed via `scoped_prod_delta_disposition_violations`.
- Owner witness: `uv run pytest applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py -q` → 11 passed.
- Scoped disposition: `uv run pytest tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q` (executor run @ candidate).
- Package-wide mechanical gates (`test_roadmap_replay_x_mechanical_exit_gates.py`) remain red on `development`; not scoped success.

## Owner checkpoint — EC04-CONTROLLED-FALLBACK-06 (C0)

- Removed unauthorized `_EC04_SUPPLEMENTAL_SCOPED` disposition rows (`368ce2f16` regression); production paths unchanged.
- Restored fail-closed `historical_evidence_invalidation_violations()` — EC03 RED/MISSING/UNKNOWN/INVALIDATED residual paths are not exempt from unscoped prod-delta tally.
- Negative controls: `test_ec04_rejects_unauthorized_supplemental_paths_from_ec03_membership`, `test_ec03_red_residual_witnesses_remain_unqualified_production_deltas`, `test_ec03_residual_accounting_not_exempt_from_historical_invalidation_gate`.
- Qualification: `uv run pytest tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py -q` → **8 passed**, exit **0**.
- Mechanical gates: `test_replay_x_prod_delta_empty_since_dup_x`, `historical_evidence_invalidated_by_later_changes` remain **FAIL** on `development` (explicit unscoped prod delta; not masked).

## Owner checkpoint — EC-P-10 diagnosis (Enterprise Campaign, R10-R12)

- R10 means the REPLAY-X mechanical gates green on `development`. They stay red: static measurement at `a447ac0c0` finds about 187 production paths changed since the DUP-X pin without a disposition (158 last changed under T-IGX-051-G), including the 5 EC03 RED residuals.
- These dispositions are outside the Package C exact set. R10 and R12 residual moves to T-IGX-121-A; R10 and R12 are not satisfied by this ticket.
- Test contract defect fixed: `test_ec03_residual_accounting_not_exempt_from_historical_invalidation_gate` required unscoped violations on the live repository, contradicting the mechanical gates. It is now a synthetic-repository negative control per residual path.
- R11: scoped disposition published and independently verified (checkpoint above, 21 accepted / 5 residual).
- Qualification (base `3f24b7bdb` plus this change), the six test-contract files in one command: **97 passed, 11 failed**. All EC03 disposition tests pass.
- Failing, 3 mechanical gates: unscoped production delta (`historical_evidence_invalidated_by_later_changes` = 3, `vendor_neutrality_replay_failures` = 1 through `unexpected_prod_delta_for_vbn`). Moves to T-IGX-121-A.
- Failing, 8 tests in `test_compat_x_pdc_x_p7_repin_delta.py`: current-head compatibility inventory drifted from the accepted pins (raw candidates 7489, accepted 7417; further shim paths). Not fixed here and not covered by T-IGX-121-A.

## Lifecycle state

in_progress