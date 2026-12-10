# ARCH-FREEZE EDER freeze preparation (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03, line 214).
Authorizes nothing: no FRZ-DEBT PASS, no row closed, no register row edited by this change.

## Counter tool

`scripts/qualification/eder_freeze_counters.py` (read-only; tests `tests/unit/governance/test_eder_freeze_counters.py`) maps each
row of `enterprise_debt_register/register.jsonl` to a freeze disposition (FIXED = lifecycle CLOSED, ACCEPTED-RESIDUAL =
EXCEPTION_ACCEPTED, N/A = SUPERSEDED/WITHDRAWN/NA_DECISION with evidence, PARTIAL, DEFERRED, UNDISPOSED). `--check` exits 1
unless PARTIAL = 0, DEFERRED = 0, UNDISPOSED = 0 and every N/A row has evidence; it is the "EDER counters output" required by the item.

## Counters at the base commit (`uv run python -m scripts.qualification.eder_freeze_counters`)

| Counter | Value | Item target |
| --- | ---: | --- |
| Rows | 1073 | - |
| PARTIAL | 0 | 0 (met) |
| DEFERRED (`DEFERRED_AS_STATED` 23, `DEFERRED_AS_STATED_IMPACT_CLASS_REQUIRED` 2) | 25 | 0 (open) |
| N/A without evidence | 1 | 0 (open) |
| FIXED / ACCEPTED-RESIDUAL | 0 / 0 | - |
| UNDISPOSED | 1047 | 0 (open) |

UNDISPOSED by `disposition`: TRIAGE_PENDING 311, DOC_PATCH_PENDING 178, ACCEPTED_AS_STATED_RECORD_REQUIRED 199,
CURRENCY_UNVERIFIED 161, DECISION_PENDING 76, VERIFICATION_PENDING 40, STALE_SNAPSHOT_REVERIFY 33, FIX_PENDING_AFTER_PDC 29,
REQUALIFY_PENDING 20. Lifecycle: INGESTED 878, TRIAGED 195, none CLOSED. `owner_status` is CONFIRMED on all rows.
Impact classes: UNKNOWN 489, CONDITIONS 325, NONE 147, BLOCKS 112 (an UNKNOWN row may not be deferred or accepted, register README section 4).

## Acceptance status

- PARTIAL = 0: met (counter above; the older reconciliation `ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md` claims the same for wave-2 rows only).
- DEFERRED = 0, N/A evidenced, every row disposed: NOT met. 1047 rows have no FIXED/ACCEPTED-RESIDUAL/N/A disposition; closing them needs
  per-row work and independent review that this item cannot do honestly in one change, and rows closed by W3 tasks (AFS-W3-14, AFS-W3-15) depend on those tasks.
- Gate: `--check` exits 1 today; it must exit 0 at the M3 pin (AFS-W6-11).

## Operator decisions required

1. C-DEC residual acceptance: which of the 199 `ACCEPTED_AS_STATED_RECORD_REQUIRED` and 25 DEFERRED rows become ACCEPTED-RESIDUAL
   (needs acceptance record, authority, scope; UNKNOWN impact rows cannot be accepted until classified).
2. Disposition of the 76 `DECISION_PENDING` rows (EDER_DECISION_MAP.json in `arch_freeze_program/continuation/`).
3. Whether DEFERRED rows are closed by fix (W3 task) or by acceptance; DEFERRED must reach 0 either way.
4. The single N/A row without evidence (`register_class=NA_DECISION`): supply evidence or reclassify.

Register edits are elevated (`governance/merge_policy/protected_paths.yaml`, directory `enterprise_debt_register/`); none were made here.
`scripts/qualification/` and `tests/unit/governance/` are elevated paths; no Operator-tier path is touched.
