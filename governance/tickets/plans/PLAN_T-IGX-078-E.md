# PLAN T-IGX-078-E — FRZ-PLG-08 NOT_COMPOSED gate exception correctness (NT-PLG-08-1)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-078-E (lane K1-D). **Dependency:** T-IGX-051-F owns `scripts/gates/check_not_composed_reachability.py` and NT-RW-GATES-NC-RAISE; this ticket reuses that gate after correction.

## Purpose

FRZ-PLG-08 remains OPEN (DP-30, DP-37). The NOT_COMPOSED reachability gate must distinguish expected domain refusal from accidental pass-through and from unexpected exceptions (`AssertionError`, `RuntimeError`, etc.). Today `main()` treats any `Exception` as exit 0.

## Required gate behavior (post-approval)

| Condition | Exit code |
|---|---:|
| Expected `RevisionTrustAdmissionNotComposedError` (sole expected refusal for the current probe) | 0 |
| No exception (pass-through) | 1 |
| Unexpected exception | 1 with diagnostic naming the actual exception type |

No change to trust admission product semantics. No edit to `deploy_activate_pipeline.py` in this ticket.

## Write set (exact)

| Path | Intent |
|---|---|
| `scripts/gates/check_not_composed_reachability.py` | Narrow exception handling per table above |
| `tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py` | **New** — NT-PLG-08-1 |

## Out of write set (unauthorized extension)

`intergrax/applications/_shared/deploy_activate_pipeline.py`; dynamic registration product paths; FRZ status rows; `governance/qualification/**` promotion artifacts.

## Negative test contract NT-PLG-08-1

1. Real expected domain refusal → PASS (gate exit 0).
2. Injected unexpected `RuntimeError` → gate failure (exit 1).
3. Injected unexpected `AssertionError` → gate failure (exit 1).
4. Unexpected successful pass-through → gate failure (exit 1).

Scope: NOT_COMPOSED enforcement; DP-30 exception handling; DP-37 disposition. Does not prove full dynamic registration capability or declare full FRZ-PLG-08 closure; UPGRADE stays in DP-30 exception scope. Unexpected `RuntimeError`, `AssertionError`, or any other accidental exception must not yield gate PASS.

## Verification (post-approval)

- `uv run pytest tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py -q`
- `uv run python scripts/gates/check_not_composed_reachability.py --probe` (steady control after fix)
