# T-IGX-115-K — ARCH-FREEZE PT-R02: enterprise debt register check

## Scope

PT-R02 (EDER batch C): a read-only check of the enterprise debt register, its unit test, a dedicated CI workflow and the workflow contract test (FRZ-DEBT-01, FRZ-DEBT-05, FRZ-DEBT-06 support). Before G2; serialized with other `.github/` writers. Exact write set in plan section 3.

## Plan digest

Plan digest: bab7e33d0905daf40d77c175a31bf338da1c9a42e3d799b5ba7fef4c764b3f28

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-K.md`](plans/PLAN_T-IGX-115-K.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: operator-delegate @ 2026-12-04T18:28:23+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_5d0f37b6-f199-4f67-872e-a70889cd8d91

## Test contract

Plan section 5: one pytest command over the two new tests behind the pytest lock; the check script; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Register data, schema and README edits, register adoption, required-check or ruleset settings, the ENT manifest, other workflows, FRZ promotion, product paths.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

quality_gate

State note: implemented; workflow added, not a required check; merge order with other .github writers (Q5) is the orchestrator's.

## Evidence

Base: `3da2fec104c019ac64356009a0e2681261e20e63`. Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-K/red.txt` | `pytest of the two new test files at the red-first stub` | 14 failed, 3 passed | `af087cb9a9846f893be08a5e8b3d13b5d069f45660566e9064bfff277ccee192` |
| `.tmp/proof/115-K/green.txt` | `step 1 pytest` | 17 passed | `a100b2332575bdb382ef3911df0f5519e9853238c832f81975d0ca42936fa592` |
| `.tmp/proof/115-K/script.txt` | `uv run python scripts/governance/check_enterprise_debt_register.py` | exit 0, OK on tracked data | `6c309fb41d6e193e6710b523110f2f329a4365ffb14a193b644315e484ef066a` |
| `.tmp/proof/115-K/ruff.txt` | `step 3 ruff check` | All checks passed | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
