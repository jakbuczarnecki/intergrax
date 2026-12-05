# T-IGX-115-I — ARCH-FREEZE PT-G01 remainder: gate gap diagnosis

## Scope

PT-G01 gates beyond `T-IGX-046-H`, narrowed to a read-only diagnosis that writes one evidence file: per gate, definition source, tracked coverage, gap, proposed write set and proposed seeded red (FRZ-BND-01..03, FRZ-OWN-01, FRZ-OWN-04, FRZ-DOC-02, FRZ-DOC-04 support). No gate is built or changed. Exact write set in plan section 3.

## Plan digest

Plan digest: b652e153bac8776a3a318a0636107f2803e43565ccfb3620c9e61892888cf7aa

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-I.md`](plans/PLAN_T-IGX-115-I.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: operator-delegate @ 2026-12-04T18:28:23+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_5d0f37b6-f199-4f67-872e-a70889cd8d91

## Test contract

Plan section 5: one pytest command over the five existing architecture gate tests behind the pytest lock; `uv run python scripts/maintenance/check_seam_ledger.py`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Gate implementation, `scripts/`, `tests/`, `governance/architecture/`, `.github/`, product paths, the DP-14 slice (`T-IGX-046-H`), PT-G02, the ENT manifest, FRZ promotion.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

quality_gate

State note: diagnosis record written at HEAD e75d9a98a; no gate changed; definitions of S4a, S7a, S9, S11 not found.

## Evidence

Base: `3da2fec104c019ac64356009a0e2681261e20e63`. Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-I/pytest.txt` | `step 1 pytest of the signed plan` | 43 passed | `765fa77d75299a020dcb58d57879bd97687f2e3a187e22458a9964899053b135` |
| `.tmp/proof/115-I/seam.txt` | `uv run python scripts/maintenance/check_seam_ledger.py` | exit 0, check_seam_ledger: OK | `ed73e00d023f1d1fb401d6a844ddf273f68d6f5cd362cb4c2de7b32391cae8b0` |
