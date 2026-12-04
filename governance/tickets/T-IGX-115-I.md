# T-IGX-115-I — ARCH-FREEZE PT-G01 remainder: gate gap diagnosis

## Scope

PT-G01 gates beyond `T-IGX-046-H`, narrowed to a read-only diagnosis that writes one evidence file: per gate, definition source, tracked coverage, gap, proposed write set and proposed seeded red (FRZ-BND-01..03, FRZ-OWN-01, FRZ-OWN-04, FRZ-DOC-02, FRZ-DOC-04 support). No gate is built or changed. Exact write set in plan section 3.

## Plan digest

Plan digest: a4afdd1e71d516abf9707dc20ce1845d097b7ce3d39723d37886f29a904af60e

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-I.md`](plans/PLAN_T-IGX-115-I.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: one pytest command over the five existing architecture gate tests behind the pytest lock; `uv run python scripts/maintenance/check_seam_ledger.py`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Gate implementation, `scripts/`, `tests/`, `governance/architecture/`, `.github/`, product paths, the DP-14 slice (`T-IGX-046-H`), PT-G02, the ENT manifest, FRZ promotion.

## Lifecycle state

plan_pending — batch B3: plan finalised, digest awaiting the Operator; no work under this digest has started.
