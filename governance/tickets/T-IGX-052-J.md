# T-IGX-052-J — ARCH-FREEZE K3-E: held-path exception record format and pre-G2 policy note

## Scope

Step 1 (K3-E) of amendment A1.1 in [`PLAN_T-IGX-052-I.md`](plans/PLAN_T-IGX-052-I.md): the prose format of the post-freeze held-path exception record and one section in each of the two post-freeze policy documents (FRZ-FRZ-10 support). Docs and one test; before G2. Exact write set in plan section 3. The full policy rebaseline stays with `T-B7-PFP-ACTIVATE` (plan section 1, question Q1).

## Plan digest

Plan digest: 4216e910befc546bad45804889ee7fc4d6ae78a4c1d5f1db4bba82c3490d9861

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-J.md`](plans/PLAN_T-IGX-052-J.md) (not approved: no Approved: line). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_held_path_exception_record_format.py` behind the pytest lock (red first, then green); ruff on that file; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, record schema, freeze record and NT-FRZ-10-1 (`T-IGX-052-I`), CI workflow (`T-IGX-115-B`), activation, full policy rebaseline, program ledgers, FRZ promotion, product paths.

## Lifecycle state

plan_pending
