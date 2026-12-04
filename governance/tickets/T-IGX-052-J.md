# T-IGX-052-J — ARCH-FREEZE K3-E: held-path exception record format and pre-G2 policy note

## Approved

Approved: operator-delegate @ 2026-12-04T19:36:43+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_90c255de-c49c-4c4f-9e56-d418b8826b31

## Implementer session

Implementer session: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Scope

Step 1 (K3-E) of amendment A1.1 in [`PLAN_T-IGX-052-I.md`](plans/PLAN_T-IGX-052-I.md): the prose format of the post-freeze held-path exception record and one section in each of the two post-freeze policy documents (FRZ-FRZ-10 support). Docs and one test; before G2. Exact write set in plan section 3. The full policy rebaseline stays with `T-B7-PFP-ACTIVATE` (plan section 1, question Q1).

## Plan digest

Plan digest: 4216e910befc546bad45804889ee7fc4d6ae78a4c1d5f1db4bba82c3490d9861

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-J.md`](plans/PLAN_T-IGX-052-J.md) (approved: see the Approved section). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_held_path_exception_record_format.py` behind the pytest lock (red first, then green); ruff on that file; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, record schema, freeze record and NT-FRZ-10-1 (`T-IGX-052-I`), CI workflow (`T-IGX-115-B`), activation, full policy rebaseline, program ledgers, FRZ promotion, product paths.

## Lifecycle state

quality_gate

State note: Implemented on branch `af-impl-s14a` (commits `a73354d56` red, `003959554` green), folded into pull request #880; `igx_gov ticket` exit 0 at `003959554`. Independent review is open. FRZ-FRZ-10 stays OPEN.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/052-J/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/052-J/red.txt` | `uv run pytest tests/unit/governance/test_held_path_exception_record_format.py` (at `a73354d56`) | exit 1: 7 failed on assertions | `7192e0945c39a95fba77f7da38daf7135892d9b5acfa651911acbdf49cf8a4e0` |
| `.tmp/proof/052-J/green.txt` | same command (content of `003959554`) | exit 0: 7 passed | `cfac486ae1d5bf4ac8b14f689849bda0c4138c2ffedd9631aad2e5cd8ebcad45` |
| `.tmp/proof/052-J/ruff.txt` | `uv run ruff check tests/unit/governance/test_held_path_exception_record_format.py` | exit 0 | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `.tmp/proof/052-J/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `003959554`) | exit 0 | `d607f3871aa876a8432d3353bfd85a7c0190f2347ba3b5cd0bc98116c2fca10b` |
