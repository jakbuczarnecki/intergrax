# T-IGX-115-F — ARCH-FREEZE KR-19 import cycle and order-dependent cases: diagnosis

## Scope

Known red KR-19 (disposition FIX). State and exact write set: plan sections 1 and 2.

## Plan digest

Plan digest: d8c5484d13d3f94e894cab2a597882aafc2fb9bef6db36705e577431990dd873

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-F.md`](plans/PLAN_T-IGX-115-F.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: d8c5484d13d3f94e894cab2a597882aafc2fb9bef6db36705e577431990dd873

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-F, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-F.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 3.

## Out of scope

Anything outside the plan write set; register and ledger files; skip, xfail, allowlist or waiver changes; FRZ promotion.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

quality_gate

State note: diagnosis on branch `af-impl-kr`: record `continuation/kr/KR-19_IMPORT_CYCLE.md`, verdict CLOSURE CANDIDATE. Runs at 1758589d4. Independent review pending.

## Evidence

Base: `3da2fec104c019ac64356009a0e2681261e20e63`. Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-F/run1.txt` | `uv run pytest tests/unit/test_dep1_dependency_foundation.py -q` | 6 passed | `d91ceb8630e7f01467e288a0dca88c087300fe514250b30d9626efa368426734` |
| `.tmp/proof/115-F/run2.txt` | `uv run pytest tests/qualification/pdc_x/p6_repair/test_p6r_observability_import.py -q` | 7 passed | `97a8d1ee66a679a4065bb68e3f1c4a4428385aebd2d00eb28e7e4f93c4f9eb19` |
| `.tmp/proof/115-F/run3.txt` | `uv run pytest tests/qualification/pdc_x/p6_repair tests/unit/test_dep1_dependency_foundation.py -q -p no:randomly` | 111 passed | `83de8c444713dcf987dd35ecc8b160337af6e4ee360f09534da580a21a584115` |
| `.tmp/proof/115-F/run4.txt` | `uv run pytest tests/unit/test_dep1_dependency_foundation.py tests/qualification/pdc_x/p6_repair -q` | 111 passed | `e416db484f4915902b128823d4ddc8ee4bc8b6a13168634de1a876721392f699` |
