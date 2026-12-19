# T-IGX-115-M — ARCH-FREEZE KR-15 order-dependent reds: polluter hunt

## Scope

Known red KR-15 (disposition FIX). State and exact write set: plan sections 1 and 2.

## Plan digest

Plan digest: 2dea887482b35fdc65c204fc389f922b60eeb40047c8f146e69572962f68b5d1

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-M.md`](plans/PLAN_T-IGX-115-M.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 2dea887482b35fdc65c204fc389f922b60eeb40047c8f146e69572962f68b5d1

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-M, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-M.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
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

State note: diagnosis recorded in KR-15_POLLUTER.md: NOT FOUND, the reproduced reds are order-independent; independent review pending.

## Evidence

Base: `27f6eff4c` (run HEADs are listed in the record). Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-M/run1.txt` | `uv run pytest tests/unit/applications/test_harness_evaluation_wiring.py -q` | 12 passed | `f5b16fdce9c8cc54c0d5b7576d66b76d724c09ee0ce71bd5465907e1aa28cdf3` |
| `.tmp/proof/115-M/run2.txt` | `uv run pytest tests/contract tests/qualification/compat_x tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/applications/test_harness_evaluation_wiring.py -q` | 23 failed, 451 passed | `3807261775bbda499c7bc9b53b864fdd322de9a4f240049b61a13b6b4951b885` |
| `.tmp/proof/115-M/run3.txt` | `uv run pytest tests/qualification/compat_x -q` | 23 failed, 337 passed (branch 2f7b6a2a1) | `f26995a5b2555a3ebd4fa0cf98f2f52e823b2c925dd436833d7d12f210b0556e` |
| `.tmp/proof/115-M/base.txt` | `uv run pytest tests/qualification/compat_x -q` | 23 failed, 337 passed (clean origin/development 27f6eff4c) | `5f0e7440f298b274cd4954fac424b171174a3316afa67d16a2171fe70a9f295b` |
