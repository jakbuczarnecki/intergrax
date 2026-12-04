# T-IGX-052-I - Post-freeze policy gate: held-path guard activation (FRZ-FRZ-10)

## Owner

AF-CLOSE orchestrator allocation (OP-B, 2026-11-27); not an Operator decision. Opened by T-IGX-078-F as an ownership ticket.

## Scope

FRZ-FRZ-10 is `RED_FIRST_LATER_WAVE` (RED-CLASSES decision 2026-11-26, confirmed 2026-11-27 as OD-AF-CLOSE-B1). Pre-G2 (App V6.3): held-path guard prep before G2. Functional: T-B7-PFP-ACTIVATE (W5). Verification: T-B7-PFP-VERIFY (W8).

The ticket owns:

- the held-path guard, so that after activation a change to a frozen path without an exception record fails the policy gate;
- the planned negative test NT-FRZ-10-1 (`tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, not authored yet).

The candidate write set is listed under this ticket in `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`. It is indicative. This ticket grants no write authority: a plan with an explicit write set and its approval are required first.

## Plan digest

Plan digest: 706a350eb87ea87ef4f3aace27e0b549c53d5ec63c0b302b4231c7d29671ee5e

Canonical plan: [governance/tickets/plans/PLAN_T-IGX-052-I.md](plans/PLAN_T-IGX-052-I.md) (DRAFT — no Approved: line).

## Out of scope

Every product, script or test edit until a plan is approved. No FRZ status is changed by this ticket file.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-4 T-IGX-052-I. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 706a350eb87ea87ef4f3aace27e0b549c53d5ec63c0b302b4231c7d29671ee5e

The canonical plan file carries Amendment A1 (held-path guard write set). This digest supersedes the unamended plan digest `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922`; only the digest above is to be signed. Approving it accepts the defaults of A1.9 (B1-B3).

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-052-I, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:50+01:00
Delegation: governance/tickets/T-IGX-052-I.md@fe8f3878905c80b8600151227b0f28774096646f
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Implementer session

Implementer session: local_bcdb9770-f1ae-4829-bcc8-e8e242c63963

## Lifecycle state

plan_pending
