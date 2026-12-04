# T-IGX-052-E — ARCH-FREEZE W5 standalone ECAP executable (T-AF2-ECAP-EXEC, DP-54)

## Scope

Governance scaffold for **EDER-N-0004** / MEP node **T-AF2-ECAP-EXEC**: define delivery ticket for a standalone ECAP executable (Operator option **a**). **No implementation** in this batch — external BLOCKED until W5 finals **052-D** land.

## Plan digest

Plan digest: 1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-E.md`](plans/PLAN_T-IGX-052-E.md).

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-052-E, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:50+01:00
Delegation: governance/tickets/T-IGX-052-E.md@fe8f3878905c80b8600151227b0f28774096646f
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

`uv run python -m scripts.governance.igx_gov ticket` (push-fast) for governance-only commits.

## Out of scope

`scripts/` product implementation without new approval; FRZ promotion; claiming ECAP-EXEC exists.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-4 T-IGX-052-E. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Implementer session

Implementer session: local_d3aa95e9-d2d1-4ac8-a497-e8efcdc16796

## Lifecycle state

draft