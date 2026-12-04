# T-IGX-053-I — ARCH-FREEZE W5 PT-S06 enforcement stage + ENT prefreeze link

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Scope

WP-12 **PT-S06** (AR-52): boundary gates in CI (Part A, before G2: new `boundary-gates` workflow and contract test) and as required checks (Part B, after PT-S04, human settings). Predecessor edge to `T-IGX-052-A`. Needs `T-IGX-046-H`. Exact write set in plan section 4.

## Plan digest

Plan digest: b79965d829e4960b941c63ddb5b23a898186087a4c3ddbbd90306d996c42cd6b

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-I.md`](plans/PLAN_T-IGX-053-I.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: b79965d829e4960b941c63ddb5b23a898186087a4c3ddbbd90306d996c42cd6b

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-053-I, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:51+01:00
Delegation: governance/tickets/T-IGX-053-I.md@45ab79af2bf2a6a69587a1586ba1ed8e4ea48e1b
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 6: `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` behind the pytest lock; the four green boundary scripts; `igx_gov ticket`.

## Out of scope

Baseline promotion (**052-A**) before empty product diff assertion; product fixes; gate script changes; M3 pin.

## Implementer session

Implementer session: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Lifecycle state

plan_pending

State note: batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
