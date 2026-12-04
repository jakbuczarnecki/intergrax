# T-IGX-052-B — ARCH-FREEZE W5 freeze manifests final (T-AF2-MANIFESTS)

## Scope

FRZ-FRZ-05..08 (successor of **T-IGX-050-G** drafts). Part A (before G2): generator plus drift gate script, tests, CI wiring. Part B (from G2, after FCS): final manifests and index under `docs/project/maintainers/qualification/arch_freeze_program/manifests/`. Exact write set in plan section 3.

## Plan digest

Plan digest: 14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-B.md`](plans/PLAN_T-IGX-052-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-052-B, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:50+01:00
Delegation: governance/tickets/T-IGX-052-B.md@fe8f3878905c80b8600151227b0f28774096646f
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 5: `uv run pytest tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py` behind the pytest lock; drift script `check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

FRZ promotion; accepting manifests (W7); product refactors for manifest rows; draft generator edits.

## Implementer session

Implementer session: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Lifecycle state

plan_pending

State note: batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
