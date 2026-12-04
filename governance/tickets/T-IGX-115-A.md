# T-IGX-115-A — ARCH-FREEZE K3-A: held-path set

## Scope

The one V6.3 held-path definition and its unit test (FRZ-FRZ-10 support). Before G2. Exact write set in plan section 3.

## Plan digest

Plan digest: 10ffed6c603f2aad5c31ec28e4a4f7347645f48ca6a9d8d5aeb7fbce9e6700d9

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-A.md`](plans/PLAN_T-IGX-115-A.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 10ffed6c603f2aad5c31ec28e4a4f7347645f48ca6a9d8d5aeb7fbce9e6700d9

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-A, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-A.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_held_paths.py` behind the pytest lock; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, record schema, record and NT-FRZ-10-1 (`T-IGX-052-I`), CI workflow (`T-IGX-115-B`), ruleset settings, FRZ promotion, product paths.

## Implementer session

Implementer session: local_bcdb9770-f1ae-4829-bcc8-e8e242c63963

## Lifecycle state

quality_gate

State note: implemented on branch `af-impl-k3` (commits `5586bb801` red, `a2a36cb02` green); `igx_gov ticket` exit 0. The independent pre-PR review of `a2a36cb02` returned PASS_WITH_FINDINGS; it is not G6 and claims no PASS for FRZ or G2. Push, PR and merge are open.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/115-A/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/115-A/red.txt` | `uv run pytest tests/unit/governance/test_held_paths.py` (stub, content of `5586bb801`) | exit 1: 20 failed on assertions, 9 passed | `0dacd6bea912a5e2dd283f5a6595ae01930f04a99271da38ee06254dd2f60cb7` |
| `.tmp/proof/115-A/green.txt` | same command (content of `a2a36cb02`) | exit 0: 29 passed | `fe5ffdf8328c3184ada03dc0d901e8da014294576fd196979d88f3f101b7bfe6` |
| `.tmp/proof/115-A/ruff.txt` | `uv run ruff check scripts/governance/held_paths.py tests/unit/governance/test_held_paths.py` | exit 0 | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `.tmp/proof/115-A/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `a2a36cb02`) | exit 0 | `840a3b8eeee3e594b29717c31ca73c8ed833dcbf4d75cfc1a4391018b1d74707` |
