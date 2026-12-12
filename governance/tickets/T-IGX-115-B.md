# T-IGX-115-B — ARCH-FREEZE K3-F: held-path freeze CI workflow

## Scope

CI workflow for the held-path freeze guard (FRZ-FRZ-10 support). Before G2, after `T-IGX-115-A` and `T-IGX-052-I`. Exact write set in plan section 3.

## Plan digest

Plan digest: b185fd3bc44185ff21a79d6c3fdc8920840908d1bcf8801526d67aac8dd3bec2

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-B.md`](plans/PLAN_T-IGX-115-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: b185fd3bc44185ff21a79d6c3fdc8920840908d1bcf8801526d67aac8dd3bec2

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-B, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-B.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_k3_held_path_freeze_workflow.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, schema and record (`T-IGX-052-I`), held-path set (`T-IGX-115-A`), ruleset settings, FRZ promotion, product paths.

## Implementer session

Implementer session: local_bcdb9770-f1ae-4829-bcc8-e8e242c63963

## Lifecycle state

quality_gate

State note: workflow and contract test implemented on branch `af-impl-115b` (commits `bc685646c` red, `bf558ba79` green) from `origin/development` `8cc514cbb`; independent review is open. The freeze record is `INACTIVE`, so the guard passes until G2. Making the check required is an Operator settings action. FRZ-FRZ-10 stays OPEN.

- Implementer: the work was done by session `local_3c9765aa-e0c4-4fa3-8b30-c834320b4815`; the `Implementer session` field above names an earlier session that did not implement it and is left unchanged.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/T-IGX-115-B/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/T-IGX-115-B/red.txt` | `uv run pytest tests/unit/governance/test_k3_held_path_freeze_workflow.py -q` (at `bc685646c`) | exit 1: 11 failed, workflow missing | `b48a3b0b6fc226ce5a19dad69d82d61bf10dd6b68c11429ff0cf0841ebae5e2e` |
| `.tmp/proof/T-IGX-115-B/green.txt` | same command (content of `bf558ba79`) | exit 0: 11 passed | `45d6bbbb53d8635cd91a5dc7ee2815d2d94c18229a7722bfacc20ea15044834f` |
| `.tmp/proof/T-IGX-115-B/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `bf558ba79`) | exit 0 | `5796f63f83a3cb26e922ba5384a741428d950d28056f53321f978d8fea85b73c` |
