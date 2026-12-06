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

quality_gate

State note: Part A implemented on branch `af-impl-s14a` (commits `526b41122` red, `316815d89` green), stacked on the `T-IGX-053-H` Part A commits; `igx_gov ticket` exit 0 at `316815d89`. The `T-IGX-052-I` guard prep named as a Part A prerequisite is not on the branch base: it must land before this Part A is merged. `check_integration_vendor_imports.py` still exits 1 and is not wired. Independent review is open. Part B is not started.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/053-I/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/053-I/red.txt` | `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` (content of `526b41122`) | exit 1: 6 failed on assertions | `fbfd95090740a829d2dcc2c232924fc28cc78c2a2667c3963ce84921c4274bd4` |
| `.tmp/proof/053-I/green.txt` | same command (content of `316815d89`) | exit 0: 6 passed | `944c1cbd59d8924464922e7ad2a93d0980957635104879e98cf06b5b287f1648` |
| `.tmp/proof/053-I/gates.txt` | plan section 6 gate scripts, plus `check_integration_vendor_imports.py` | four exit 0; integration vendor gate exit 1 | `a983a7edfc8240c3f76bf1c1886dbdd6cf5bc6b055b67fe9e7ac5a522cd61269` |
| `.tmp/proof/053-I/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `316815d89`) | exit 0 | `2335adaeb7fd61cd3ff748c4ea584bdd58f16dbbe634f49a49a841baf9022dce` |
