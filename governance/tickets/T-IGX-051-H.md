# T-IGX-051-H — RW train, lane 2: dependency batch and the dependency-ownership gate (A4-005)

## Scope

Non-product ticket of the RW product train (RW-PLAN v13 node `T-AF2-DEPS-BATCH`, appendix A1 block `T-AF2-DEPS-BATCH (T-IGX-051-H)`; lane 2, after PT-WA and PT-WB; approval route OD-AF-22: one wave packet approved by the Operator, then signed by the delegate). Drafted from EQOA-A4-005 ("Dependency ownership gate FAILS at baseline: CORE_OWNERSHIP_VIOLATION for jsonschema and tzdata", Campaign A baseline `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`), the dependency part of FRZ-DEBT-02 and FRZ-DEBT-03 (the EDER part stays with `PT-R01..R03`), and the held dependency-bot batch of PDC handoff 5.9 (Q-RW-09). Facts re-read at `origin/development` `2727a2c2364a97492202b931375772a400279a9b` and at the train tip `05699b633cdb1318c215f6529e449420efc1382c` (merge of PT-WA); the five repository files involved are identical at both and at AUDIT_BASELINE_2 `7960ae7f6c82da60ca9acdc0ceebf63810002a42`.

- Part A (firm): the two names that are declared core requirements and used by the code, `jsonschema` and `tzdata`, are added to `CORE_ALLOWLIST` in `scripts/maintenance/check_dependency_ownership.py` (owner `CORE_FOUNDATION`, data lines only, no gate logic change); new test `tests/unit/architecture/test_rw_deps_core_ownership_declared.py` with `NT-RW-DEP-01` (RW-PLAN rows `NT-ROW-003`, `NT-ROW-059`, `NT-ROW-060`), red-first at the pre-fix SHA on `jsonschema` and `tzdata`, plus a sensitivity control.
- Part B (conditional content of the firm paths `pyproject.toml` and `uv.lock`): the dependency-bot PRs that are open when `arch-freeze/rw-train` is cut are re-listed at the cut and carried one commit group each, by re-creating the change on the train (a bot PR itself is never merged, commented on, reopened or closed by this ticket). At drafting no such PR is open: #631 (aiohttp), #637 (sentence-transformers), #638 (cryptography) and #639 (PyMuPDF) were closed unmerged on 2026-11-17. The default is to carry none of them; the plan lists each with its dependency, old and new range and the effect on `uv.lock`, as input for the question Q-DEP-01.

Write set (exact list in the plan, section 5; it equals RW-PLAN appendix A1 block `T-AF2-DEPS-BATCH`, no difference, see `.tmp/session/arch-freeze/w3-drafts/deps-batch/INPUT_T-IGX-051-H.md`): 4 firm paths (`pyproject.toml`, `uv.lock`, `scripts/maintenance/check_dependency_ownership.py`, one new test file), 0 conditional, 0 product paths, no docs. No edit of `intergrax/`, `agents/`, `applications/`, `.github/`, any other gate script or the two existing dependency test files. Commits go only to branch `arch-freeze/rw-train`; every commit carries the trailer `Ref: governance/tickets/T-IGX-051-H.md`.

Dependencies and overlaps stated in the plan: PT-WA and PT-WB merged into the train first; no other train ticket lists any of the four paths. None of the four paths is a product path, so by reading the ticket does not break the IIAC activation (no validator was run).

Independent audit (RWA-05, RW-PLAN v13 `audit_flags`): required for finding A4-005, auditing node `PT-Q02` (exact-SHA wave audit at G2, a separate session that is neither this ticket's implementer nor a plan reviewer). This ticket claims no audit outcome.

No PASS, closure, FRZ promotion, stage certification or independent verification is claimed anywhere in this ticket or its plan. A4-005, FRZ-DEBT-02 and FRZ-DEBT-03 are not closed by the draft; closure conditions are in plan section 11.

## Plan digest

Plan digest: 6d9b5ab64421f85bd9d7d85561a10a0ec498aa2fcace85b395fa04dd4b78b36f

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-H.md` (drafted at `.tmp/session/arch-freeze/w3-drafts/deps-batch/PLAN_T-IGX-051-H.md`; the plan is copied unchanged into `governance/tickets/plans/` when the ticket is committed). The digest was computed with `scripts/governance/plan_digest.py` extracted from `origin/development`; it must be recomputed after any edit of the plan.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 6d9b5ab64421f85bd9d7d85561a10a0ec498aa2fcace85b395fa04dd4b78b36f

The canonical plan file carries amendment A1 (FRZ-DEBT-03). Per Q-SEAM-05 its target is effective only after the OD-AF-23 record pull request is merged.

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-051-H, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Earlier approval (history only): operator-delegate @ 2026-11-17T13:28:10+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_DELEGATION_RECORD_3.md@62dcc99faf7dc2ab95b83e8e5dae2ce845366ec2
Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

Approved: operator-delegate @ 2026-12-04T14:03:49+01:00
Delegation: governance/tickets/T-IGX-051-H.md@59d51eb1ea2c075ea9e981584d93caed632aa6d3
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Nothing was run as a test when this ticket was drafted (only throwaway runs of the gate script and of `uv lock` on copies in a scratch directory, recorded in plan section 12). One process at a time, one `uv run --frozen pytest` per verification step with multiple paths, under the lock `D:/Projekty/_wt/_locks/pytest.lock`; exact commands in plan section 7:

- Red-first (S0): `tests/unit/architecture/test_rw_deps_core_ownership_declared.py` on a detached worktree at the pre-change commit. Expected: 3 failures (`jsonschema` and `tzdata` cases of the per-requirement test, and the aggregate test) and 16 passes; the log is kept for the auditor.
- After the change (S1): all 19 items green.
- Regression (S2): `tests/unit/test_dependency_governance.py` and `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py` in one command. `test_current_project_passes_dependency_governance` is the existing mirror of `NT-RW-DEP-01` and is expected to turn green; the EBH-3 file does not test the pyproject gate and is regression only.
- L1 and lock (S3, S4): `uv run --frozen python scripts/maintenance/check_dependency_ownership.py` (expected exit 0; the exit code goes into the PR body) and `uv lock --check --offline`; the full L2 gate suite runs in CI because the lockfile may change.
- S5: `uv run --frozen ruff check` and `uv run --frozen pyright` on the changed Python files.
- This ticket edits nothing under `intergrax/contracts/`; if an amendment does, the OD-AF-11 wave-packet contract check (`measure_typ05.py` plus `typ_measure.py`) must report nothing new.
- No broad or diagnostic suite, no Docker, no vendor integration, no production configuration (C10/C15 freeze). The only network use is `uv lock` against the package indexes, and only if Part B carries an item.

## Out of scope

- Every product path (`intergrax/`, `agents/`, `applications/`), `.github/` (including `dependabot.yml` and the workflows), `docs/` (including `DEPENDENCY_OWNERSHIP.md` and the DEP4 document; question Q-DEP-05), every other gate script, the two existing dependency test files (regression only), the agent and application `pyproject.toml` files.
- Moving `jsonschema` and `tzdata` out of core (an install-contract change; question Q-DEP-04), a version upgrade of any locked package (question Q-DEP-02), the wiring of the ownership script into CI, the correction of the known-red register entry (questions Q-DEP-05, Q-DEP-06), the EDER part of FRZ-DEBT-02 and FRZ-DEBT-03 (`PT-R01..R03`).
- Any merge, comment, close, reopen or rebase of a dependency-bot PR; the IIAC re-pin, the EBH-7 pin, FRZ status promotion, stage closure, GitHub settings and rulesets, the roadmap, the FRZ checklist, PDC-X and IIAC record directories, Docker or vendor work.

## Operator decision note (not an approval)

Operator words (verbatim): "Tak, wg rekomendacji" (2026-12-04T10:34:31+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 2, row C2. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `6d9b5ab64421f85bd9d7d85561a10a0ec498aa2fcace85b395fa04dd4b78b36f`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar. The canonical plan file carries amendment A1 (section 17, FRZ-DEBT-03); the approval block above does not cover it. Q-SEAM-03 reading in the decision record: "= 0" means no seam outside the inventory; inventoried seams are owned debt with a named owner. Per Q-SEAM-05 the target development is effective only after the OD-AF-23 record pull request is merged. No PASS is recorded here.

## Lifecycle state

in_progress

## Implementer session

Implementer session: local_734e59f8-2a58-4487-aae2-b39c0fc8bfd1

## Evidence record — AF-W3-OP-B-DEBT-SETTLEMENT-01 (2026-12-04)

Owner-ticket record of the OP-B settlement (decision OD-AF-CLOSE-B2). It changes no scope text, plan, plan digest or approval above. Implementer: ARCH-FREEZE orchestration task AF-A2; base `0f842fab6941456dfa009c05116a8a9fc5d5fb5f`.

- Part A: merged earlier by PR 662 (`bda5aceb5`). Part B: nothing to carry; step 0 of that PR recorded no open dependency-bot PR, and #631, #637, #638 and #639 were closed unmerged.
- FRZ-DEBT-02: recorded `RED_AT_PREFIX` through a seeded red, manufactured on purpose and not a historical product defect. Seed `f45b6464ced54d12492a83807a48f1bdc8e4d748` (one unauthorized `CORE_ALLOWLIST` data line), revert and pin `7c53ce65a27f2a4d5d3571451bc2f5d46269256f`, node NT-RW-DEP-01c with an unchanged test blob. Publication `87f4578acf879a388246997dc84ec209100ff64c` under `T-IGX-073-E`, which holds the logs and the GA2R record.
- Deviation on record: the seed and revert commits are not a step of the approved plan. They were made under decision D1 (seeded red) relayed by the ARCH-FREEZE orchestrator, on the candidate branch `af2/051h-op-b-debt`, not on `arch-freeze/rw-train`. The net change of the gate script against the base is zero. Both commits must reach `development` without squash or rebase.
- Operator acceptance of the seeded-red form (AF-V1 finding A2-1): the seed `f45b6464` (reverted by `7c53ce65`) allowlists exactly `rw-dep-seed-undeclared`, the synthetic name of control NT-RW-DEP-01c. The Operator accepted this as a disclosed, by-construction seeded red; a stronger seed (an undeclared core requirement in `pyproject.toml`) was not required. Provenance: given in the ARCH-FREEZE orchestrator chat on 2026-12-04 at 07:47 +01:00 (answer to the acceptance question, translated from Polish: "Yes, both") and relayed to this implementer by the orchestrator session. The seed and the evidence are unchanged.
- FRZ-DEBT-03: stays `EVIDENCE_MISSING` (`ESCALATION: architecture`; options in `T-IGX-073-E`, recommended: a compatibility-seam inventory gate node through a new ticket or an amendment of this one).
- No closure of A4-005, FRZ-DEBT-02 or FRZ-DEBT-03 and no FRZ, G2 or G6 PASS is claimed; the independent audit `PT-Q02` is still required.

## Evidence record — amendment A1, FRZ-DEBT-03 (2026-12-05)

Branch `af/impl-051h`, base `8cc514cbb66a83b5c314ad9f2a201ccc1816f747`. It changes no scope text, plan, plan digest or approval above.

- Gate `scripts/maintenance/check_compatibility_seam_inventory.py`, test `tests/unit/architecture/test_rw_debt03_compatibility_seam_inventory.py`. 169 seams measured under `intergrax/`, each listed with owner `T-IGX-051-H` (the ticket that introduced the inventory and keeps the entries); no removal ticket is assigned yet and none is removed. Besides the two finding kinds of section 17.2, the gate reports `SEAM_OWNER_MISSING` for an entry without a ticket id (asserted in 1a).
- Commits: G `dd319203344cf1501eb46a59f0f30bf024cb7a14`, seed S `7e7bb3d7d7af02a7881e4df8882a3e4993b22af7`, revert and pin R `3bbb3381cfb4224268434f408dc132c84db1bc2f`; test blob `4130a5a4b18071f980e825dbf3f5d647c9fd4582` at all three; net change G to R is zero. The seed is manufactured on purpose.
- Prefix (S): 1b and 1c fail, 1a and 1d pass; `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-DEBT-03_prefix_7e7bb3d7.log`. Pin (R): 4 passed; `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-DEBT-03_pin_3bbb3381.log`.
- Deviation: the planned `-p no:cacheprovider` flag was dropped; under `--strict-config` it stops the run with `Unknown config option: cache_dir` and no test executes.
- Regression at R: 49 passed (new file, dependency-ownership file, `test_dependency_governance.py`, EBH-3); both gate scripts exit 0; `uv lock --check --offline` exit 0.
- FRZ-DEBT-02 (recorded above, PR #827): `NT-RW-DEP-01c` re-run on 2026-12-05 fails at `f45b6464` and passes at `7c53ce65`; Part A is already on the base, so the ownership gate reports no `CORE_OWNERSHIP_VIOLATION`.
- Branch condition Q-SEAM-05: the OD-AF-23 record file is on `development`, but its status line still reads "Operator signature: pending". Integration of this branch stays a human decision.
- Settlement note for the serialized ledger writer: rebind FRZ-DEBT-03 to `NT-DEBT-03-1c` and record `RED_AT_PREFIX` (prefix S, pin R, logs above) in `RED_FIRST_GA2R_RESULT`, `rw_plan_bindings.v1.json` and the generated plan files. Until then `--pre-g2` still lists FRZ-DEBT-03 as `EVIDENCE_MISSING`.
- No closure of A4-005, FRZ-DEBT-02 or FRZ-DEBT-03 and no FRZ, G2 or G6 PASS is claimed; the independent audit `PT-Q02` is still required.

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-DEBT-02 | NT-DEBT-02-1 |
| FRZ-DEBT-03 | NT-DEBT-03-1 |

| Audit row | Campaign A finding | Negative test named in the RW plan |
|---|---|---|
| NT-ROW-003 | A4-005 | NT-RW-DEP-01 |

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## Landing record: PR #827 (2026-12-04)

Recorded by ARCH-FREEZE task L-03 (S0.1). The ticket text naming `arch-freeze/rw-train` is read as `development` (decision D-01 of `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`). It changes no scope, plan, plan digest or approval.

| Item | Result |
|---|---|
| Integration | PR #827 (merge `10db2bee615f445aee11408252398ea1a2bd189b`, 2026-12-04T08:45:41+01:00) into `development`; branch merge `67a3677f6` (`af2/051h-op-b-debt`). |
| Landed | Part OP-B only: FRZ-DEBT-02 seeded red-first evidence (`RED_AT_PREFIX`); seed `f45b6464` and revert `7c53ce65` are on `development`. |
| Still open | FRZ-DEBT-03 stays `EVIDENCE_MISSING` (amendment under D-03); the independent audit `PT-Q02` is pending. |
| Lifecycle | `in_progress`. No completion, `PT-Q02`, FRZ, G2 or G6 PASS is claimed. |

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: FRZ-DEBT-03; no product work remains. Open: PT-Q02 audit and Operator signature.
