# II-W0-05 candidate C qualification record (IIS-W0-05, A1.5 steps 1 to 6 (Phase B steps 1 to 8))

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-05, "Main architecture documentation"). Procedure: `governance/tickets/plans/PLAN_T-IGX-079-E.md`, Amendment 01 (A1.1 to A1.5) with Q01 to Q07 and Phase A/B, adapted per section 2. Current state before this record: `II-W0-05_CANDIDATE_REVERIFICATION.md` (PR #1757, merge `9a392f93a`), whose Operator decisions 1 to 8 this record answers in part.
This record documents the producer run of the candidate qualification at the constructed candidate `C` (third attempt, run3) up to the NOT_ACCEPTED manifest of section 6, and then (section 6.2) records the Operator's acceptance of that manifest (D8), its byte-for-byte materialization and the re-execution of EVOL-X at the same `C` with that baseline. Every PASS below is a **producer result**, not an independent review. It makes no G6 claim and no claim beyond D8 (in particular no global baseline promotion). It changes no register status, closure, gate, baseline or qualification status (all Operator-reserved).

Summary (producer results, run3 at the third candidate `C` = `d343d34baea7ba323dce3abffc2e012abad29cac`; `T` = `9c47db868d5dfebb8258bcd5489a39aee5c115f6`, the merge of #1799): `T`, `R`, `C` built and proven (section 3, Appendix B). Q01 PASS; Q02 PASS with recorded gaps; **Q03 PASS** (0 broken links or anchors introduced by `R..C`; the section 54 link resolves, row 4); Q04 and Q06 PASS; Q05 `git diff --check R C` PASS; **Q05 EOL preservation NOT MET, accepted by Operator decision D5 as a recorded deviation** (row 8); README scope recorded (row 8); the Q01 rewording of status labels and pending conditions accepted by D7; Q07 documentary commands PASS at `R` and at `C`. EVOL-X without a baseline exits 2 as expected (A1 to A3, A5 to A7 PASS; A4 SKIPPED with evidence; A8 FAIL `no accepted baseline manifest supplied`); A5 population 356 of 356 passed (zero failures, TEN-FINAL included); ENT-AUDIT-X dry run exit 2 (31 planned, 0 executed), certifying run PASS 31 of 31 (ENT-A-PRD-01 and TEN-IDENTITY exit 0); governance smoke (`--no-reuse`, executed) PASS, 1914 passed. The manifest (SHA-256 `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369`) was `NOT_ACCEPTED` when produced; the Operator accepted it (D8), it was materialized byte for byte as the ACCEPTED file, and EVOL-X with that baseline at the same `C` exits 0 with **A8 PASS** (A1 to A3, A5 to A8 PASS, A4 SKIPPED with evidence; section 6.2). Run2 (`T` = `dd7b0c069`) and run1 are superseded (sections 9 and 10).

## 1. Operator decisions (labelled English rendering; originally given in Polish in chat on 2026-12-13)

- D1. "I approve the substantive qualification procedure of Amendment 01 for IIS-W0-05, adapted to the governance in force after PR #1345, without restoring historical mandates, tickets, plan-digest approval or Ref validators."
- D2. "Adopt the current origin/development as the pinned candidate T, record its full SHA, prepare R and C per the approved procedure, and run all required qualification tests through the existing authorized CI and qualification mechanisms." D2 authorizes the heavy runs (`IGX_OPERATOR_HEAVY_TESTS=1`); no xdist, at most 10 concurrent pytest, at least 3 GB free RAM.
- D3. "I remain the competent Operator accepting EVOL-X A8. Prepare the manifest bound to the exact candidate SHA and its digest, have it independently verified, and present it for acceptance. Do not treat this instruction as acceptance of a manifest that does not exist yet."
- D4. "I designate a separate independent-quality-auditor session as the independent qualifier, keeping implementation and qualification separate."

- D5 (Q05-1A). Answering the escalation of the second review, "Yes, as recommended" (2026-12-13, chat; labelled English rendering): accept the LF conversion of the `W` files as it stands (commit `564ae9b72`, which converted 38 paths to LF; `cd6ee42f7` (#1345), which re-added CRLF to `DOCUMENTATION_MAP.md`; and `dd7b0c069` (#1767), which converted `DOCUMENTATION_MAP.md` and five documents back to LF) and record the deviation from F-W0B-23 and the plan rule Q05 (no broad EOL normalization). LF is the repository norm and `.gitattributes` has no rule for `*.md`. No revert.
- D6 (Q03-2A). Same answer: remove the dead anchor `#54-...` in `docs/project/technical/guides/IDEAL_HARNESS_AI_ARCHITECTURE.md` line 848 and point the link at the `ADAPTIVE_HARNESS_INTELLIGENCE.md` document itself. Carried out by PR #1799 (merge `9c47db868d5dfebb8258bcd5489a39aee5c115f6`), a separate ordinary PR on `development`.
- D7 (Q01-3). Same answer: accept the rewording of status labels and pending conditions in the external-program documents carried by `R..C` (AO roadmap and capability model, SFX, ASF-SEF, ECAP-related labels); no predicate changes.

- D8 (manifest acceptance, 2026-12-13, chat; verbatim answer): "I accept the manifest". Given in response to the question "Do you accept the A8 manifest 06045d12... bound to C d343d34b?", which presented the full SHA-256 `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369` and `C` = `d343d34baea7ba323dce3abffc2e012abad29cac`. D8 is bound to that digest and that `C` and carries no further scope: no global EVOL-X baseline is promoted.

D3 was not an acceptance; D8 is. Until D8 the manifest of section 6 was `NOT_ACCEPTED`. D5 to D7 are dispositions of findings of this run; they do not accept the manifest and do not replace the independent review.

## 2. Adaptation of Amendment 01 to the governance in force (D1)

| # | Amendment 01 / Q07 / Q08 element | Adaptation used here | Reason |
|---|---|---|---|
| 1 | `Ref: governance/tickets/T-IGX-079-E.md` trailer on `R` and `C` (A1.5) | No `Ref:` trailer. `R` and `C` are committed without hook bypass; the hooks ran and passed. | `Ref:` checks retired by PR #1345; D1. |
| 2 | `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py` (Q07) | Not run. Their absence at `C` is confirmed (section 5, row 1). | Retired by PR #1345; D1. |
| 3 | Ticket lifecycle transitions (`plan_pending`, `plan_approved`, `in_progress`, `ready_for_audit`) | None made. `W` excludes the ticket file (A1.3 already does). | Per-task tickets retired; D1. |
| 4 | Operator approval bound to the plan digest (Q08 step 1) | Replaced by the Operator decisions D1 to D4 of section 1. | Mechanism retired; D1. |
| 5 | "Checkpoints and records are committed on a separate records branch from `T` and merged by a human" | This record and the manifest are on the records branch `iis-w0-05-candidate-c-record` cut from `origin/development`, as a PR into `development`. The producer does not merge. Authority for the path: `agent-env/rules/intergrax-core.md`, sections Delivery and Autonomy ("merge by `igx_gov merge`, unasked"; "No ticket or further authorization artifact exists or is needed"), together with D1 ("adapted to the governance in force after PR #1345"). The orchestrator merges only after an independent PASS review of this PR at its head SHA; a review of another head does not count. | Current merge path; D1. |
| 6 | "Operator-authorized `ready_for_audit` transition" (A1.5 step 7, Q08 step 12) | Replaced by: this records PR is merged after the independent review (above), then the canonical `quality_gate` checkpoint (section 7, step 4). Nothing else is replaced: the Operator gates before G6 stay in place, namely the designation of the independent auditor (D4) and the D4 review at G6; the Operator's acceptance of the A8 manifest is done (D8). No `ready_for_audit` transition is performed or claimed. | Ticket states retired (D1); the Operator gates are decisions, not ticket states. |
| 7 | `igx_gov ticket --profile smoke` as the governance smoke | Run as the existing canonical smoke (section 5). | The command still exists. |
| 8 | Independent qualifier | Separate independent-quality-auditor session designated by D4. | D4. |
| 9 | Candidate branch `R`, `C` "pushed, not merged" | Pushed as `iis-w0-05-cand-9c47db868` (run3); no PR; not to be merged. Earlier candidate branches (`iis-w0-05-cand-51fe0edf7`, `iis-w0-05-cand-dd7b0c069`) stay as superseded history. | Unchanged. |
| 10 | Heavy runs (A5 population, ENT-AUDIT-X) | Authorized by D2 (`IGX_OPERATOR_HEAVY_TESTS=1`). The variable was NOT set in this producer's process (a sub-agent command may not set it); the pytest admission guard admitted the A5 run as named node ids, and ENT-AUDIT-X ran through its own CLI. No xdist; at most 3 concurrent pytest processes. | D2. |
| 11 | `uv run python ...` for every command | Long runs (A5 population, ENT-AUDIT-X, EVOL-X) use the venv interpreter `.venv/Scripts/python` directly, after `uv sync --extra dev-ci --extra vector-qdrant --frozen`. | The `igx_gov` smoke runs `uv sync --extra dev-ci --frozen` and `uv run` may re-synchronize; both remove the `qdrant-client` extra (section 10 incident). The venv interpreter keeps the environment unchanged between steps. |
| 12 | Plan rule Q05 and register F-W0B-23: no broad EOL normalization in the batch | Not met by `R..C` (38 of 49 paths CRLF at `R`, LF at `C`). Recorded as an accepted deviation under Operator decision D5 (section 1); no revert, no new normalization PR. | D5. |

## 3. Candidate identity and proofs (plan Amendment 01, A1.3)

| Symbol | Value |
|---|---|
| `T` (`git rev-parse origin/development` after `git fetch origin development`, 2026-12-13, the merge of #1799) | `9c47db868d5dfebb8258bcd5489a39aee5c115f6` (subject: `docs: remove dead anchor from the AHI link in IDEAL_HARNESS_AI_ARCHITECTURE (#1799)`) |
| `P` (pre-adoption reference, parent of `8c6ebf4a4`) | `4aae44a7647a18da740eaa3b8295352294941b85` |
| `R` (parent `T`; every path of `W` set to its content at `P`, removed if absent at `P`) | `24559fc44aa139ff65ffe8c3caf4c9c8eb014503` |
| `C` (parent `R`; every path of `W` set back to its content at `T`) | `d343d34baea7ba323dce3abffc2e012abad29cac` |
| Candidate branch | `iis-w0-05-cand-9c47db868` (pushed to `origin`; not merged; no PR) |
| `W` | the 49 enumerated paths of `PLAN_T-IGX-079-E.md` (lines 295-343), that is the 50-path write set without `governance/tickets/T-IGX-079-E.md` |

Disclosure: `T` was fixed once at the start of run3 and equalled `origin/development` at that moment (`git fetch origin development`). `origin/development` advanced afterwards (`78197ad3d14a...` when the proofs were taken); `T` is still its ancestor. The qualification is bound to `T`, `R` and `C` only. All steps were executed at this `C`; nothing is reused from run1 or run2.

Required proofs (A1.3):

| Proof | Result |
|---|---|
| `C^{tree}` equals `T^{tree}` | PASS (producer result): both `91fc0bcd30410103f59f4eb5fe42cbf83bfcf17f` (raw: Appendix B, `a13_proofs.log`) |
| `git diff --name-only R C` is a subset of `W` | PASS: 49 paths; `comm -23 R..C W` is empty (Appendix B) |
| Each path of `W` missing from that list has a reason | PASS: none missing (`comm -13` empty), all 49 paths of `W` differ between `R` and `C` |
| Paths of `W` that do not exist at `T` | none: all 49 exist at `T` |
| Paths of `W` absent at `P` (removed in `R`, restored in `C`) | 5: the three `INTELLIGENCE_X_*` index and matrices files and the two `w0/` files (`II-W0-05_DOCUMENTATION_ADOPTION_REGISTER.md`, `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md`): new evidence deliverables of the package |
| `T` is an ancestor of `origin/development` | PASS: `git merge-base --is-ancestor T origin/development` exit 0; `9c47db868` (#1799) is `T` itself; `dd7b0c069` (#1767) is an ancestor of `T` (exit 0) |
| `R`, `C` committed without hook bypass | PASS (transcript, Appendix B): the pre-commit hook ran for both commits (`check_docs_domain_pairs: OK (23 domain pairs; 8 feature pairs)`, `[OK] diff-scoped gates passed`); the push of the candidate branch was accepted by the pre-push hook (`[new branch]`; its stage output was not captured beyond the accepted push) |

`git diff --shortstat R C`: 49 files changed, 29783 insertions, 28953 deletions (of which 1428 insertions and 598 deletions remain with `--ignore-cr-at-eol`; see section 6.1).

Adoption history `P..T` restricted to `W`: 47 commits (`git log P..T -- W`, saved as `.tmp/proof/IIS-W0-05/run3/adoption_history_P_T_on_W.txt`, local; the full list is Appendix A). Its newest commit is `9c47db868` (#1799, one-line link fix on a `W` path, merged before this `T`, outside the batch diff `R..C` as a commit but included in the content of `W` at `T`). The history also contains `dd7b0c069` (#1767, LF normalization of six documents) and `9a392f93a` (#1757, the candidate re-verification record).

## 4. Environment

`uv sync --extra dev-ci --extra vector-qdrant --frozen` (exit 0, `uv_sync.log`) in the candidate worktree at `C`; `import qdrant_client` ok after the heavy runs. CPython 3.12.11 (venv). Free RAM at the heavy runs about 10 GB; no xdist; two concurrent pytest-based runs (the A5 population and the ENT-AUDIT-X certifying run, which spawns its own checks); at most 3 pytest processes at any time. The worktree was clean before the runs. Logs: `.tmp/proof/IIS-W0-05/run3/` (local, not committed).

Order of the heavy steps in run3 (the incident of run2, section 10, is avoided): the A5 population (`iis05r3-a5`, started 09:03:33Z, ended 09:19:40Z) and the ENT-AUDIT-X certifying run (`iis05r3-ent`, 09:03:46Z to 09:16:21Z) ran first, both through the venv interpreter (no `uv run`); the governance smoke, whose `uv sync --extra dev-ci --frozen` removes the `qdrant-client` extra, ran only after both had ended. No heavy step was cancelled or discarded.

## 5. Step table (A1.5 steps 1 to 5; producer results; exit codes and counts as observed at `C`, base `R`)

| # | Step | Command (abbreviated) | Exit | Result |
|---|---|---|---|---|
| 1 | Retired validators absent | `ls scripts/governance/plan_digest.py scripts/governance/verify_plan_approval.py scripts/governance/verify_ticket_lifecycle.py` (`retired.log`) | 2 (`ls`) | all three: No such file or directory (retired by PR #1345; adaptation rows 2 and 3) |
| 2 | Q01 authority and scope | `git diff --name-only R C` against `W`; blobs at `R` and `C`; product-path delta; prerequisite, external-plan and predicate checks (`qchecks.sh` section Q01, `q01_q06.log`) | 0 | PASS: 49 paths, all in `W`; 0 outside `W`; 0 under `intergrax/ agents/ applications/ scripts/ tests/`; 0 under `governance/ coordination/ agent-env/`; protected hub blob `c89c4ccb9e25...`, UEA `dc99950e58d7...`, `T-IGX-079-A.md` `a8808cfcdfe6...`, `PLAN_T-IGX-079-E.md` `66e486492e34...` and the Master Roadmap `03ed43dc12f3...` are equal at `R` and `C`. Prerequisites II-W0-02..04: rows `closed` (OD-II-W0-A-CLOSURE-01) in the plan register at `C`; accepted blobs `9a9d58e43d1d...`, `e1724a91fd61...`, `2aee4593fdba...` equal at `R` and `C`. External plan files (`SFX-MASTER-PLAN`, `ASF-SEF-MASTER-PLAN`, `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP`, EQO and ECAP plan and roadmap files) are not in `W` and have equal blobs at `R` and `C`. `AUTONOMOUS_ORGANIZATION_ROADMAP.md` (blob `bb49205e11` to `5341dc36d4`, in `W`): 3 lines, of which two are trailing-whitespace removal and one is the Intelligence status label (from `PROPOSED` / "proposed adoption dependency" to `architecture ratified; consumer adoption pending` / "qualified runtime adoption ... remains pending proper authority; not implemented"); no AO stage, gate or predicate changes. SFX, SEF, ECAP, EQO wording: the same finding as run2 (the blobs of `W` at `T` differ from run2 only by the #1799 line): `ASF_SEF_SEMANTIC_OWNERSHIP_AND_REUSE_MATRIX.md` and `ENTERPRISE_RELIABILITY_LAYER.md` change only the Intelligence status label; `SCENARIO_FACTORY.md` (architecture and plan pair) changes the label and the `GATE-INTELLIGENCE-CONSUME` note (stays `PROPOSED`, now `PROPOSED / DEFERRED_PENDING_AUTHORITY`; pending condition reworded from "pending operator ratification of `SFX-MASTER-PLAN.md`" to "pending amendment of approved `SFX-MASTER-PLAN.md` digest"); no gate, entry condition or stage order is created, removed or reached. The rewording is accepted under D7. Merge status of the II-W0-01..04 records: confirmed merged by the orchestrator (#1711, #1724, #1736, #1743; the earlier II-W0-05 record is #1757), in addition to the `closed` register rows |
| 3 | Q02 chapter 14 coverage | register paths read from the adoption register; existence at `C` (`q01_q06.log`, `q02_note.log`) | 0 | PASS with recorded gaps: 206 repository-root `.md` paths named by the broader pattern (197 by the `docs/` pattern; run2 counted 209 by a looser pattern), 5 absent in both patterns: `TOKEN_OPTIMIZATION.md` (a recorded `baseline-defect` link row of the register) and the four `ABSENT_AT_BASE` maintainer plans `DIAGNOSTICS`, `ENTERPRISE_RELIABILITY_LAYER`, `ENTERPRISE_RUNTIME_INTELLIGENCE`, `RECOVERY_AND_COMPENSATION`; the Master Roadmap holds 70 distinct `II-W*` ids by this run's pattern (69 by run2's) |
| 4 | Q03 links and anchors | scratch script (`linkcheck.py R C W.txt out.json`), `W` files, inline and reference links, `R` against `C` (`q03_links.json`, `q03_links.log`) | 0 | **PASS**: links 2437 (`R`) and 2537 (`C`); broken 40 and 35; 5 fixed; `introduced_C_not_R: 0`. The link on line 848 of `IDEAL_HARNESS_AI_ARCHITECTURE.md` now reads `[§54](../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md)` (no fragment, #1799, D6) and resolves: the target file exists at `C`. Run2's single introduced tuple is gone |
| 5 | Q04 status consistency | `grep -i "not ratified"` and Intelligence PROPOSED/RATIFIED lines over the 49 paths of `W`, executed at `C` (`q01_q06.log`) | 0 | PASS: the single "not ratified" hit is the adoption register quoting the baseline line L42 (`PROPOSED, not ratified`) in a reconcile row, a historical quotation and no current claim; PROPOSED Intelligence lines remain in the two `SCENARIO_FACTORY.md` files (the deferred SFX gate, as intended) and in the register (quotations); 42 files carry `OD-INTELLIGENCE-01` ratified wording with runtime qualification not established; no global PROPOSED to RATIFIED replacement; the UEA label is the deferred finding (blob unchanged) |
| 6 | Q06 trial specification | read and keyword counts of `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md` at `C` (94 lines, `q01_q06.log`) | 0 | PASS: the five families (documentation fixture 3, recovery 4, context continuity 2, governance 5, efficiency 2 mentions); line 7 `no trial execution`, `ENV-QUALIFIED` not declared, W1 NOT_AUTHORIZED; `II-W1-07` named; line 94 forbids an `ENV-QUALIFIED` declaration from specification presence |
| 7 | Q07 documentary commands at `C` | `.venv/Scripts/python scripts/docs/check_docs_domain_pairs.py`; `.venv/Scripts/python scripts/qualification/pdc_x_inventory.py --check`; `.venv/Scripts/python -m pytest tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py` (`q07.sh c_`, `c_q07_*.log`) | 0; 0; 0 | `OK (23 domain pairs; 8 feature pairs)`; `365 items, 0 UNMAPPED, anchors resolved`; 4 passed in 0.48 s |
| 7R | Q07 documentary commands at `R` (A1.5 step 1 runs the validators at both ends) | at `R` (`git switch --detach R`, clean tree), the same three commands (`q07.sh r_`, `r_q07_*.log`); the producer then switched back to the candidate branch | 0; 0; 0 | `OK (23 domain pairs; 8 feature pairs)`; `365 items, 0 UNMAPPED, anchors resolved`; 4 passed in 0.49 s |
| 8 | Q05 whitespace, T-IGX-079-A preservation, README scope, EOL | `git diff --check R C` (`q05_diff_check.log`); blob comparison; README per-commit history; EOL per-commit attribution (`eol_per_commit.log`, Appendix C) | 0 | **`git diff --check R C`: PASS (exit 0, no output).** **T-IGX-079-A findings and historical evidence preservation: PASS**: `governance/tickets/T-IGX-079-A.md` blob `a8808cfc` is equal at `R` and `C`; `R..C` touches no path under `governance/`, `coordination/` or `agent-env/`; the only paths under `qualification/intelligence_x/` are the five new deliverables of the package. **README scope** (recorded, not dispositioned; later edits by other programs, listed for the independent review and G6 per A1.3 (disclosed limits); D5 and D7 do not cover them): three README paths are in `W`. `README.md` changes by 209 lines added and 238 removed in `R..C` (ignoring CR); the package's own README commit `8c6ebf4a4` changes one line (+1/-1: the Intelligence status row from `PROPOSED - NOT RATIFIED` to `Architecture and Master Roadmap ratified (OD-INTELLIGENCE-01) ...`), within the plan scope `STATUS_RECONCILIATION`; the rest comes from nine commits of other programs between `P` and `T` (`2993431a4` AFS-W2-08, `5ec476f47`, `56108c26f`, `58a8dcd31`, `84deb1f2d`, `422612594`, `693f6a7dd`, `3341b39aa`, `755d49a19`: public README redesign). `docs/project/capabilities/README.md` (4 lines ignoring CR) holds the Intelligence and SFX source-of-truth rows and one workflow line of other programs besides the package's status row; `docs/project/maintainers/qualification/README.md` (1 line) is the package's status row. **EOL preservation: NOT MET - Operator disposition D5 (accepted deviation).** `R..C` carries a line-ending conversion: 38 of the 49 `W` paths are CRLF at `R` (28665 CR lines in total, the pre-adoption state `P`) and LF at `C`; raw 29783 insertions and 28953 deletions against 1428 and 598 with `--ignore-cr-at-eol`, so 28355 insertions and 28355 deletions are line-ending changes (run2 counted 28356, one more line, before #1799). Attribution per commit over `P..T` restricted to `W` (47 commits, Appendix C): `564ae9b72` ("Phase A recovery: whitespace-normalize write-set") converted 38 `W` paths from CRLF to LF (28665 CR lines removed); `cd6ee42f7` ("retire mandates and per-task tickets") re-introduced CRLF in `DOCUMENTATION_MAP.md` (0 to 184 CR lines); `e568efca3` (#1686) added 2 CR lines to each of five architecture documents (`CONTEXT_ENGINEERING`, `ORCHESTRATION`, `PLATFORM_FOUNDATION`, `REASONING_AND_COGNITION`, `SKILLS`; the "Tenant and security" paragraph); `dd7b0c069` (#1767) converted the whole `W` file `DOCUMENTATION_MAP.md` (184 CR lines) and those five documents (2 CR lines each) to LF, 194 CR lines in six paths; #1799 changes no line ending. `eol_commits.sh` measures drops only (CR count lower after the commit); the rises were taken from a separate pass over the same range (`eol_rises.log`): exactly `cd6ee42f7` (+184 in `DOCUMENTATION_MAP.md`) and `e568efca3` (+2 in each of the five documents). No other commit in `P..T` on `W` raises or drops a CR count. F-W0B-23 ("No mass EOL conversion in this corrective batch") compares only the later commits and does not cover `564ae9b72`. D5 accepts the conversion as recorded; this is a deviation from F-W0B-23 and Q05, not a PASS |
| 9 | EVOL-X without `--baseline` | `.venv/Scripts/python scripts/qualification/evol_x_change_workflow.py --base-sha R --head-sha C --out-dir .tmp/proof/IIS-W0-05/run3/evol-x` (`evolx.log`) | 2 | diagnostic: A1 PASS (49 paths); A2 PASS; A3 PASS (`PARTIAL`, affected 49); A4 SKIPPED (see below); A5 PASS (`CONSERVATIVE_FULL`, selected 356); A6 PASS; A7 PASS (digest `f2758c9376cd238ef77f65310da642bb2b0ae120cc2556dba05eed16b57b13a6`); A8 FAIL `no accepted baseline manifest supplied` (expected) |
| 10 | A5 selected population | `.venv/Scripts/python -m pytest @a5_args.txt -q --junitxml=a5_junit.xml` (the 356 node ids of `A5_selection.json`, plain ids) via `igx_bounded` (`iis05r3-a5`) | 0 | PASS (zero failures): 356 passed in 865.48 s (task time 967 s); junit: tests 356, failures 0, errors 0, skipped 0; includes `test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` (TEN-FINAL) PASS at `C` |
| 11 | ENT-AUDIT-X dry run | `.venv/Scripts/python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --dry-run --output-dir .tmp/proof/IIS-W0-05/run3/ent-audit-dry` (`ent_dry.log`) | 2 | selection evidence only (not a PASS): `INCOMPLETE`, planned 31, executed 0, skipped 31 (the dry run is non-certifying); Git SHA `C` |
| 12 | ENT-AUDIT-X certifying run | `.venv/Scripts/python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --output-dir .tmp/proof/IIS-W0-05/run3/ent-audit` via `igx_bounded` (`iis05r3-ent`) | 0 | PASS, 755 s: `certifying_run=True`, status PASS, executed 31 of 31, skipped 0, failed 0; coverage label PARTIAL; ENT-A-PRD-01 exit 0 (`application production gates: OK`, 235 s); TEN-IDENTITY exit 0 (1 passed); ENT-A-DOC-01 exit 0; VBN-INVENTORY-DRIFT exit 0; `current_sha` `C` |
| 13 | Governance smoke | `uv run python -m scripts.governance.igx_gov ticket --profile smoke --no-reuse` (log `smoke_no_reuse.log`; run after rows 10 and 12 had ended) | 0 | PASS, executed at `C`: `[evidence] smoke pytest: ran (reuse disabled (--no-reuse))`; `ci-smoke` PASS, 1914 passed, 45 deselected, 1 warning in 346.49 s, job 361.5 s. No row relies on reused evidence |

A4 SKIPPED evidence: `R..C` changes 49 paths, all `.md` (documentation; `a4_extensions.log`: 49 `md`); no contract path, schema, API or code file is in the range, and no `compat` verdicts were supplied; the workflow reports `no contract changes supplied`.

A6 (EVOL-X, row 9): PASS on `R..C`. Disclosure (Amendment 01, A1.4): in `assess_isolation` an escape requires a changed application path and `W` contains documentation only, so the isolation part cannot fail on this range. A6 PASS is therefore **not isolation evidence** for the package; its extension-safety assessment still applies. No `--declared-shared`, no `--authorize-surface`, no waiver.

TEN-FINAL (`test_tx_final_head_q01_final_ready_for_audit`, in the A5 population) passed at `C` in row 10; ENT-A-PRD-01 and TEN-IDENTITY passed at `C` in row 12.

### 5.1 Q01 to Q06 provenance

The repository has no validator for Q01 to Q06; rows 2 to 6 and 8 are scripted comparisons and greps made by the producer (`qchecks.sh`, its output `q01_q06.log`, `q03_links.json`, `eol_per_commit.log`, local; the script and logs are not committed). They are not a documentary review (section 8). All rows were executed at this `C`; no evidence is reused across SHAs or runs.

## 6. EVOL-X manifest for `C` (produced NOT_ACCEPTED; accepted by D8, section 6.2)

| Field | Value |
|---|---|
| Status | The file `..._NOT_ACCEPTED.json` is kept unchanged as historical evidence of the proposal. When produced it was not accepted, not materialized and never passed to `--baseline`. D3 was an instruction to prepare it and D5 to D7 do not accept it. It was accepted by the competent Operator under D8 and materialized as the ACCEPTED file (section 6.2). |
| Path | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_NOT_ACCEPTED.json` (the file name is unchanged; the run2 manifest at this path is replaced) |
| Schema | `evol_baseline_manifest.v1` (`AcceptedBaselineManifest`, `testing_support/change_safety/contracts/verdicts.py`) |
| Bound candidate | `accepted_at_sha` = `d343d34baea7ba323dce3abffc2e012abad29cac` (`C`) |
| Digest (SHA-256 of the blob bytes) | `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369`. It covers the LF blob bytes (1117 bytes, no CR, one trailing newline) as committed in this PR. Recompute: `git cat-file blob <records-head>:docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_NOT_ACCEPTED.json \| sha256sum`, or `sha256sum` of the checked-out file (equal, `manifest_recompute.log`) |
| Git blob id of the file | `aa5b605d7ba6d94b2778a4bbd752f3cd9b0a77d3` (`git rev-parse <records-head>:<path>`; `git hash-object <path>` gives the same id) |
| Mechanism | `build_closed_world_inventory(source_commit_sha=C)`, `compute_actual_digests`, `build_baseline_manifest` (the functions used by `evol_x_change_workflow.py`; script `make_manifest.py`); not the `--write-baseline` option. The file is the JSON of the manifest object, written with LF line endings and one trailing newline. Two generations gave the same bytes. |
| T1 to T9 | `graph_digest` `505b0923134a5d51ba30ce25be4ff44e47200c7023f695be2e3fe7ddaddc3374` and `inventory_digest` `155f1ea6c78fbd16de9efff1aac5fcb02782d297f3ba8ad98ea212fcc77005e5` (both equal to the A3 and A5 outputs of the row 9 run); `ruleset_version` `ruleset.v1`; `extractor_digest` `bca317124b0a158f7b3339558ddd95e82bbc90d3ab6cb1a8a63fe8e924f3648c`; `selection_policy_digest` `a643ca567d5214278634d64ee2acd7de238ddb46ad5a2412c8da98fc3cdb6e87`; `vl3_manifest_digest` `9dc275e75c609f52d292498c8955fa89f1102ce6e0b7f5d6caffb076413f103d`; `owner_rules_digest` `4075f2d67385fb63baae11df08972b7bd145debdbb863b1b961a2054b7763734`; `exclusion_register_digest` `95fbd94bc239e9e6c61d016970db4c92f569074db88c957aa48855ffdf06e9cd`; `frozen_core_registry_digest` `dbbf88628ac91929a988b956aabbfb0cd8be411f99b546b451c007282189017b` |
| Scope | Qualification of the exact candidate `C` only. Not authority to replace any global EVOL-X baseline; no global baseline is promoted. A self-comparison of this manifest is not evidence of qualification (Amendment 01, Phase B). |

Differences against the superseded run2 manifest (candidate `4c411534c340`, digest `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db`): only `accepted_at_sha`, `graph_digest` and `inventory_digest` changed (the three T1 to T9 values that depend on the tree; the other digests are equal). The run2 manifest and the run1 manifest (`578bd8ec...`) are replaced in this PR (one manifest file only) and are not to be accepted.

Both manifest files are committed in this records PR as data only; nothing in the repository reads them.

### 6.1 Q05 history and the EOL finding

The first attempt (section 9) failed `git diff --check` with 16 carriage-return findings in six paths of its `T`; they were removed by the LF-normalization PR #1767 (merge `dd7b0c069`), a separate ordinary PR on `development` that precedes this `T`. At this `C`, `git diff --check R C` exits 0 (row 8). The producer did not weaken the check.

Row 8 records the line-ending finding the producer neither created nor fixed: `R..C` carries a CRLF to LF conversion of 38 paths (28355 lines each way), because `R` reproduces the pre-adoption (CRLF) state `P` and the adoption chain converted it (commit `564ae9b72`, plus #1767 for `DOCUMENTATION_MAP.md` and five documents). The plan rule "no broad EOL normalization" is not met by the batch as constructed. It does not affect `git diff --check` or `C^{tree} = T^{tree}`. Disposition: Operator decision D5 accepts the LF conversion as it stands and records the deviation from F-W0B-23 and Q05 (LF is the repository norm, `.gitattributes` has no rule for `*.md`, no revert). With D5 (no revert) the manifest at `C` stands; a revert would have required a new `C` and a new manifest. The status of Q05 is therefore "NOT MET - accepted deviation (D5)", not PASS.

### 6.2 Acceptance, materialization and EVOL-X with the accepted baseline (Phase B steps 5 to 8; producer results)

| Phase B step | Result |
|---|---|
| 4. Independent review before acceptance | Before D8 the manifest was reviewed only by independent advisory `igx-reviewer` runs (agent `ab41a99ff843b7ba4`, a read-only role separate from the producer): three FAILs, each fixed, then a confirming PASS at head `0100743184fb3a637f57209345618de79e64e6fe` (one LOW). That LOW was fixed at `5c8af0274d5b2badcdb457a9a1bcf3765fc69fad`, a one-sentence change confirmed by the orchestrator with the manifest blob unchanged. **No D4 independent-quality-auditor session has reviewed the manifest**; the D4 review moves to G6. D8 was given after the independent advisory review, and those reviews are not the D4 role. |
| 5. Acceptance by the competent Operator | D8 (section 1): "I accept the manifest", bound to SHA-256 `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369` and `C` = `d343d34baea7ba323dce3abffc2e012abad29cac`. |
| 6. Materialization after the authority is recorded | File `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_ACCEPTED.json` added next to the NOT_ACCEPTED file. **The ACCEPTED file equals the NOT_ACCEPTED file byte for byte** (`cmp` identical; SHA-256 `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369`, git blob `aa5b605d7ba6d94b2778a4bbd752f3cd9b0a77d3` for both). It was copied, not regenerated, and `--write-baseline` was not used. Its authority is D8 only. It is not placed in any global EVOL-X baseline location and no global baseline is promoted. The NOT_ACCEPTED file stays as historical evidence. |
| 7. Re-execution against the same immutable candidate | Before the run the SHA-256 of the `--baseline` file was computed: `06045d12a9ce46a1f3e885b7e8e54165040bfe9c83950fe4f75c183962bc2369` (equal to D8; `accepted_baseline_sha.log`). `uv sync --extra dev-ci --extra vector-qdrant --frozen` first (exit 0); worktree HEAD = `C` = `d343d34baea7ba323dce3abffc2e012abad29cac`, clean. Command: `.venv/Scripts/python scripts/qualification/evol_x_change_workflow.py --base-sha 24559fc44aa139ff65ffe8c3caf4c9c8eb014503 --head-sha d343d34baea7ba323dce3abffc2e012abad29cac --baseline D:/Projekty/_wt/intergrax/iis05-rec/docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_ACCEPTED.json --out-dir .tmp/proof/IIS-W0-05/run3/evol-x-accepted` (venv interpreter per adaptation row 11; the argv and the `--baseline` path come from the producer's transcript, not from a log, because the log keeps only the output and the exit code; `--base-sha` is `R`, as in the run3 diagnostic run). **Exit code 0.** |
| 8. Actual A8 PASS and all other mandatory stages satisfied | **A8 PASS** (`fresh`). Stage table: A1 intake PASS (49 changed paths); A2 inventory_gates PASS (`CW-01..04,06 ok`); A3 impact PASS (`PARTIAL`, affected 49); A4 compat SKIPPED (`no contract changes supplied`; evidence: all 49 paths are `.md`, section 5); A5 selection PASS (`CONSERVATIVE_FULL`, selected 356); A6 safety PASS (`ok`; the A1.4 isolation disclosure of section 5 applies); A7 dossier PASS (digest `ed29cf45bec86933b1d5a0ae3ae9e1185cb3ccf21cdb3dcff57a23fd4ff1a1df`, which differs from the diagnostic run's `f2758c93...`); A8 freshness PASS. |

EVOL-X verdict at `C` (producer result): with the Operator-accepted candidate-scoped baseline the workflow exits 0, A8 PASS, A1 to A3 and A5 to A8 PASS, A4 SKIPPED with evidence. This is the EVOL-X PASS of the A8 freshness requirement at this `C` only; it is not a G6 verdict, not a global baseline and not transferable to another SHA. The A5 population (356 of 356) and ENT-AUDIT-X (31 of 31) results of section 5 are unchanged and were executed at the same `C`.

## 7. Remaining steps (not done here, none claimed)

Done here: Phase B steps 5 to 8 (section 6.2). Order of the rest per Amendment 01 A1.5, adapted per section 2:

0a. **Closed.** The open items routed here by the second review are dispositioned by the Operator: Q05 EOL preservation (D5, accepted deviation), Q03 (D6, fixed by #1799 and PASS in run3, row 4), the Q01 judgements on the reworded status labels and pending conditions (D7). One point stays as stated and is not decided by D5 to D7: the README delta of `R..C` is wider than the package's own edit because `W` at `T` carries other programs' commits (row 8): recorded, not dispositioned; later edits by other programs, listed for the independent review and G6 per A1.3 (disclosed limits). The merge status of the II-W0-01..04 records is confirmed (#1711, #1724, #1736, #1743; #1757 for II-W0-05; row 2). Any remediation of `W` means a new `C` and a new manifest; the manifest of section 6 is bound to this `C` only.
1. Independent review of this PR at its head SHA: a PASS at the head that is merged is the condition for the orchestrator to merge it (adaptation row 5). The Operator's acceptance of the A8 manifest is done (D8) and is no longer open. Only the D4 independent-quality-auditor review (at G6, item 4) and the designation of the auditor stay open as Operator gates.
2. Canonical `quality_gate` checkpoint (Q08 step 10), independent pre-publication review, push, remote SHA verification (replaces the retired `ready_for_audit` transition).
3. Merge of this records PR into `development` by the orchestrator after the independent PASS (never by the producer).
4. Formal independent G6 in a separate session per D4. Not performed or claimed here.
5. Operator closure, final register reconciliation (`docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`, II-W0-05 row and formal G6 `NOT_REACHED` unchanged until then), roadmap record, and only then II-W0-06 eligibility.

## 8. Limitations

- Every PASS in this record is a producer result. There is no G6 verdict. The only acceptance is D8 (the manifest, bound to its digest and `C`); the advisory reviews of section 6.2 row 4 are not the D4 review.
- `R` is a constructed commit; the content of `W` at `T` includes later edits by other programs (section 3). A6 PASS is not isolation evidence for the package (Amendment 01, A1.4: `W` contains documentation only, so the isolation part cannot fail on this range); it says nothing about drift outside `W`.
- The EVOL-X run without `--baseline` is diagnostic. Its exit code 2 (A8 FAIL, `no accepted baseline manifest supplied`) is the expected result and not an EVOL-X PASS.
- Q01 to Q06 have no repository validator. Their producer checks (section 5) are scripted comparisons and greps (the link checker is a scratch script, not a repository tool; its anchor slug rule approximates GitHub's). They are not a documentary review. The reference-link check compares broken-link tuples between `R` and `C`.
- Q05 EOL preservation is NOT MET and accepted as a deviation by D5; it is not a PASS and the plan rule is not restated.
- The ENT-AUDIT-X certifying run reports `coverage_label` PARTIAL and `Path B: FRZ-PRD live qualification dimension remains OPEN`; a pass at one SHA does not transfer.
- The dry run of ENT-AUDIT-X selected all 31 checks for `--since-sha R` (the whole documentation package changed); no check was deferred.
- The A5 population of this run has 356 nodes (selection status `CONSERVATIVE_FULL`); the earlier re-verification record cites 354 for a different candidate.
- The Master Roadmap (D2 blob) differs from its pinned blob (T-IGX-079-G, authorized; see `II-W0-05_CANDIDATE_REVERIFICATION.md` section 2.1) and `T-IGX-079-A` is untouched; both are unchanged by `R..C` because neither is in `W`.
- Environment: Windows, CPython 3.12.11 via `uv`, `uv sync --extra dev-ci --extra vector-qdrant --frozen` in the candidate worktree. `IGX_OPERATOR_HEAVY_TESTS` was not set in the producer's process (adaptation row 10). No xdist.
- The qualification covers the tree `91fc0bcd30410103f59f4eb5fe42cbf83bfcf17f` (`T`). Later `development` commits are not covered.
- Local proof logs are under `.tmp/proof/IIS-W0-05/run3/` of the candidate worktree and are not committed; this record carries their results (Appendices A to C).

## 9. Superseded attempt run1

| Item | Value |
|---|---|
| `T` | `51fe0edf7e7f58e7ad86f036d8b2c7167351a9c3` (`ECS-S2-01-GATE-R1 ... (#1754)`) |
| `R` | `051d9f823b99234e2c031a2d74bb4ce2a1586106` |
| `C` | `5335544372b4d03fdda7e2b5b2a5bb29e7fff97a` (tree `7f4f766f0b02dd7e6e501e44893f11d43984f0ef`, equal to its `T`) |
| Branch | `iis-w0-05-cand-51fe0edf7` (pushed, never merged, no PR; historical, not to be used) |
| Results | A1.3 proofs PASS; Q01 to Q04, Q06 and the Q07 commands PASS; EVOL-X diagnostic A1 to A7 PASS, A8 FAIL as expected; A5 356 of 356; ENT-AUDIT-X dry run exit 2, certifying run 31 of 31 PASS; smoke PASS (1914 passed); **Q05 `git diff --check R C` FAIL (exit 2)** |
| Cause of the Q05 failure | 16 carriage-return findings in 6 paths of that `T`: two lines each in `CONTEXT_ENGINEERING.md`, `ORCHESTRATION.md`, `PLATFORM_FOUNDATION.md`, `REASONING_AND_COGNITION.md`, `SKILLS.md` (the "Tenant and security" paragraph of `e568efca3`, #1686), and six lines in `DOCUMENTATION_MAP.md`, which was entirely CRLF |
| Fix | PR #1767 (merge `dd7b0c0695badb774055120dab71f55e3d2e7e91`): the CRs of the six files removed (`git diff --ignore-cr-at-eol` empty). No record pins those blobs as a current binding |
| Manifest | the run1 manifest (digest `578bd8ec096e36eccecfaa6f0091b7523723ba8b7b22d3af488bdf51f5cf28f1`, bound to the run1 `C`) is replaced in this PR by the manifest of section 6 and must not be accepted |


Run1 evidence is not reused in this record; run2 and run3 reran every step at their own `C`.

## 10. Superseded attempt run2 (`T` = `dd7b0c069`)

| Item | Value |
|---|---|
| `T` | `dd7b0c0695badb774055120dab71f55e3d2e7e91` (`docs: normalize line endings to LF in six documents (#1767)`) |
| `R` | `59e6eec5e20ea85188043486cc6705eee4af247a` |
| `C` | `4c411534c34026c421952edd46018343e627ba61` (tree `7f359896fb496b71690e6f2dbb63d80971bceb4c`, equal to its `T`) |
| Branch | `iis-w0-05-cand-dd7b0c069` (pushed, never merged, no PR; historical, not to be used) |
| Status | **Superseded** by run3 |
| Cause of the supersession | The second independent review found one open Q03 finding in run2: `R..C` changed the link on line 848 of `IDEAL_HARNESS_AI_ARCHITECTURE.md` from a wrong relative path to `../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md#54-...`, whose anchor does not exist (1 introduced tuple), and recorded the EOL conversion (Q05) and Q01 judgements as open. The Operator decided D5 to D7; the Q03 fix was merged as #1799, which changes `T`, so the candidate, every result and the manifest had to be rebuilt at a new `C` (any remediation of `W` means a new `C` and a new manifest) |
| Results (producer, all at its `C`) | A1.3 proofs PASS; Q01, Q02, Q04, Q06, Q07 (also at `R`) PASS; **Q03 one introduced tuple (OPEN)**; Q05 `diff --check` PASS, EOL preservation NOT MET; EVOL-X diagnostic A1 to A7 PASS, A8 FAIL as expected (A7 digest `68bc3e3c1ce5...`); A5 356 of 356; ENT-AUDIT-X dry run exit 2, certifying run 31 of 31 PASS; smoke PASS (1914 passed) |
| Manifest | digest `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db` (bound to the run2 `C`); replaced in this PR by the manifest of section 6; must not be accepted |
| Environment incident | The smoke job's `uv sync --extra dev-ci --frozen` removed the `qdrant-client` extra while the first A5 and ENT-AUDIT-X runs were using the shared venv (07:03 to 07:12 UTC, 2026-12-13): ENT-AUDIT-X ended BLOCKED on ENT-A-PRD-01 (`Qdrant integration requires qdrant-client`, 07:10:56Z) and the A5 population was cancelled at 221 of 356 tests (62 percent, 07:12:47Z) with no failure seen. Both were discarded as evidence and rerun with the venv interpreter after a re-sync (A5 07:13:11Z to 07:33:10Z, ENT-AUDIT-X 07:13:21Z to 07:27:36Z, both exit 0). Run3 avoids it by running the smoke after the heavy steps (section 4) |

Run2 evidence is not reused in this record.

## Appendix A. Adoption history P..T restricted to W (47 commits)

```text
8c6ebf4a4 2026-11-28 Reconcile W0-B main architecture documentation adoption (II-W0-05).
564ae9b72 2026-11-28 Phase A recovery: whitespace-normalize write-set and expand D4 register.
6ab4a51f2 2026-11-28 Consolidate II-W0-05 documentary correction for scoped review.
8d1038128 2026-11-28 Recover II-W0-05 D2/D4/D5 documentary blobs from frozen candidate.
4c9dcbc31 2026-11-30 Materialize Intelligence W0-B baseline proposal and reconcile execution status
6ae8b58b6 2026-11-30 Correct Intelligence W0-B documentary acceptance defects
2f3a84802 2026-12-04 Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05)
755d49a19 2026-12-06 docs(dxa): DXA-03 public README redesign (T-IGX-159-A)
3341b39aa 2026-12-06 docs(dxa): address DXA-03 review findings (T-IGX-159-A)
693f6a7dd 2026-12-06 docs: DXA-04 visual experience for the public README
422612594 2026-12-06 fix(docs): restore original README before DXA redesign
3e090d135 2026-12-07 docs(devos): describe the delivery system as agent operating and delivery layers
4c85557f3 2026-12-07 fix(events): spine budget 59 and scenario runtime build inputs (T-IGX-188-A) (#1026)
2562ca78c 2026-12-07 docs(intelligence-x): consolidate the canonical product roadmap (T-IGX-208-A) (#1048)
da953936a 2026-12-07 fix(enterprise): narrow the Ollama admin surface, check every restore evidence name, correct stale docs (#1053)
fc245b35c 2026-12-07 governance: migrate INTELLIGENCE-X tickets to M-005 and reconcile register (T-IGX-240-A) (#1068)
be5f4150b 2026-12-07 docs(sfx): candidate canonical Scenario Factory product roadmap (T-IGX-225-A) (#1057)
152fbb8be 2026-12-07 docs(sfx): accept Scenario Factory roadmap and cut over single source of truth (T-IGX-225-A) (#1082)
84deb1f2d 2026-12-07 docs: publish the R3 README and reconcile the public docs contract (T-IGX-234-A) (#1072)
52b16132f 2026-12-07 fix: EC-06 strict post-run governance can allow and block end to end (#1106)
9c7b56a63 2026-12-07 fix(governance): refuse a strict post-run accept follow-on before any provider call (T-IGX-281-A) (#1128)
33f1e0ea3 2026-12-08 docs: re-check EC-09 owner blockers and align Autonomous Work maturity (M-003 EC-09) (#1211)
d8a502174 2026-12-08 fix: give policy gate audits their own event type (M-002) (#1284)
58a8dcd31 2026-12-08 docs: mission-first public README with honest scenario maturity
56108c26f 2026-12-08 docs: apply independent review corrections to public README and proof docs
25bd4f6ad 2026-12-08 Merge pull request #1289 from jakbuczarnecki/docs/public-docs-business-value
5ec476f47 2026-12-08 docs: final publication corrections for public README and AI Incident status (#1299)
2c372ddcf 2026-12-08 fix: bind a durable decision-finalization store in strict hosts (M-002, NT-ROW-151) (#1304)
cd6ee42f7 2026-12-09 refactor(governance): retire mandates and per-task tickets for one global execution policy (#1345)
48155c999 2026-12-10 Add the canonical delivery-specifications directory and execution rule (#1384)
699673c62 2026-12-10 Mark remaining default-queue lines as reference to the delivery specifications (#1387)
e67a3eab2 2026-12-10 Make delivery specifications the only scope source in the remaining instructions (#1389)
ffe69d00e 2026-12-10 docs: point architecture documents at existing code paths (AFS-D1) (#1398)
488b5a112 2026-12-10 test: require cited code paths in four architecture documents to exist (AFS-D2) (#1400)
26d2e1020 2026-12-10 test: require cited code paths in skills and memory architecture documents (AFS-D3) (#1402)
9d08f4d73 2026-12-10 docs: fix broken relative links in two architecture documents (AFS) (#1405)
e01fa8458 2026-12-10 docs: close residual broken links and stale code paths in architecture docs (AFS-W2-02) (#1435)
3f483b7f7 2026-12-11 ECS-S3-09: remediate the 48 dispositions rejected by the independent verification (#1577)
ff9a472b3 2026-12-11 docs: close AFS-W2-02 documentation drift against the current code (#1604)
b37db1abf 2026-12-12 AFS-W2-03: correct stale documentation behind open debt-register rows (#1671)
b52de7ba5 2026-12-12 ECS-S3-09: close the rejected and unverified W4 accounting rows (#1661)
e568efca3 2026-12-12 ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686)
2993431a4 2026-12-12 AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings (#1688)
9a392f93a 2026-12-13 IIS-W0-05: candidate re-verification record at the current baseline (#1757)
dd7b0c069 2026-12-13 docs: normalize line endings to LF in six documents (#1767)
ae2ce3a50 2026-12-13 AHS-W0-01-CORR: accepted corrections F-1, F-3, F-4 and C-1..C-8 (#1773)
9c47db868 2026-12-13 docs: remove dead anchor from the AHI link in IDEAL_HARNESS_AI_ARCHITECTURE (#1799)
```

## Appendix B. Raw A1.3 proofs (`a13_proofs.log`)

```text
T=9c47db868d5dfebb8258bcd5489a39aee5c115f6
R=24559fc44aa139ff65ffe8c3caf4c9c8eb014503
C=d343d34baea7ba323dce3abffc2e012abad29cac
P=4aae44a7647a18da740eaa3b8295352294941b85
C^{tree}=91fc0bcd30410103f59f4eb5fe42cbf83bfcf17f
T^{tree}=91fc0bcd30410103f59f4eb5fe42cbf83bfcf17f
merge-base --is-ancestor T origin/development exit=0
PR1799 merge ancestor of T exit=0
1767 ancestor exit=0
origin/development=78197ad3d14ad013e65c6a6f536440f5bc3f46b2
R..C paths: 49
comm -23 RC W (outside W):
comm -13 RC W (W missing from diff):
W paths absent at T:
W paths absent at P:
docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_ACCEPTANCE_MATRIX.md
docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_INDEX.md
docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_OWNERSHIP_MATRIX.md
docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_DOCUMENTATION_ADOPTION_REGISTER.md
docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md
parents: R^=9c47db868d5dfebb8258bcd5489a39aee5c115f6 C^=24559fc44aa139ff65ffe8c3caf4c9c8eb014503
hook output at R and C commit: check_docs_domain_pairs OK (23 domain pairs; 8 feature pairs), diff-scoped gates passed (transcript; no bypass)
```

## Appendix C. EOL attribution per commit over P..T restricted to W (`eol_per_commit.log`)

Columns: commit, subject, W paths changed, W paths whose CR count dropped in that commit, CR lines removed. Only rows with a non-zero last column change line endings (`564ae9b72` and `dd7b0c069`); `cd6ee42f7` (#1345, +184 CR lines in `DOCUMENTATION_MAP.md`) and `e568efca3` (#1686, +2 CR lines in each of five documents) raised CR counts; the script measures drops only, so rises are not shown (they are in `eol_rises.log`, local). `9c47db868` (#1799) is listed and changes no line ending.

```text
commit | subject | W paths changed | W paths whose CR count dropped (CRLF->LF) in that commit | CR lines removed
8c6ebf4a4 | Reconcile W0-B main architecture documentation adoption (II-W0-05). | 49 | 0 | 0
564ae9b72 | Phase A recovery: whitespace-normalize write-set and expand D4 registe | 41 | 38 | 28665
6ab4a51f2 | Consolidate II-W0-05 documentary correction for scoped review. | 8 | 0 | 0
8d1038128 | Recover II-W0-05 D2/D4/D5 documentary blobs from frozen candidate. | 3 | 0 | 0
4c9dcbc31 | Materialize Intelligence W0-B baseline proposal and reconcile executio | 1 | 0 | 0
6ae8b58b6 | Correct Intelligence W0-B documentary acceptance defects | 3 | 0 | 0
2f3a84802 | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | 1 | 0 | 0
755d49a19 | docs(dxa): DXA-03 public README redesign (T-IGX-159-A) | 2 | 0 | 0
3341b39aa | docs(dxa): address DXA-03 review findings (T-IGX-159-A) | 1 | 0 | 0
693f6a7dd | docs: DXA-04 visual experience for the public README | 1 | 0 | 0
422612594 | fix(docs): restore original README before DXA redesign | 1 | 0 | 0
3e090d135 | docs(devos): describe the delivery system as agent operating and deliv | 1 | 0 | 0
4c85557f3 | fix(events): spine budget 59 and scenario runtime build inputs (T-IGX- | 1 | 0 | 0
2562ca78c | docs(intelligence-x): consolidate the canonical product roadmap (T-IGX | 2 | 0 | 0
da953936a | fix(enterprise): narrow the Ollama admin surface, check every restore  | 2 | 0 | 0
fc245b35c | governance: migrate INTELLIGENCE-X tickets to M-005 and reconcile regi | 1 | 0 | 0
be5f4150b | docs(sfx): candidate canonical Scenario Factory product roadmap (T-IGX | 2 | 0 | 0
152fbb8be | docs(sfx): accept Scenario Factory roadmap and cut over single source  | 3 | 0 | 0
84deb1f2d | docs: publish the R3 README and reconcile the public docs contract (T- | 3 | 0 | 0
52b16132f | fix: EC-06 strict post-run governance can allow and block end to end ( | 1 | 0 | 0
9c7b56a63 | fix(governance): refuse a strict post-run accept follow-on before any  | 1 | 0 | 0
33f1e0ea3 | docs: re-check EC-09 owner blockers and align Autonomous Work maturity | 1 | 0 | 0
d8a502174 | fix: give policy gate audits their own event type (M-002) (#1284) | 1 | 0 | 0
58a8dcd31 | docs: mission-first public README with honest scenario maturity | 2 | 0 | 0
56108c26f | docs: apply independent review corrections to public README and proof  | 1 | 0 | 0
25bd4f6ad | Merge pull request #1289 from jakbuczarnecki/docs/public-docs-business | 0 | 0 | 0
5ec476f47 | docs: final publication corrections for public README and AI Incident  | 1 | 0 | 0
2c372ddcf | fix: bind a durable decision-finalization store in strict hosts (M-002 | 1 | 0 | 0
cd6ee42f7 | refactor(governance): retire mandates and per-task tickets for one glo | 1 | 0 | 0
48155c999 | Add the canonical delivery-specifications directory and execution rule | 1 | 0 | 0
699673c62 | Mark remaining default-queue lines as reference to the delivery specif | 1 | 0 | 0
e67a3eab2 | Make delivery specifications the only scope source in the remaining in | 2 | 0 | 0
ffe69d00e | docs: point architecture documents at existing code paths (AFS-D1) (#1 | 3 | 0 | 0
488b5a112 | test: require cited code paths in four architecture documents to exist | 2 | 0 | 0
26d2e1020 | test: require cited code paths in skills and memory architecture docum | 1 | 0 | 0
9d08f4d73 | docs: fix broken relative links in two architecture documents (AFS) (# | 2 | 0 | 0
e01fa8458 | docs: close residual broken links and stale code paths in architecture | 3 | 0 | 0
3f483b7f7 | ECS-S3-09: remediate the 48 dispositions rejected by the independent v | 2 | 0 | 0
ff9a472b3 | docs: close AFS-W2-02 documentation drift against the current code (#1 | 2 | 0 | 0
b37db1abf | AFS-W2-03: correct stale documentation behind open debt-register rows  | 2 | 0 | 0
b52de7ba5 | ECS-S3-09: close the rejected and unverified W4 accounting rows (#1661 | 1 | 0 | 0
e568efca3 | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686 | 5 | 0 | 0
2993431a4 | AFS-W2-08: docs contract tests, README detail page, LKW proof path and | 5 | 0 | 0
9a392f93a | IIS-W0-05: candidate re-verification record at the current baseline (# | 1 | 0 | 0
dd7b0c069 | docs: normalize line endings to LF in six documents (#1767) | 6 | 6 | 194
ae2ce3a50 | AHS-W0-01-CORR: accepted corrections F-1, F-3, F-4 and C-1..C-8 (#1773 | 1 | 0 | 0
9c47db868 | docs: remove dead anchor from the AHI link in IDEAL_HARNESS_AI_ARCHITE | 1 | 0 | 0
```
