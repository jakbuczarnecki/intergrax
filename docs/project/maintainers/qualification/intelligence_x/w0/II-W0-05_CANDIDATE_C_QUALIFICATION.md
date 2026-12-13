# II-W0-05 candidate C qualification record (IIS-W0-05, A1.5 steps 1 to 6 up to a NOT_ACCEPTED manifest)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-05, "Main architecture documentation"). Procedure: `governance/tickets/plans/PLAN_T-IGX-079-E.md`, Amendment 01 (A1.1 to A1.5) with Q01 to Q07 and Phase A/B, adapted per section 2. Current state before this record: `II-W0-05_CANDIDATE_REVERIFICATION.md` (PR #1757, merge `9a392f93a`), whose Operator decisions 1 to 8 this record answers in part.

This record documents the producer run of the candidate qualification at the constructed candidate `C` and stops at a NOT_ACCEPTED manifest. Every PASS below is a **producer result**, not an independent review. It makes no G6 claim, no acceptance claim, no materialization and no A8 PASS claim. It changes no register status, closure, gate, baseline or qualification status (all Operator-reserved).

Summary (producer results, run2 at the second candidate `C`): `T`, `R`, `C` built and proven (section 3). Producer results by check: Q01 PASS for the scope executed, with the items listed in section 5 row 2 as not executed or assessed there; Q02 PASS with recorded gaps; **Q03 OPEN** (one link changed by `R..C` points at an anchor that does not exist, row 4); Q04 and Q06 PASS; **Q05: `git diff --check` PASS; EOL preservation NOT MET (open); README scope: the package's own README edit is one status line inside scope, the rest of the `R..C` README delta comes from other programs' commits (row 8)**; Q07 documentary commands PASS at `R` and at `C`. There is no overall Q01 to Q06 PASS. EVOL-X diagnostic A1 to A7 PASS (A4 SKIPPED with evidence), A8 FAIL as expected; A5 population 356 of 356 passed (zero failures); ENT-AUDIT-X certifying run PASS (31 of 31); governance smoke PASS; ENT-A-PRD-01, TEN-IDENTITY and TEN-FINAL pass at `C`. Manifest `NOT_ACCEPTED`, digest `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db`; it is correct as a proposal for this `C`, and the open items below must be dispositioned by the Operator before D3 acceptance (section 7). This record supersedes the first attempt (run1, section 9).

## 1. Operator decisions (labelled English rendering; originally given in Polish in chat on 2026-12-13)

- D1. "I approve the substantive qualification procedure of Amendment 01 for IIS-W0-05, adapted to the governance in force after PR #1345, without restoring historical mandates, tickets, plan-digest approval or Ref validators."
- D2. "Adopt the current origin/development as the pinned candidate T, record its full SHA, prepare R and C per the approved procedure, and run all required qualification tests through the existing authorized CI and qualification mechanisms." D2 authorizes the heavy runs (`IGX_OPERATOR_HEAVY_TESTS=1`); no xdist, at most 10 concurrent pytest, at least 3 GB free RAM.
- D3. "I remain the competent Operator accepting EVOL-X A8. Prepare the manifest bound to the exact candidate SHA and its digest, have it independently verified, and present it for acceptance. Do not treat this instruction as acceptance of a manifest that does not exist yet."
- D4. "I designate a separate independent-quality-auditor session as the independent qualifier, keeping implementation and qualification separate."

D3 is not an acceptance. The manifest of section 6 is `NOT_ACCEPTED`.

## 2. Adaptation of Amendment 01 to the governance in force (D1)

| # | Amendment 01 / Q07 / Q08 element | Adaptation used here | Reason |
|---|---|---|---|
| 1 | `Ref: governance/tickets/T-IGX-079-E.md` trailer on `R` and `C` (A1.5) | No `Ref:` trailer. `R` and `C` are committed without hook bypass; the hooks ran and passed. | `Ref:` checks retired by PR #1345; D1. |
| 2 | `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py` (Q07) | Not run. Their absence at `C` is confirmed (section 5, row 1). | Retired by PR #1345; D1. |
| 3 | Ticket lifecycle transitions (`plan_pending`, `plan_approved`, `in_progress`, `ready_for_audit`) | None made. `W` excludes the ticket file (A1.3 already does). | Per-task tickets retired; D1. |
| 4 | Operator approval bound to the plan digest (Q08 step 1) | Replaced by the Operator decisions D1 to D4 of section 1. | Mechanism retired; D1. |
| 5 | "Checkpoints and records are committed on a separate records branch from `T` and merged by a human" | This record and the manifest are on the records branch `iis-w0-05-candidate-c-record` cut from `origin/development`, as a PR into `development`. The producer does not merge. Authority for the path: `agent-env/rules/intergrax-core.md`, sections Delivery and Autonomy ("merge by `igx_gov merge`, unasked"; "No ticket or further authorization artifact exists or is needed"), together with D1 ("adapted to the governance in force after PR #1345"). The orchestrator merges only after an independent PASS review of this PR at its head SHA; a review of another head does not count. | Current merge path; D1. |
| 6 | "Operator-authorized `ready_for_audit` transition" (A1.5 step 7, Q08 step 12) | Replaced by: this records PR is merged after the independent review (above), then the canonical `quality_gate` checkpoint (section 7, step 4). Nothing else is replaced: the Operator gates before G6 stay in place, namely the Operator's acceptance of the A8 manifest (D3) and the designation of the independent auditor (D4). No `ready_for_audit` transition is performed or claimed. | Ticket states retired (D1); the Operator gates are decisions, not ticket states. |
| 7 | `igx_gov ticket --profile smoke` as the governance smoke | Run as the existing canonical smoke (section 5). | The command still exists. |
| 8 | Independent qualifier | Separate independent-quality-auditor session designated by D4. | D4. |
| 9 | Candidate branch `R`, `C` "pushed, not merged" | Pushed as `iis-w0-05-cand-dd7b0c069`; no PR; not to be merged. | Unchanged. |
| 10 | Heavy runs (A5 population, ENT-AUDIT-X) | Authorized by D2 (`IGX_OPERATOR_HEAVY_TESTS=1`). The variable was NOT set in this producer's process (a sub-agent command may not set it); the pytest admission guard admitted the A5 run as named node ids, and ENT-AUDIT-X ran through its own CLI. No xdist; at most 3 concurrent pytest processes. | D2. |
| 11 | `uv run python ...` for every command | Long runs (A5 population, ENT-AUDIT-X, EVOL-X) use the venv interpreter `.venv/Scripts/python` directly, after `uv sync --extra dev-ci --extra vector-qdrant --frozen`. | The `igx_gov` smoke runs `uv sync --extra dev-ci --frozen` and `uv run` may re-synchronize; both remove the `qdrant-client` extra (section 4 incident). The venv interpreter keeps the environment unchanged between steps. |

## 3. Candidate identity and proofs (plan Amendment 01, A1.3)

| Symbol | Value |
|---|---|
| `T` (`git rev-parse origin/development` after `git fetch origin development`, 2026-12-13) | `dd7b0c0695badb774055120dab71f55e3d2e7e91` (subject: `docs: normalize line endings to LF in six documents (#1767)`) |
| `P` (pre-adoption reference, parent of `8c6ebf4a4`) | `4aae44a7647a18da740eaa3b8295352294941b85` |
| `R` (parent `T`; every path of `W` set to its content at `P`, removed if absent at `P`) | `59e6eec5e20ea85188043486cc6705eee4af247a` |
| `C` (parent `R`; every path of `W` set back to its content at `T`) | `4c411534c34026c421952edd46018343e627ba61` |
| Candidate branch | `iis-w0-05-cand-dd7b0c069` (pushed to `origin`; not merged; no PR) |
| `W` | the 49 enumerated paths of `PLAN_T-IGX-079-E.md` (lines 295-343), that is the 50-path write set without `governance/tickets/T-IGX-079-E.md` |

Disclosure: `T` was fixed once at the start of the run. `origin/development` advanced afterwards (this is a second attempt; `T` is the merge of the LF fix #1767, `dd7b0c069`, which contains the six-document line-ending normalization that cleared the Q05 failure of the superseded attempt, section 9); the qualification is bound to `T`, `R` and `C` only.

Required proofs (A1.3):

| Proof | Result |
|---|---|
| `C^{tree}` equals `T^{tree}` | PASS (producer result): `git rev-parse C^{tree}` and `T^{tree}` both `7f359896fb496b71690e6f2dbb63d80971bceb4c` (raw: Appendix B, `a13_proofs.log`) |
| `git diff --name-only R C` is a subset of `W` | PASS: 49 paths; `comm -23 R..C W` is empty (Appendix B) |
| Each path of `W` missing from that list has a reason | PASS: none missing, all 49 paths of `W` differ between `R` and `C` |
| Paths of `W` that do not exist at `T` | none: all 49 exist at `T` |
| Paths of `W` absent at `P` (removed in `R`, restored in `C`) | 5: the three `INTELLIGENCE_X_*` index and matrices files and the two `w0/` files (`II-W0-05_DOCUMENTATION_ADOPTION_REGISTER.md`, `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md`): new evidence deliverables of the package |
| `T` is an ancestor of `origin/development` | PASS: `git merge-base --is-ancestor T origin/development` exit 0 (and `dd7b0c069` is an ancestor of `T`, exit 0). `origin/development` has advanced since (`86848accb6f4...` when checked); the qualification is bound to `T`, `R`, `C` only |
| `R`, `C` committed without hook bypass | PASS (transcript, see Appendix B): the pre-commit hook ran for both commits (`check_docs_domain_pairs: OK (23 domain pairs; 8 feature pairs)`, `[OK] diff-scoped gates passed`); the push of the candidate branch was accepted by the pre-push hook (its output was not captured beyond the accepted push) |

`git diff --shortstat R C`: 49 files changed, 29783 insertions, 28953 deletions (of which 1427 insertions and 597 deletions remain with `--ignore-cr-at-eol`; see section 6.1).

Adoption history `P..T` restricted to `W`: 45 commits, regenerated for this `T` (`git log P..T -- W`, saved as `.tmp/proof/IIS-W0-05/run2/adoption_history_P_T_on_W.txt`, local; the full list is Appendix A). Its newest commit is `dd7b0c069` (#1767, LF normalization of six documents: DOCUMENTATION_MAP and five architecture documents; a separate ordinary PR on `development`, merged before `T`, outside the batch diff `R..C` as a commit but included in the content of `W` at `T`). The history also contains `9a392f93a` (#1757, the candidate re-verification record) and later edits by other programs (AFS, ECS, SFX, AHE, and the T-IGX-079-G amendment). The reviewer and the G6 auditor must list and assess them (Amendment 01, A1.3, disclosed limits). `R` is a constructed commit. The run1 copy of this list (44 commits, ending at `9a392f93a`) is superseded and not used.

## 4. Environment

`uv sync --extra dev-ci --extra vector-qdrant --frozen` (exit 0) in the candidate worktree at `C`. `uv 0.13.4`, CPython 3.12.11 (venv), host Python 3.13.1. Free RAM at the heavy runs about 13 to 15 GB; no xdist; at most 3 concurrent pytest processes. The worktree was clean before the runs. Logs: `.tmp/proof/IIS-W0-05/run2/` (local, not committed). Environment incident, disclosed (times UTC, 2026-12-13):

| Time | Event |
|---|---|
| 07:01 | `uv sync --extra dev-ci --extra vector-qdrant --frozen` (exit 0, installs `qdrant-client==1.16.2`); EVOL-X, dry run and manifest runs follow |
| 07:03 | A5 population (`iis05r2-a5`, started 07:03:29) and ENT-AUDIT-X certifying run (`iis05r2-ent`, started 07:03:43) launched through `uv run`; the governance smoke is started right after |
| about 07:04 to 07:10 | the smoke job runs `uv sync --extra dev-ci --frozen` (seen in its log: "Install dependencies (CI minimal)"), which removes the `qdrant-client` extra from the shared venv |
| 07:10:56 | ENT-AUDIT-X ends BLOCKED, exit 1: ENT-A-PRD-01 failed with `Qdrant integration requires qdrant-client`; this was the only failed check |
| 07:12:47 | A5 population cancelled by the producer at 221 of 356 tests (62 percent), with no failure seen; not evidence |
| 07:12:48 | `uv sync --extra dev-ci --extra vector-qdrant --frozen` repeated (exit 0), `import qdrant_client` ok |
| 07:13:11 / 07:13:21 | A5 population and ENT-AUDIT-X certifying run restarted with `.venv/Scripts/python` (no `uv run`); they ended 07:33:10 (A5, exit 0) and 07:27:36 (ENT-AUDIT-X, exit 0) |

Cause: the smoke job's `uv sync --extra dev-ci --frozen` removed the `vector-qdrant` extra while two heavy runs were using the same venv. The discarded attempts are kept under `run2/aborted/`; the rows of section 5 report the reruns. This was an environment defect of the producer run, not a product failure.

## 5. Step table (A1.5 steps 1 to 5; producer results; exit codes and counts as observed at `C`, base `R`)

| # | Step | Command (abbreviated) | Exit | Result |
|---|---|---|---|---|
| 1 | Retired validators absent | `ls scripts/governance/plan_digest.py scripts/governance/verify_plan_approval.py scripts/governance/verify_ticket_lifecycle.py` | 2 (`ls`) | all three: No such file or directory (retired by PR #1345; adaptation rows 2 and 3) |
| 2 | Q01 authority and scope | `git diff --name-only R C` against `W`; blobs at `R` and `C`; product-path delta; prerequisite, external-plan and predicate checks (`q01_prereq_external.log`; the AO and wording comparisons were read from blob diffs at `P`, `R`, `C`) | 0 | PASS for what was executed: 49 paths, all in `W`; 0 outside `W`; 0 under `intergrax/ agents/ applications/ scripts/ tests/`; protected hub blob `c89c4ccb9e25...` equal at `R` and `C`; UEA `dc99950e58d7...` equal; `T-IGX-079-A.md` and the plan equal; Master Roadmap blob `03ed43dc12f3...` equal at `R` and `C` (drift against the pinned `ce7d248cd43f...` is the authorized T-IGX-079-G amendment). Prerequisites II-W0-02..04: rows `closed` (OD-II-W0-A-CLOSURE-01) in the plan register at `C`; accepted blobs `9a9d58e43d1d...`, `e1724a91fd61...`, `2aee4593fdba...` equal at `R` and `C`, untouched by `R..C`. External plan files `SFX-MASTER-PLAN`, `ASF-SEF-MASTER-PLAN`, `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP` and the EQO and ECAP plan and roadmap files are not in `W` and have equal blobs at `R` and `C`. **`AUTONOMOUS_ORGANIZATION_ROADMAP.md` (blob `bb49205e11` to `5341dc36d4`, 3 lines changed, executed)**: two lines lose trailing spaces; one line changes the Integrax Intelligence status label from `(PROPOSED)` / "proposed adoption dependency ... not implemented" to `(architecture ratified; consumer adoption pending)` / "architecture is ratified; qualified runtime adoption for organizational scenarios remains pending proper authority; not implemented". No AO stage, gate, outcome or predicate is changed. **SFX, SEF, ECAP, EQO wording at `P` against `C`, where it appears in `W` (executed)**: `ASF_SEF_SEMANTIC_OWNERSHIP_AND_REUSE_MATRIX.md` and `ENTERPRISE_RELIABILITY_LAYER.md` change only the Integrax Intelligence status label; the SEF reuse line keeps "Approved `ASF-SEF-MASTER-PLAN.md` dependency edits remain DEFERRED_PENDING_AUTHORITY". `SCENARIO_FACTORY.md` (architecture and plan pair) changes the Intelligence status label and the gate note: `GATE-INTELLIGENCE-CONSUME` stays `PROPOSED` (now `PROPOSED / DEFERRED_PENDING_AUTHORITY`), its pending condition is reworded from "pending operator ratification of `SFX-MASTER-PLAN.md`" to "pending amendment of approved `SFX-MASTER-PLAN.md` digest", and SFX-P0..P4 preparatory work is declared unaltered; the same files also carry the SFX program's own edits (source-of-truth switch to `SCENARIO_FACTORY_ROADMAP.md`, published PR states) from commit `152fbb8be` and others, made outside this package. No ECAP or EQO document is in `W` apart from the one-line `ENTERPRISE_RELIABILITY_LAYER.md` label change. Result: no external predicate (gate, entry condition, stage order) is created, removed or reached by `R..C`; one gate note is reworded (SFX) and the semantic judgement of that rewording is left to the Operator. Not executed: reading the merged II-W0-02..04 closure PRs from the PR list (register rows only) |
| 3 | Q02 chapter 14 coverage | register paths read from the adoption register; existence at `C` | 0 | PASS with recorded gaps: 209 repository-root paths named, 204 exist at `C`, 5 absent (`TOKEN_OPTIMIZATION.md`, a recorded `baseline-defect` link row of the register; and the four `ABSENT_AT_BASE` maintainer plans `DIAGNOSTICS`, `ENTERPRISE_RELIABILITY_LAYER`, `ENTERPRISE_RUNTIME_INTELLIGENCE`, `RECOVERY_AND_COMPENSATION`); Master Roadmap holds 69 distinct `II-W*` package IDs |
| 4 | Q03 links and anchors | scratch script (`linkcheck.py R C W.txt out.json`), `W` files, inline and reference links, `R` against `C` (`q03_links.json`) | 0 (script) | **OPEN.** Counts: links 2437 (`R`) and 2536 (`C`); broken 40 and 36; 5 fixed. Raw output: `"introduced_C_not_R": 1`, tuple `('docs/project/technical/guides/IDEAL_HARNESS_AI_ARCHITECTURE.md', '../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md#54-adaptive-harness-intelligence-ahi--l4-runtime-addendum', 'anchor')`. `R..C` changed this link (at `R` line 848 reads `architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md#54-...`, a path that does not resolve from `docs/project/technical/guides/`; at `C` it reads `../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md#54-...`). The target file now exists, but the anchor `#54-adaptive-harness-intelligence-ahi--l4-runtime-addendum` still does not: `ADAPTIVE_HARNESS_INTELLIGENCE.md` has no heading `5.4` or `addendum` (its headings near that number are `5.1 Layer-by-layer readiness` and `5.2 Phase V L4 closeout scope`). The plan requires zero introduced link and anchor failures; this is not met until the link is corrected on `development` (a minimal link change, no automatic target exists, section 7) and a new `C` is built. A literal "0 introduced" claim is withdrawn |
| 5 | Q04 status consistency | `grep -i "not ratified"` and Intelligence PROPOSED/RATIFIED lines over the 49 paths of `W`, executed at `C` (`q04_rerun.log`) | 0 | PASS: the single "not ratified" hit is the adoption register quoting the baseline line L42 (`PROPOSED, not ratified`) in a reconcile row, a historical quotation and no current claim; Intelligence lines read "ratified under OD-INTELLIGENCE-01" (ARCHITECTURE_OVERVIEW, PLATFORM_FOUNDATION, UNIFIED_EXECUTION_RUNTIME) with runtime qualification not established; no global PROPOSED to RATIFIED replacement; UEA label is the deferred finding (blob unchanged) |
| 6 | Q06 trial specification | read and keyword counts of `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md` at `C` (94 lines, `q06_rerun.log`) | 0 | PASS: the five families (documentation fixture, recovery, context continuity, governance and role boundary, efficiency); line 7 `no trial execution`, `ENV-QUALIFIED` not declared, W1 NOT_AUTHORIZED; thresholds locked by II-W1-07; line 94 forbids an `ENV-QUALIFIED` declaration from specification presence |
| 7 | Q07 documentary commands | `uv run python scripts/docs/check_docs_domain_pairs.py`; `uv run python scripts/qualification/pdc_x_inventory.py --check`; `uv run pytest tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py` | 0; 0; 0 | `OK (23 domain pairs; 8 feature pairs)`; `365 items, 0 UNMAPPED, anchors resolved`; 4 passed in 0.78 s |
| 7R | Q07 documentary commands at `R` (A1.5 step 1 runs the validators at both ends) | at `R` (`git switch --detach R`, clean tree), `.venv/Scripts/python scripts/docs/check_docs_domain_pairs.py`; `.venv/Scripts/python scripts/qualification/pdc_x_inventory.py --check`; `.venv/Scripts/python -m pytest tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py -q` | 0; 0; 0 | `OK (23 domain pairs; 8 feature pairs)`; `365 items, 0 UNMAPPED, anchors resolved`; 4 passed in 0.90 s (logs `r_q07_*.log`); the producer then switched back to the candidate branch |
| 8 | Q05 whitespace, T-IGX-079-A preservation, README scope, EOL | `git diff --check R C`; blob comparison; README per-commit history; EOL per-commit attribution (`q05_readme_eol.log`, `q05_eol_evidence.log`, `eol_per_commit.log`) | 0 | **`git diff --check R C`: PASS (exit 0).** The 16 carriage-return findings of run1 are gone after #1767. **T-IGX-079-A findings and historical evidence preservation: PASS.** `governance/tickets/T-IGX-079-A.md` blob `a8808cfc` is equal at `R` and `C`; `R..C` touches no path under `governance/`, `coordination/` or `agent-env/`, and the only paths under `qualification/intelligence_x/` are the five new deliverables of the package. **README scope**: three README paths are in `W`. `README.md` changes by 209 lines added and 238 removed in `R..C` (ignoring CR), but the package's own README commit `8c6ebf4a4` changes one line (+1/-1: the Intelligence status row from `PROPOSED - NOT RATIFIED` to `Architecture and Master Roadmap ratified (OD-INTELLIGENCE-01) ... runtime implementation and qualification not established`), which is within the plan scope `STATUS_RECONCILIATION` for `README.md`. The other changes come from nine commits of other programs that lie between `P` and `T` (`2993431a4` AFS-W2-08, `5ec476f47`, `56108c26f`, `58a8dcd31`, `84deb1f2d`, `422612594`, `693f6a7dd`, `3341b39aa`, `755d49a19`: public README redesign) and are outside the package. `docs/project/capabilities/README.md` (4 lines ignoring CR) holds the Intelligence and SFX source-of-truth rows and one workflow line of other programs besides the package's status row; `docs/project/maintainers/qualification/README.md` (1 line) is the package's status row. Result: the package's README edits are within scope; the README delta of `R..C` is wider than the package scope because `W` at `T` contains other programs' edits, and that is for the reviewer and the Operator to accept. **EOL preservation: NOT MET (open).** `R..C` is not free of line-ending conversion: 38 of the 49 `W` paths are CRLF at `R` (28665 CR lines in total, the pre-adoption state `P`) and LF at `C`; raw 29783 insertions and 28953 deletions against 1427 and 597 with `--ignore-cr-at-eol`, so 28356 insertions and 28356 deletions are line-ending changes. Attribution per commit over `P..T` restricted to `W` (45 commits, CR counts in the blobs before and after each commit, `eol_per_commit.log`): only two commits change line endings. `564ae9b72` ("Phase A recovery: whitespace-normalize write-set") converted 38 `W` paths from CRLF to LF (28665 CR lines removed; it converted `DOCUMENTATION_MAP.md` too). `cd6ee42f7` ("retire mandates and per-task tickets") re-introduced CRLF in `DOCUMENTATION_MAP.md` (0 to 184 CR lines), and `dd7b0c069` (#1767) converted the whole `W` file `DOCUMENTATION_MAP.md` (184 CR lines) and five architecture documents (2 CR lines each) to LF, 194 CR lines in six paths. No other commit in `P..T` changes a CR count. Register F-W0B-23 ("No mass EOL conversion in this corrective batch") compares only the later commits and does not cover `564ae9b72` itself. The producer reports this and does not decide it |
| 9 | EVOL-X without `--baseline` | `.venv/Scripts/python scripts/qualification/evol_x_change_workflow.py --base-sha R --head-sha C --out-dir .tmp/proof/IIS-W0-05/run2/evol-x` | 2 | diagnostic: A1 PASS (49 paths); A2 PASS; A3 PASS (`PARTIAL`, affected 49); A4 SKIPPED (see below); A5 PASS (`CONSERVATIVE_FULL`, selected 356); A6 PASS; A7 PASS (digest `68bc3e3c1ce5dc977ba60111173aec7a366455f0ca897599832bad1ec3b538a6`); A8 FAIL `no accepted baseline manifest supplied` (expected). A first run through `uv run` gave the same stage results (kept under `aborted/`). |
| 10 | A5 selected population | `.venv/Scripts/python -m pytest @a5_args.txt -q --junitxml=a5_junit.xml` (the 356 node ids of `A5_selection.json`, plain ids) via `igx_bounded` | 0 | PASS (zero failures), 1160 s: 356 passed in 1160.26 s (junit: tests 356, failures 0, errors 0, skipped 0); includes `test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` (TEN-FINAL) PASS at `C`. |
| 11 | ENT-AUDIT-X dry run | `uv run python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --dry-run --output-dir .tmp/proof/IIS-W0-05/run2/ent-audit-selection` | 2 | selection evidence only (not a PASS): `INCOMPLETE`, planned 31, executed 0, skipped 31 (dry run is non-certifying); selection includes ENT-A-PRD-01, TEN-IDENTITY, ENT-A-DOC-01, 14 `TEN-*` and 8 `VBN-*` checks (including VBN-INVENTORY-DRIFT), 9 `ENT-A-*` |
| 12 | ENT-AUDIT-X certifying run | `.venv/Scripts/python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --output-dir .tmp/proof/IIS-W0-05/run2/ent-audit` via `igx_bounded` | 0 | PASS, 854 s: `certifying_run=True`, status PASS, executed 31 of 31, skipped 0, failed 0; coverage label PARTIAL; ENT-A-PRD-01 exit 0 (`application production gates: OK`, 212 s); TEN-IDENTITY exit 0 (`1 passed in 30.36s`); ENT-A-DOC-01 exit 0; VBN-INVENTORY-DRIFT exit 0; `current_sha` `4c411534c34026c421952edd46018343e627ba61`. The first attempt (without `qdrant-client`) was BLOCKED on ENT-A-PRD-01 and is not evidence (section 4) |
| 13 | Governance smoke | `uv run python -m scripts.governance.igx_gov ticket --profile smoke --no-reuse` (log `smoke_no_reuse.log`) | 0 | PASS, executed at `C`: `[evidence] smoke pytest: ran (reuse disabled (--no-reuse))`; `ci-smoke` PASS, 1914 passed, 45 deselected, 1 warning in 423.58 s, job 449.0 s. No row relies on reused evidence |

A4 SKIPPED evidence: `R..C` changes 49 paths, all `.md` (documentation); no contract path, schema, API or code file is in the range, and no `compat` verdicts were supplied; the workflow reports `no contract changes supplied`.

A6 (EVOL-X, row 9): PASS on `R..C`. Disclosure (Amendment 01, A1.4): in `assess_isolation` an escape requires a changed application path and `W` contains documentation only, so the isolation part cannot fail on this range. A6 PASS is therefore **not isolation evidence** for the package; its extension-safety assessment still applies. No `--declared-shared`, no `--authorize-surface`, no waiver.

TEN-FINAL (`test_tx_final_head_q01_final_ready_for_audit`, in the A5 population) passed at `C` in row 10; ENT-A-PRD-01 and TEN-IDENTITY passed at `C` in row 12.

### 5.1 Q01 to Q06 provenance

The repository has no validator for Q01 to Q06; rows 2 to 6 are scripted comparisons and greps made by the producer (logs `q01_q06.log`, `q04_rerun.log`, `q06_rerun.log`, `q02_absent.log`, `q03_links.json`, local). They are not a documentary review (section 8). All rows were executed at this `C` (rows 5 and 6 were rerun after review: no evidence is reused across SHAs or runs).

## 6. EVOL-X manifest proposal for `C` (status NOT_ACCEPTED)

| Field | Value |
|---|---|
| Status | **NOT_ACCEPTED**. Not accepted by the competent Operator, not independently reviewed, not materialized, never passed to `--baseline`. D3 is an instruction to prepare it, not an acceptance. |
| Path | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_NOT_ACCEPTED.json` |
| Schema | `evol_baseline_manifest.v1` (`AcceptedBaselineManifest`, `testing_support/change_safety/contracts/verdicts.py`) |
| Bound candidate | `accepted_at_sha` = `4c411534c34026c421952edd46018343e627ba61` (`C`) |
| Digest (SHA-256 of the blob bytes) | `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db`. It covers the LF blob bytes (1117 bytes, no CR, one trailing newline) as committed in this PR. Recompute: `git cat-file blob <records-head>:docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_NOT_ACCEPTED.json \| sha256sum`, or `sha256sum` of the checked-out file (equal here, `manifest_recompute.log`) |
| Git blob id of the file | `f38487f786dce7e13391037fff4b9c2b249ee77c` (`git rev-parse <records-head>:<path>`; `git hash-object <path>` gives the same id) |
| Mechanism | `build_closed_world_inventory(source_commit_sha=C)`, `compute_actual_digests`, `build_baseline_manifest` (the functions used by `evol_x_change_workflow.py`); not the `--write-baseline` option. The file is the JSON of the manifest object, written with LF line endings and one trailing newline. Two generations gave the same bytes. |
| T1 to T9 | `graph_digest` `6072a6ff0bdd30a66c3eb396aeba23166d1cec964dd4c090e19084fb84b534fe` and `inventory_digest` `98505b4a83dcaa5a6939b1fc797a81d22dd2a8a7a86e81750120a90a43a65560` (both equal to the A3 and A5 outputs of the row 9 run); `ruleset_version` `ruleset.v1`; `extractor_digest` `bca317124b0a158f7b3339558ddd95e82bbc90d3ab6cb1a8a63fe8e924f3648c`; `selection_policy_digest` `a643ca567d5214278634d64ee2acd7de238ddb46ad5a2412c8da98fc3cdb6e87`; `vl3_manifest_digest` `9dc275e75c609f52d292498c8955fa89f1102ce6e0b7f5d6caffb076413f103d`; `owner_rules_digest` `4075f2d67385fb63baae11df08972b7bd145debdbb863b1b961a2054b7763734`; `exclusion_register_digest` `95fbd94bc239e9e6c61d016970db4c92f569074db88c957aa48855ffdf06e9cd`; `frozen_core_registry_digest` `dbbf88628ac91929a988b956aabbfb0cd8be411f99b546b451c007282189017b` |
| Scope | Qualification of the exact candidate `C` only. Not authority to replace any global EVOL-X baseline; no global baseline is promoted. A self-comparison of this manifest is not evidence of qualification (Amendment 01, Phase B). |

Differences against the superseded run1 manifest (candidate `5335544372b4`, digest `578bd8ec096e...`): only `accepted_at_sha`, `graph_digest` and `inventory_digest` changed; the other digests are equal. That superseded manifest is replaced in this PR (one manifest file only) and is not to be accepted. That earlier proposal grants nothing here.

The manifest is committed in this records PR as data only. The materialization step (section 7) must copy the accepted bytes under a name and path chosen by the Operator-authorized step; nothing in the repository reads this file.

### 6.1 Q05 history and the EOL finding

The first attempt (section 9) failed `git diff --check` with 16 carriage-return findings in six paths of its `T`. They were removed by the LF-normalization PR #1767 (merge `dd7b0c069`), a separate ordinary PR on `development` that precedes this `T`; it is not part of the constructed diff `R..C` as a commit, and it is part of the content of `W` at `T`. At this `C`, `git diff --check R C` exits 0 (row 8). The producer did not weaken the check.

Separately, row 8 records an EOL finding that the producer did not create and did not fix: `R..C` carries a CRLF to LF conversion of 38 paths (28356 lines each way), because `R` reproduces the pre-adoption (CRLF) state `P` and the adoption chain converted it (commit `564ae9b72`, plus #1767 for `DOCUMENTATION_MAP.md` and five documents). The plan rule "no broad EOL normalization" is not met by the batch as constructed. It does not affect `git diff --check` and it does not change `C^{tree} = T^{tree}` or the manifest. It is routed to the Operator before D3 acceptance (section 7), not to G6.

## 7. Remaining steps (not done here, none claimed)

Order per Amendment 01 A1.5 steps 6 to 8, adapted per section 2:

0. Independent review of this PR at its head SHA. A PASS at that head is the condition for the orchestrator to merge it (adaptation row 5). The Operator gates before G6 are not replaced by it: the Operator's acceptance of the A8 manifest (D3, item 2) and the designation of the independent auditor (D4) stay in place.
0a. **Operator disposition before D3 acceptance** (Amendment 01, A1.5: a failure stays blocking until fixed or dispositioned; these items are not deferred to G6): (a) Q05 EOL preservation NOT MET (row 8): accept the conversion carried by `R..C` as the adoption's recorded state, or require a different base; (b) Q03 OPEN (row 4): the broken anchor in `IDEAL_HARNESS_AI_ARCHITECTURE.md` line 848, whose target heading `5.4 ... L4 runtime addendum` does not exist in `ADAPTIVE_HARNESS_INTELLIGENCE.md` (no automatic link correction is possible, so no fix PR was opened); (c) the Q01 judgements left open in row 2: the reworded SFX `GATE-INTELLIGENCE-CONSUME` note and the closure PR status of II-W0-02..04; (d) README scope wider than the package in `T` (row 8). Any remediation of `W` means a new `C` and a new manifest; the manifest of section 6 is bound to this `C` only.
1. Independent review of the NOT_ACCEPTED manifest of section 6 and of this record by the independent-quality-auditor session of D4 (a party other than this producer): candidate scope, qualification, changed digests, evidence integrity, the constructed base `R`, and the superseded attempt (section 9).
2. Operator acceptance (D3): the competent Operator names the manifest digest and `C`. Until then the manifest stays `NOT_ACCEPTED`. This record is not an acceptance.
3. Materialization of the accepted manifest (not via `--write-baseline` as a substitute for authorization), rerun of EVOL-X at the same `C` with `--baseline`, and a real A8 PASS with all other mandatory stages satisfied. No global baseline.
4. Canonical `quality_gate` checkpoint, independent pre-publication review, push, remote SHA verification (replaces the retired `ready_for_audit` transition: the records PR merged after review, then `quality_gate`).
5. Formal independent G6 in a separate session, then Operator closure, final register reconciliation (`docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`, II-W0-05 row and formal G6 `NOT_REACHED` unchanged until then), roadmap record, and only then II-W0-06 eligibility.

## 8. Limitations

- Every PASS in this record is a producer result. There is no independent review, no G6 verdict and no acceptance.
- `R` is a constructed commit; the content of `W` at `T` includes later edits by other programs (section 3). A6 PASS is not isolation evidence for the package (Amendment 01, A1.4: `W` contains documentation only, so the isolation part cannot fail on this range); it says nothing about drift outside `W`.
- The EVOL-X run without `--baseline` is diagnostic. Its exit code 2 (A8 FAIL, `no accepted baseline manifest supplied`) is the expected result and not an EVOL-X PASS.
- Q01 to Q06 have no repository validator (rerun at this `C`). Their producer checks (section 5) are scripted comparisons and greps (the link checker is a scratch script, not a repository tool; its anchor slug rule approximates GitHub's). They are not a documentary review. The reference-link check compares broken-link tuples between `R` and `C`.
- The ENT-AUDIT-X certifying run reports `coverage_label` PARTIAL and `Path B: FRZ-PRD live qualification dimension remains OPEN`; a pass at one SHA does not transfer.
- The dry run of ENT-AUDIT-X selected all 31 checks for `--since-sha R` (the whole documentation package changed); no check was deferred.
- The A5 population of this run has 356 nodes (selection status `CONSERVATIVE_FULL`); the earlier re-verification record cites 354 for a different candidate.
- The Master Roadmap (D2 blob) differs from its pinned blob (T-IGX-079-G, authorized; see `II-W0-05_CANDIDATE_REVERIFICATION.md` section 2.1) and `T-IGX-079-A` is untouched; both are unchanged by `R..C` because neither is in `W`.
- Environment: Windows, CPython 3.12.11 via `uv`, `uv sync --extra dev-ci --extra vector-qdrant --frozen` in the candidate worktree (repeated once, section 4). `IGX_OPERATOR_HEAVY_TESTS` was not set in the producer's process (adaptation row 10). No xdist.
- The qualification covers the tree `7f359896fb496b71690e6f2dbb63d80971bceb4c` (`T`). Later `development` commits are not covered.
- Open findings (routed to the Operator before D3 acceptance, section 7, item 0a): Q05 EOL preservation NOT MET (row 8), Q03 OPEN (row 4), Q01 judgements left open (row 2), README scope wider than the package (row 8).
- Local proof logs are under `.tmp/proof/IIS-W0-05/run2/` of the candidate worktree and are not committed; this record carries their results (Appendices A to C). `q01_prereq_external.log` has an empty section headed "pinned blob vs blob at C": the register rows use a format that the extraction did not match, so no pinned-blob comparison was made; the blobs at `R` and `C` listed under the following heading are the evidence used.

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

Run1 evidence is not reused in this record; run2 reran every step at the new `C`.

## Appendix A. Adoption history P..T restricted to W (45 commits)

```text
dd7b0c069 2026-12-13 docs: normalize line endings to LF in six documents (#1767)
9a392f93a 2026-12-13 IIS-W0-05: candidate re-verification record at the current baseline (#1757)
2993431a4 2026-12-12 AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings (#1688)
e568efca3 2026-12-12 ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686)
b52de7ba5 2026-12-12 ECS-S3-09: close the rejected and unverified W4 accounting rows (#1661)
b37db1abf 2026-12-12 AFS-W2-03: correct stale documentation behind open debt-register rows (#1671)
ff9a472b3 2026-12-11 docs: close AFS-W2-02 documentation drift against the current code (#1604)
3f483b7f7 2026-12-11 ECS-S3-09: remediate the 48 dispositions rejected by the independent verification (#1577)
e01fa8458 2026-12-10 docs: close residual broken links and stale code paths in architecture docs (AFS-W2-02) (#1435)
9d08f4d73 2026-12-10 docs: fix broken relative links in two architecture documents (AFS) (#1405)
26d2e1020 2026-12-10 test: require cited code paths in skills and memory architecture documents (AFS-D3) (#1402)
488b5a112 2026-12-10 test: require cited code paths in four architecture documents to exist (AFS-D2) (#1400)
ffe69d00e 2026-12-10 docs: point architecture documents at existing code paths (AFS-D1) (#1398)
e67a3eab2 2026-12-10 Make delivery specifications the only scope source in the remaining instructions (#1389)
699673c62 2026-12-10 Mark remaining default-queue lines as reference to the delivery specifications (#1387)
48155c999 2026-12-10 Add the canonical delivery-specifications directory and execution rule (#1384)
cd6ee42f7 2026-12-09 refactor(governance): retire mandates and per-task tickets for one global execution policy (#1345)
2c372ddcf 2026-12-08 fix: bind a durable decision-finalization store in strict hosts (M-002, NT-ROW-151) (#1304)
5ec476f47 2026-12-08 docs: final publication corrections for public README and AI Incident status (#1299)
25bd4f6ad 2026-12-08 Merge pull request #1289 from jakbuczarnecki/docs/public-docs-business-value
56108c26f 2026-12-08 docs: apply independent review corrections to public README and proof docs
58a8dcd31 2026-12-08 docs: mission-first public README with honest scenario maturity
d8a502174 2026-12-08 fix: give policy gate audits their own event type (M-002) (#1284)
33f1e0ea3 2026-12-08 docs: re-check EC-09 owner blockers and align Autonomous Work maturity (M-003 EC-09) (#1211)
9c7b56a63 2026-12-07 fix(governance): refuse a strict post-run accept follow-on before any provider call (T-IGX-281-A) (#1128)
52b16132f 2026-12-07 fix: EC-06 strict post-run governance can allow and block end to end (#1106)
84deb1f2d 2026-12-07 docs: publish the R3 README and reconcile the public docs contract (T-IGX-234-A) (#1072)
152fbb8be 2026-12-07 docs(sfx): accept Scenario Factory roadmap and cut over single source of truth (T-IGX-225-A) (#1082)
be5f4150b 2026-12-07 docs(sfx): candidate canonical Scenario Factory product roadmap (T-IGX-225-A) (#1057)
fc245b35c 2026-12-07 governance: migrate INTELLIGENCE-X tickets to M-005 and reconcile register (T-IGX-240-A) (#1068)
da953936a 2026-12-07 fix(enterprise): narrow the Ollama admin surface, check every restore evidence name, correct stale docs (#1053)
2562ca78c 2026-12-07 docs(intelligence-x): consolidate the canonical product roadmap (T-IGX-208-A) (#1048)
4c85557f3 2026-12-07 fix(events): spine budget 59 and scenario runtime build inputs (T-IGX-188-A) (#1026)
3e090d135 2026-12-07 docs(devos): describe the delivery system as agent operating and delivery layers
422612594 2026-12-06 fix(docs): restore original README before DXA redesign
693f6a7dd 2026-12-06 docs: DXA-04 visual experience for the public README
3341b39aa 2026-12-06 docs(dxa): address DXA-03 review findings (T-IGX-159-A)
755d49a19 2026-12-06 docs(dxa): DXA-03 public README redesign (T-IGX-159-A)
2f3a84802 2026-12-04 Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05)
6ae8b58b6 2026-11-30 Correct Intelligence W0-B documentary acceptance defects
4c9dcbc31 2026-11-30 Materialize Intelligence W0-B baseline proposal and reconcile execution status
8d1038128 2026-11-28 Recover II-W0-05 D2/D4/D5 documentary blobs from frozen candidate.
6ab4a51f2 2026-11-28 Consolidate II-W0-05 documentary correction for scoped review.
564ae9b72 2026-11-28 Phase A recovery: whitespace-normalize write-set and expand D4 register.
8c6ebf4a4 2026-11-28 Reconcile W0-B main architecture documentation adoption (II-W0-05).
```

## Appendix B. Raw A1.3 proofs (`a13_proofs.log`)

```text
T=dd7b0c0695badb774055120dab71f55e3d2e7e91
R=59e6eec5e20ea85188043486cc6705eee4af247a
C=4c411534c34026c421952edd46018343e627ba61
P=4aae44a7647a18da740eaa3b8295352294941b85
C^{tree}=7f359896fb496b71690e6f2dbb63d80971bceb4c
T^{tree}=7f359896fb496b71690e6f2dbb63d80971bceb4c
merge-base --is-ancestor T origin/development exit=0
ancestor 1767 of T exit=0
origin/development=86848accb6f482830ea775fc846e5c1d10feb3f0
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
parents: R^=dd7b0c0695badb774055120dab71f55e3d2e7e91 C^=59e6eec5e20ea85188043486cc6705eee4af247a
--- hook outputs observed when R and C were committed (no bypass), this session (transcript):
R commit: check_docs_domain_pairs: OK (23 domain pairs; 8 feature pairs) / [OK] diff-scoped gates passed.
C commit: check_docs_domain_pairs: OK (23 domain pairs; 8 feature pairs) / [OK] diff-scoped gates passed.
push of branch iis-w0-05-cand-dd7b0c069: accepted by the pre-push hook ("[new branch]"); the pre-push stage output was not captured (only the final line was read).
```

## Appendix C. EOL attribution per commit over P..T restricted to W (`eol_per_commit.log`)

Columns: commit, subject, W paths changed, W paths whose CR count dropped in that commit, CR lines removed. Only rows with a non-zero fourth column change line endings (564ae9b72 and dd7b0c069); `cd6ee42f7` re-introduced CRLF in one file (CR count rising, not shown as a drop).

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
```
