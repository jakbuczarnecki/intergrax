# II-W0-05 candidate C qualification record (IIS-W0-05, A1.5 steps 1 to 6 up to a NOT_ACCEPTED manifest)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-05, "Main architecture documentation"). Procedure: `governance/tickets/plans/PLAN_T-IGX-079-E.md`, Amendment 01 (A1.1 to A1.5) with Q01 to Q07 and Phase A/B, adapted per section 2. Current state before this record: `II-W0-05_CANDIDATE_REVERIFICATION.md` (PR #1757, merge `9a392f93a`), whose Operator decisions 1 to 8 this record answers in part.

This record documents the producer run of the candidate qualification at the constructed candidate `C` and stops at a NOT_ACCEPTED manifest. Every PASS below is a **producer result**, not an independent review. It makes no G6 claim, no acceptance claim, no materialization and no A8 PASS claim. It changes no register status, closure, gate, baseline or qualification status (all Operator-reserved).

Summary (producer results, run2 at the second candidate `C`): `T`, `R`, `C` built and proven (section 3); Q01 to Q05, Q06 and the documentary Q07 commands PASS (`git diff --check R C` now exits 0); EVOL-X diagnostic A1 to A7 PASS (A4 SKIPPED with evidence), A8 FAIL as expected; A5 population 356 of 356 passed (zero failures); ENT-AUDIT-X certifying run PASS (31 of 31); governance smoke PASS; ENT-A-PRD-01, TEN-IDENTITY and TEN-FINAL pass at `C`. Manifest `NOT_ACCEPTED`, digest `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db`. This record supersedes the first attempt (run1, section 9), which stopped at a Q05 finding.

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
| 5 | "Checkpoints and records are committed on a separate records branch from `T` and merged by a human" | This record and the manifest are on the records branch `iis-w0-05-candidate-c-record` cut from `origin/development`, as a PR into `development`, merged by the orchestrator, never by this producer. | Current merge path. |
| 6 | "Operator-authorized `ready_for_audit` transition" (A1.5 steps 7, Q08 step 12) | Not performed and not claimed. Replaced later by a records PR into `development`. | Ticket states retired. |
| 7 | `igx_gov ticket --profile smoke` as the governance smoke | Run as the existing canonical smoke (section 5). | The command still exists. |
| 8 | Independent qualifier | Separate independent-quality-auditor session designated by D4. | D4. |
| 9 | Candidate branch `R`, `C` "pushed, not merged" | Pushed as `iis-w0-05-cand-dd7b0c069`; no PR; not to be merged. | Unchanged. |
| 10 | Heavy runs (A5 population, ENT-AUDIT-X) | Authorized by D2 (`IGX_OPERATOR_HEAVY_TESTS=1` is Operator-set in the process environment). | D2. |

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
| `C^{tree}` equals `T^{tree}` | PASS (producer result): both `7f359896fb496b71690e6f2dbb63d80971bceb4c` |
| `git diff --name-only R C` is a subset of `W` | PASS: 49 paths, none outside `W` (`comm -23` empty) |
| Each path of `W` missing from that list has a reason | PASS: none missing, all 49 paths of `W` differ between `R` and `C` |
| Paths of `W` that do not exist at `T` | none: all 49 exist at `T` |
| Paths of `W` absent at `P` (removed in `R`, restored in `C`) | 5: the three `INTELLIGENCE_X_*` index and matrices files and the two `w0/` files (`II-W0-05_DOCUMENTATION_ADOPTION_REGISTER.md`, `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md`): new evidence deliverables of the package |
| `T` is an ancestor of `origin/development` | PASS (`git merge-base --is-ancestor`, exit 0) |
| `R`, `C` committed without hook bypass | PASS: the pre-commit hook ran (`check_docs_domain_pairs`, OK) and the pre-push gate ran (`push-fast`, PASS) |

`git diff --shortstat R C`: 49 files changed, 29783 insertions, 28953 deletions. The adoption history `P..T` restricted to `W` (44 commits, listed in `.tmp/proof/IIS-W0-05/run2/adoption_history_P_T_on_W.txt`, local) includes later edits by other programs (AFS, ECS, SFX, AHE and the T-IGX-079-G amendment); the reviewer and the G6 auditor must list and assess them (Amendment 01, A1.3, disclosed limits). `R` is a constructed commit.

## 4. Environment

`uv sync --extra dev-ci --extra vector-qdrant --frozen` (exit 0) in the candidate worktree at `C`. `uv 0.13.4`, CPython 3.12.11 (venv), host Python 3.13.1. Free RAM at the heavy runs about 13 to 15 GB; no xdist; at most 3 concurrent pytest processes. The worktree was clean before the runs. Logs: `.tmp/proof/IIS-W0-05/run2/` (local, not committed). Environment incident, disclosed: an earlier launch of the A5 population and of the ENT-AUDIT-X certifying run through `uv run` found `qdrant-client` missing in the venv (a later `uv run` or the governance smoke re-synchronized the environment without the extra). The first ENT-AUDIT-X certifying attempt then failed ENT-A-PRD-01 for that reason only (`Qdrant integration requires qdrant-client`, exit 1, BLOCKED); the A5 attempt was cancelled at about 50 percent. Both were discarded as non-evidence (kept under `run2/aborted/`), the sync was repeated (exit 0, `import qdrant_client` ok) and the A5 population, the ENT-AUDIT-X certifying run and the EVOL-X diagnostic were rerun with the venv interpreter directly (no `uv run`). The rows of section 5 report those reruns. This was an environment defect of the producer run, not a product failure.

## 5. Step table (A1.5 steps 1 to 5; producer results; exit codes and counts as observed at `C`, base `R`)

| # | Step | Command (abbreviated) | Exit | Result |
|---|---|---|---|---|
| 1 | Retired validators absent | `ls scripts/governance/plan_digest.py scripts/governance/verify_plan_approval.py scripts/governance/verify_ticket_lifecycle.py` | 2 (`ls`) | all three: No such file or directory (retired by PR #1345; adaptation rows 2 and 3) |
| 2 | Q01 authority and scope | `git diff --name-only R C` against `W`; blobs at `R` and `C`; product-path delta | 0 | PASS: 49 paths, all in `W`; 0 paths outside `W`; 0 under `intergrax/ agents/ applications/ scripts/ tests/`; protected hub blob `c89c4ccb9e25...` equal at `R` and `C`; UEA `dc99950e58d7...` equal; `T-IGX-079-A.md` and the plan equal; the Master Roadmap blob `03ed43dc12f3...` equals `R` and `C` (its drift against the pinned blob `ce7d248cd43f...` is the authorized T-IGX-079-G amendment, `II-W0-05_CANDIDATE_REVERIFICATION.md` section 2.1) |
| 3 | Q02 chapter 14 coverage | register paths read from the adoption register; existence at `C` | 0 | PASS with recorded gaps: 209 repository-root paths named, 204 exist at `C`, 5 absent (`TOKEN_OPTIMIZATION.md`, a recorded `baseline-defect` link row of the register; and the four `ABSENT_AT_BASE` maintainer plans `DIAGNOSTICS`, `ENTERPRISE_RELIABILITY_LAYER`, `ENTERPRISE_RUNTIME_INTELLIGENCE`, `RECOVERY_AND_COMPENSATION`); Master Roadmap holds 69 distinct `II-W*` package IDs |
| 4 | Q03 links and anchors | scratch script, `W` files, inline and reference links, `R` against `C` | 0 | PASS: links 2437 (`R`) and 2536 (`C`); broken 40 (`R`) and 36 (`C`); 5 fixed; 1 tuple differs only because the guide link `IDEAL_HARNESS_AI_ARCHITECTURE.md` changed its failure kind (missing file at `R`, missing anchor `#54-adaptive-harness-intelligence-ahi--l4-runtime-addendum` at `C`); 0 broken links introduced |
| 5 | Q04 status consistency | grep of "not ratified"; Intelligence lines with PROPOSED or RATIFIED in `W` at `C` | 0 | PASS: 0 stale "not ratified" claims in the architecture, the roadmap and the map; Intelligence lines read "ratified under OD-INTELLIGENCE-01 ... runtime qualification not established"; no global PROPOSED to RATIFIED replacement; UEA label is the deferred finding (blob unchanged) |
| 6 | Q06 trial specification | read of `II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md` at `C` | 0 | PASS: the five families (bounded documentation fixture, recovery, context continuity, governance and role boundary, efficiency); "no trial execution", `ENV-QUALIFIED` not declared, W1 NOT_AUTHORIZED, thresholds locked by II-W1-07 |
| 7 | Q07 documentary commands | `uv run python scripts/docs/check_docs_domain_pairs.py`; `uv run python scripts/qualification/pdc_x_inventory.py --check`; `uv run pytest tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py` | 0; 0; 0 | `OK (23 domain pairs; 8 feature pairs)`; `365 items, 0 UNMAPPED, anchors resolved`; 4 passed in 0.78 s |
| 8 | Q05 whitespace | `git diff --check R C` | 0 | PASS: no output (the 16 carriage-return findings of run1 are gone after the LF fix #1767) |
| 9 | EVOL-X without `--baseline` | `.venv/Scripts/python scripts/qualification/evol_x_change_workflow.py --base-sha R --head-sha C --out-dir .tmp/proof/IIS-W0-05/run2/evol-x` | 2 | diagnostic: A1 PASS (49 paths); A2 PASS; A3 PASS (`PARTIAL`, affected 49); A4 SKIPPED (see below); A5 PASS (`CONSERVATIVE_FULL`, selected 356); A6 PASS; A7 PASS (digest `68bc3e3c1ce5dc977ba60111173aec7a366455f0ca897599832bad1ec3b538a6`); A8 FAIL `no accepted baseline manifest supplied` (expected). A first run through `uv run` gave the same stage results (kept under `aborted/`). |
| 10 | A5 selected population | `.venv/Scripts/python -m pytest @a5_args.txt -q --junitxml=a5_junit.xml` (the 356 node ids of `A5_selection.json`, plain ids) via `igx_bounded` | 0 | PASS (zero failures), 1160 s: 356 passed in 1160.26 s (junit: tests 356, failures 0, errors 0, skipped 0); includes `test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` (TEN-FINAL) PASS at `C`. |
| 11 | ENT-AUDIT-X dry run | `uv run python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --dry-run --output-dir .tmp/proof/IIS-W0-05/run2/ent-audit-selection` | 2 | selection evidence only (not a PASS): `INCOMPLETE`, planned 31, executed 0, skipped 31 (dry run is non-certifying); selection includes ENT-A-PRD-01, TEN-IDENTITY, ENT-A-DOC-01, 14 `TEN-*` and 8 `VBN-*` checks (including VBN-INVENTORY-DRIFT), 9 `ENT-A-*` |
| 12 | ENT-AUDIT-X certifying run | `.venv/Scripts/python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha R --output-dir .tmp/proof/IIS-W0-05/run2/ent-audit` via `igx_bounded` | 0 | PASS, 854 s: `certifying_run=True`, status PASS, executed 31 of 31, skipped 0, failed 0; coverage label PARTIAL; ENT-A-PRD-01 exit 0 (`application production gates: OK`, 212 s); TEN-IDENTITY exit 0 (`1 passed in 30.36s`); ENT-A-DOC-01 exit 0; VBN-INVENTORY-DRIFT exit 0; `current_sha` `4c411534c34026c421952edd46018343e627ba61`. The first attempt (without `qdrant-client`) was BLOCKED on ENT-A-PRD-01 and is not evidence (section 4) |
| 13 | Governance smoke | `uv run python -m scripts.governance.igx_gov ticket --profile smoke` | 0 | PASS: `ci-smoke` PASS. Executed once at `C` (1914 passed, 45 deselected, 1 warning in 358 s, job 376 s); the final invocation reported `smoke pytest: reused evidence 83c48e90a1cc (tree 7f359896...)`, NOT executed in that run (5.2 s) |

A4 SKIPPED evidence: `R..C` changes 49 paths, all `.md` (documentation); no contract path, schema, API or code file is in the range, and no `compat` verdicts were supplied; the workflow reports `no contract changes supplied`.

A6 (EVOL-X, row 9): PASS on `R..C`. Disclosure (Amendment 01, A1.4): in `assess_isolation` an escape requires a changed application path and `W` contains documentation only, so the isolation part cannot fail on this range. A6 PASS is therefore **not isolation evidence** for the package; its extension-safety assessment still applies. No `--declared-shared`, no `--authorize-surface`, no waiver.

TEN-FINAL (`test_tx_final_head_q01_final_ready_for_audit`, in the A5 population) passed at `C` in row 10; ENT-A-PRD-01 and TEN-IDENTITY passed at `C` in row 12.

### 5.1 Q01 to Q06 provenance

The repository has no validator for Q01 to Q06; rows 2 to 6 are scripted comparisons and greps made by the producer (logs `q01_q06.log`, `q02_absent.log`, `q03_links.json`, local). They are not a documentary review (section 8). Rows 2, 3 and 7 to 8 were rerun at this `C`. Rows 5 and 6 (Q04, Q06 greps and reads) were not repeated: `git diff --stat` between the run1 `C` and this `C` over `W` shows only the six line-ending-only files of PR #1767 (`DOCUMENTATION_MAP.md` and five architecture documents; 194 lines each way, CR removal), so the content they read is unchanged; their results are carried over from run1 and labelled so here.

## 6. EVOL-X manifest proposal for `C` (status NOT_ACCEPTED)

| Field | Value |
|---|---|
| Status | **NOT_ACCEPTED**. Not accepted by the competent Operator, not independently reviewed, not materialized, never passed to `--baseline`. D3 is an instruction to prepare it, not an acceptance. |
| Path | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_CANDIDATE_C_EVOLX_BASELINE_MANIFEST_NOT_ACCEPTED.json` |
| Schema | `evol_baseline_manifest.v1` (`AcceptedBaselineManifest`, `testing_support/change_safety/contracts/verdicts.py`) |
| Bound candidate | `accepted_at_sha` = `4c411534c34026c421952edd46018343e627ba61` (`C`) |
| Digest (SHA-256 of the file bytes) | `20b2fc68e3cabfbf5d43fffdade91acf50afcf5b863a2592576ee4504ab481db` |
| Git blob id of the file | `f38487f786dce7e13391037fff4b9c2b249ee77c` |
| Mechanism | `build_closed_world_inventory(source_commit_sha=C)`, `compute_actual_digests`, `build_baseline_manifest` (the functions used by `evol_x_change_workflow.py`); not the `--write-baseline` option. The file is the JSON of the manifest object, written with LF line endings and one trailing newline. Two generations gave the same bytes. |
| T1 to T9 | `graph_digest` `6072a6ff0bdd30a66c3eb396aeba23166d1cec964dd4c090e19084fb84b534fe` and `inventory_digest` `98505b4a83dcaa5a6939b1fc797a81d22dd2a8a7a86e81750120a90a43a65560` (both equal to the A3 and A5 outputs of the row 9 run); `ruleset_version` `ruleset.v1`; `extractor_digest` `bca317124b0a158f7b3339558ddd95e82bbc90d3ab6cb1a8a63fe8e924f3648c`; `selection_policy_digest` `a643ca567d5214278634d64ee2acd7de238ddb46ad5a2412c8da98fc3cdb6e87`; `vl3_manifest_digest` `9dc275e75c609f52d292498c8955fa89f1102ce6e0b7f5d6caffb076413f103d`; `owner_rules_digest` `4075f2d67385fb63baae11df08972b7bd145debdbb863b1b961a2054b7763734`; `exclusion_register_digest` `95fbd94bc239e9e6c61d016970db4c92f569074db88c957aa48855ffdf06e9cd`; `frozen_core_registry_digest` `dbbf88628ac91929a988b956aabbfb0cd8be411f99b546b451c007282189017b` |
| Scope | Qualification of the exact candidate `C` only. Not authority to replace any global EVOL-X baseline; no global baseline is promoted. A self-comparison of this manifest is not evidence of qualification (Amendment 01, Phase B). |

Differences against the superseded run1 manifest (candidate `5335544372b4`, digest `578bd8ec096e...`): only `accepted_at_sha`, `graph_digest` and `inventory_digest` changed; the other digests are equal. That superseded manifest is replaced in this PR (one manifest file only) and is not to be accepted. That earlier proposal grants nothing here.

The manifest is committed in this records PR as data only. The materialization step (section 7) must copy the accepted bytes under a name and path chosen by the Operator-authorized step; nothing in the repository reads this file.

### 6.1 Q05 history

The first attempt (section 9) failed Q05 with 16 carriage-return findings in six paths of its `T`. They were removed by the LF-normalization PR #1767 (merge `dd7b0c069`), which is `T` of this record. At this `C`, `git diff --check R C` exits 0 (row 8). The producer did not weaken the check.

## 7. Remaining steps (not done here, none claimed)

Order per Amendment 01 A1.5 steps 6 to 8, adapted per section 2:

1. Independent review of the NOT_ACCEPTED manifest of section 6 and of this record by the independent-quality-auditor session of D4 (a party other than this producer): candidate scope, qualification, changed digests, evidence integrity, the constructed base `R`, and the superseded attempt (section 9).
2. Operator acceptance (D3): the competent Operator names the manifest digest and `C`. Until then the manifest stays `NOT_ACCEPTED`. This record is not an acceptance.
3. Materialization of the accepted manifest (not via `--write-baseline` as a substitute for authorization), rerun of EVOL-X at the same `C` with `--baseline`, and a real A8 PASS with all other mandatory stages satisfied. No global baseline.
4. Canonical `quality_gate` checkpoint, independent pre-publication review, push, remote SHA verification (replaces the retired `ready_for_audit` transition).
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
- Environment: Windows, CPython 3.12.11 via `uv`, `uv sync --extra dev-ci --extra vector-qdrant --frozen` in the candidate worktree. `IGX_OPERATOR_HEAVY_TESTS` was not set in the producer's process (a command may not set it); the pytest admission guard admitted the A5 run as named node ids, the other runs went through their own CLIs. No xdist.
- The governance smoke final invocation is a reuse of evidence recorded for the identical tree in the same session (row 13).
- The qualification covers the tree `7f359896fb496b71690e6f2dbb63d80971bceb4c` (`T`). Later `development` commits are not covered.
- Local proof logs are under `.tmp/proof/IIS-W0-05/run2/` of the candidate worktree and are not committed; this record carries their results.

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
