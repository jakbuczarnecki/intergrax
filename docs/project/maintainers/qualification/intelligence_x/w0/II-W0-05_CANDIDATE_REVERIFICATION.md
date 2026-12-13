# II-W0-05 re-verification at the candidate baseline (IIS-W0-05)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-05, "Main architecture documentation"; C-DOC / V-DOC; X-10, X-15, X-23, U-03, U-09).

Expected class: EXTENSION_REQUIRED. This record does the producible documentary work for a new II-W0-05 candidate at the current baseline and states exactly what is still open. It does not change any register status, closure, gate, owner acceptance, baseline acceptance or qualification status (all Operator-reserved), and it issues no G6 verdict. All PASS results below are producer results, not an independent review.

## 1. Candidate identity

- Baseline: `origin/development` = `4d3accabf33443598ca18034ebb552ca86145bee` (2026-12-12). The record branch `iis-w0-05-candidate` is based directly on it.
- Checked tree: the baseline tree plus the two changes of this branch (this record and one link correction in `docs/project/technical/guides/IDEAL_HARNESS_AI_ARCHITECTURE.md`, section 6). Blob readings are `git rev-parse origin/development:<path>`, so they read the baseline.
- Register row (read only, `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` line 62): `II-W0-05 | T-IGX-079-E | in_progress`, documentary publication `57e8bf769a53c2858b49a48702103c0855625f67` (ancestor of the baseline), Phase A documentary PASS at candidate `a57ca1ede3efa43fc28da15f33da959bcebbbed7` (exists as an object, not an ancestor of the baseline: it was a qualification candidate, not merged), Phase B proposal `NOT_ACCEPTED`, candidate `6ae8b58b6f394313f84be8af25a6b374069ef754` not pursued (an ancestor of the baseline; its content reached `development` as the 2026-11-30 documentary correction), formal G6 `NOT_REACHED`. Not edited.
- Amendment 01 status: `PLAN_T-IGX-079-E.md` line 530 states that Amendment 01 is "effective only after the Operator approves the new plan digest". No such approval exists (digest approval was never given and the mechanism was retired by PR #1345, below). By its own terms Amendment 01 is therefore **not in force**. Its A1.3 (range) and A1.5 (qualification order) are cited in this record only as the content of a proposed route, never as the governing route. Re-adopting it or choosing a replacement route is an Operator decision (section 9, item 1).
- Authority wording: the register still says "authority M-005". `governance/mandates/` no longer exists: PR #1345 (`cd6ee42f7`, 2026-12-09) retired mandates, per-task tickets, plan approvals, `Ref:` checks and the digest/lifecycle validators. See section 3, row 1.

## 2. Pin table and drift judgements

Pins come from the register `II-W0-05_DOCUMENTATION_ADOPTION_REGISTER.md` (49 core paths, 137 record-only paths, "Candidate blob" column) and from `PLAN_T-IGX-079-E.md` (protected blobs). Compared with `git rev-parse origin/development:<path>`.

### 2.1 Protected and record blobs

| Pin | Pinned blob | Blob at baseline | Status | Judgement |
|---|---|---|---|---|
| Architecture hub (D1) | `c89c4ccb9e253108de70b126c62c1c206063ab83` | same | UNCHANGED | Intact. |
| Master Roadmap (D2) | `ce7d248cd43fe2dace182fb6eedf7cdc65b82622` | `03ed43dc12f3c6d1a73e97f6ef26178f50cfd841` | DRIFT | Whitespace-ignored: +5/-4 lines. Header status ("ratified under OD-INTELLIGENCE-01"), the section 5.2 sentence that the Operator opens every GATE-II-* gate, and one non-structural note after the section 8 table, from T-IGX-079-G (`0aed16933`, `a1430c7b4`, 2026-12-04). Section 10 (environment readiness) is byte-identical to the pinned blob. The register evidence-refs line still names the pinned D2 blob; the register and the plan still call D2 "protected". Historical, not an invented fact; the drift is authorized and closed (T-IGX-079-G). |
| Unified Execution Architecture | `dc99950e58d77e48fa390527909b13c50ec8632d` | same | UNCHANGED | Intact (CRLF, see section 4). |
| Register of this package | `9a9f36a477159da67f3f22b215beb1692a827639` (at `57e8bf769`) | `69549cc2827dc479716a0e069bd7315af4fea1d4` | DRIFT | One line: a typo fix of an abbreviated blob (`9a2e8cc` to `a9a2e8cc`). Related to the accepted II-COR-02 (D4 BEL removal) correction at `6ae8b58b6` (ticket `governance/tickets/T-IGX-079-E.md` line 161), which produced the register content now on `development`. |
| Environment trial specification | `62da1b48cb0b3df3b9cbe4651ba7c8f73d0c00fe` (at `57e8bf769`) | `25ca770f63e3612a809dcc4f44e9fc2efe64455c` | DRIFT | One line: the relative link to the Master Roadmap gained one `../` (it was one level short in the publication); the target now resolves. This is the accepted II-COR-01 (D5 link depth) correction at `6ae8b58b6` (ticket line 161; the checkpoint at line 163 repeats it), which reached `development` after the publication. |
| Plan | `409fcd2b2c3d59389650979dbf844472640515fd` (at `57e8bf769`) | `66e486492e34086984aa1df2487335eaf7f9b205` | DRIFT | +78 lines: Amendment 01 (new candidate after T-IGX-150-A); not in force (line 530, no digest approval). |

### 2.2 Register paths

| Set | Paths | UNCHANGED | DRIFT | Absent as recorded |
|---|---|---|---|---|
| Core inventory (49) | 49 | 22 | 27 | 0 |
| Record-only (137) | 137 | 103 | 30 | 4 (`ABSENT_AT_BASE`, still absent: `maintainers/plans/` ENTERPRISE_RUNTIME_INTELLIGENCE, RECOVERY_AND_COMPENSATION, ENTERPRISE_RELIABILITY_LAYER, DIAGNOSTICS) |

Reproduction (per path, from the register candidate blob `<cand>` and the baseline): `git rev-parse origin/development:<path>` to compare; `git diff -w --ignore-space-at-eol --numstat <cand> origin/development:<path>` for the line counts; `git log -1 --format='%h %s' origin/development -- <path>` for the latest commit. The tables below are the output for every drifted path (27 core, 30 record-only; the 4 `ABSENT_AT_BASE` paths are not listed).

#### Core drifted paths (27)

| Path | Latest commit | Subject | -w diff vs pin |
|---|---|---|---|
| `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` | `fc245b35c` | governance: migrate INTELLIGENCE-X tickets to M-005 and reconcile register (T-IG | +43/-16 |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | `a1430c7b4` | Apply review wording fixes to T-IGX-079-G master plan amendment | +5/-4 |
| `docs/project/architecture/intergrax_runtime_architecture.md` | `e67a3eab2` | Make delivery specifications the only scope source in the remaining instructions | +4/-4 |
| `docs/project/architecture/ARCHITECTURE_OVERVIEW.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +6/-28 |
| `docs/project/architecture/PLATFORM_FOUNDATION.md` | `e568efca3` | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686) | +10/-2 |
| `docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md` | `9d08f4d73` | docs: fix broken relative links in two architecture documents (AFS) (#1405) | +1/-1 |
| `docs/project/technical/DOCUMENTATION_MAP.md` | `48155c999` | Add the canonical delivery-specifications directory and execution rule (#1384) | +6/-4 |
| `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `b39bc8766` | AFS-W2-03-P4: remove the unlinked independent-audit claim for HARNESS-QINF-01 (# | +166/-83 |
| `docs/project/architecture/ORCHESTRATION.md` | `e568efca3` | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686) | +2/-0 |
| `docs/project/architecture/NEXUS_EXECUTION_FLOW.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +11/-9 |
| `docs/project/architecture/REASONING_AND_COGNITION.md` | `e568efca3` | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686) | +6/-0 |
| `docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md` | `b52de7ba5` | ECS-S3-09: close the rejected and unverified W4 accounting rows (#1661) | +3/-1 |
| `docs/project/architecture/TOOLS.md` | `ffe69d00e` | docs: point architecture documents at existing code paths (AFS-D1) (#1398) | +8/-7 |
| `docs/project/architecture/SKILLS.md` | `e568efca3` | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686) | +23/-21 |
| `docs/project/architecture/CONTEXT_ENGINEERING.md` | `e568efca3` | ECS-S5-27-DW2: doable-work evidence for ten Campaign B findings (#1686) | +2/-0 |
| `docs/project/architecture/LLM_ADAPTERS.md` | `b37db1abf` | AFS-W2-03: correct stale documentation behind open debt-register rows (#1671) | +3/-3 |
| `docs/project/architecture/DECISION_SYSTEM.md` | `2c372ddcf` | fix: bind a durable decision-finalization store in strict hosts (M-002, NT-ROW-1 | +2/-0 |
| `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` | `2f3a84802` | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | +7/-7 |
| `docs/project/architecture/AUTONOMOUS_WORK.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +7/-7 |
| `docs/project/architecture/GOVERNED_EXECUTION.md` | `9c7b56a63` | fix(governance): refuse a strict post-run accept follow-on before any provider c | +4/-0 |
| `docs/project/architecture/OBSERVABILITY.md` | `488b5a112` | test: require cited code paths in four architecture documents to exist (AFS-D2)  | +9/-9 |
| `README.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +208/-237 |
| `docs/project/overview/WHY_INTERGRAX.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +5/-5 |
| `docs/project/community/PUBLIC_DOCUMENTATION_MAP.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +7/-8 |
| `docs/project/capabilities/README.md` | `e67a3eab2` | Make delivery specifications the only scope source in the remaining instructions | +2/-2 |
| `docs/project/capabilities/architecture/SCENARIO_FACTORY.md` | `152fbb8be` | docs(sfx): accept Scenario Factory roadmap and cut over single source of truth ( | +4/-1 |
| `docs/project/capabilities/plan/SCENARIO_FACTORY.md` | `3f483b7f7` | ECS-S3-09: remediate the 48 dispositions rejected by the independent verificatio | +13/-10 |

#### Record-only drifted paths (30)

| Path | Latest commit | Subject | -w diff vs pin |
|---|---|---|---|
| `docs/project/maintainers/plans/ADAPTIVE_HARNESS_INTELLIGENCE.md` | `2f3a84802` | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | +5/-5 |
| `docs/project/architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` | `2f3a84802` | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | +5/-3 |
| `docs/project/architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` | `2f3a84802` | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | +32/-30 |
| `docs/project/architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +10/-10 |
| `docs/project/architecture/satellites/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +48/-48 |
| `docs/project/architecture/satellites/AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +5/-5 |
| `docs/project/architecture/satellites/CODE_CRAFT_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +13/-13 |
| `docs/project/architecture/satellites/CONTEXT_ENGINEERING_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +15/-15 |
| `docs/project/architecture/satellites/ELASTIC_CAPACITY_AND_SCALING_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +20/-20 |
| `docs/project/architecture/satellites/LLM_ADAPTERS_audit_register.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +6/-6 |
| `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +2/-2 |
| `docs/project/architecture/satellites/MEMORY_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +14/-14 |
| `docs/project/architecture/satellites/NEXUS_EXECUTION_FLOW_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +18/-18 |
| `docs/project/architecture/satellites/OBSERVABILITY_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +15/-15 |
| `docs/project/architecture/satellites/ORCHESTRATION_production_gates.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +43/-43 |
| `docs/project/architecture/satellites/REASONING_AND_COGNITION_extended_depth.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +28/-28 |
| `docs/project/architecture/satellites/TOOLS_runtime_config_reference.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +5/-5 |
| `docs/project/architecture/satellites/TOOLS_selection_and_plugins.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +4/-4 |
| `docs/project/architecture/satellites/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md` | `e01fa8458` | docs: close residual broken links and stale code paths in architecture docs (AFS | +22/-22 |
| `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` | `362395718` | docs(roadmaps): split ARCH-FREEZE roadmap into delivery and qualification specs, | +323/-455 |
| `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` | `2f3a84802` | Reconcile AHE and ADAS status registers and 10.x numbering (W1-B05) | +75/-61 |
| `docs/project/maintainers/qualification/platform_domain_completeness/PDC_INDEX.md` | `9f587acef` | ECS-S3-05: owner documentation corrections (DOC_FIX_BY_OWNER) dispositions (#145 | +20/-20 |
| `docs/project/maintainers/qualification/scenario_factory_x/SFX_INDEX.md` | `152fbb8be` | docs(sfx): accept Scenario Factory roadmap and cut over single source of truth ( | +8/-4 |
| `docs/project/maintainers/qualification/platform_domain_completeness/PDC_CLOSED_WORLD_INVENTORY.json` | `b7b6dce70` | AFS-W3G-09: remove Tier-0 imports of intergrax.applications (44 to 0) (#1543) | +26/-2 |
| `scripts/qualification/pdc_x_inventory.py` | `b7b6dce70` | AFS-W3G-09: remove Tier-0 imports of intergrax.applications (44 to 0) (#1543) | +13/-2 |
| `docs/project/overview/AUTONOMOUS_ORGANIZATION.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +8/-0 |
| `docs/project/overview/INTERGRAX_PUBLIC_POSITIONING.md` | `58a8dcd31` | docs: mission-first public README with honest scenario maturity | +7/-7 |
| `docs/project/overview/ROADMAP.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +6/-23 |
| `docs/project/proofs/PROOF_LIBRARY.md` | `56108c26f` | docs: apply independent review corrections to public README and proof docs | +8/-8 |
| `docs/project/proofs/PROOFS.md` | `2993431a4` | AFS-W2-08: docs contract tests, README detail page, LKW proof path and headings  | +6/-6 |

Judgement of the 27 core drifts (whitespace-ignored diffs, `git diff -w --ignore-space-at-eol`; last touching commit read for each):

- The drifts come from later, independent programs (AFS link and code-path corrections `e01fa8458`, `ffe69d00e`, `488b5a112`, `9d08f4d73`; AFS-W2-08 README and docs contract tests `2993431a4`; ECS-S5-27/S3-09 evidence rows; delivery-specification scope rule `e67a3eab2`, `48155c999`; AHE/ADAS status `2f3a84802`; Scenario Factory roadmap `152fbb8be`; ARCH-FREEZE campaign edits to `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, +166/-83, a W0_06_SCOPE document not edited here).
- Adoption markers preserved: in all 27 drifted core documents the count of lines naming Intelligence and the count of `OD-INTELLIGENCE-01` mentions are equal before and after, except the Master Roadmap (`OD-INTELLIGENCE-01` 0 to 3, the ratified header). The pattern "not ratified" occurs in none of them.
- Register, runtime architecture and `DOCUMENTATION_MAP.md` drifts touch Intelligence rows only by link retargeting; the rows remain.
- Residual: `UNIFIED_EXECUTION_ARCHITECTURE.md` line 2 still reads "Integrax Intelligence (PROPOSED)". Its disposition is `DEFERRED_PENDING_AUTHORITY` (architecture-evolution owner), the blob is unchanged, and it is not edited here (its blob is pinned by the II-W0-03 and II-W0-04 records).

The 30 record-only drifts (satellites, AHE/AHI maintainer plans, PDC and SFX indexes, public overview and proof pages, `scripts/qualification/pdc_x_inventory.py`) are link, path and status corrections of other programs; none was in the write-set. Intelligence-related changed lines in them are limited to a removed table row in the AHE plan and a removed Foundation-stem constant line in `pdc_x_inventory.py`; neither changes an Intelligence adoption statement.

## 3. Scope elements: closed or open (spec scope list; register line 62; plan Amendment 01 read as a proposal, not in force)

Evidence is read, not re-established. "Open" means no closure record exists at the baseline.

| # | Element | State | Evidence |
|---|---|---|---|
| 1 | Plan digest | Moot by policy, still open in the register wording | Ticket `governance/tickets/T-IGX-079-E.md`: current digest `dc782b4e15613ff8b9f37ae751ddbb2f2ad989408b6c2472d8cef3ff38528002`, approval never given; earlier digest `b4016334...` approved 2026-11-28 is superseded. Register: "none needed under M-005". PR #1345 retired mandates, plan approvals and `plan_digest.py`; the Q07 plan commands `plan_digest.py`, `verify_plan_approval.py` and `verify_ticket_lifecycle.py` no longer exist (exit 2 in section 5). The register still names M-005 as authority and the R2 annex digest mismatch of U-03 is "not reconciled". Needs an Operator decision on the recorded authority and status wording. |
| 2 | EVOL-X A8 | Open | Plan Amendment 01 (not in force; proposed route) A1.5 step 6: would need a new candidate-scoped manifest, independent review, competent acceptance naming its digest and the candidate SHA, then A8 PASS. The Phase B proposal is `NOT_ACCEPTED`. The owner acceptance recorded under checkpoint `II-W0-05-PHASE-B-5-8-01` binds only `6ae8b58b6` (not pursued) and transfers nothing (ticket, A5 checkpoint). |
| 3 | TEN-IDENTITY | Open | Not part of the A5 population, never run at a new candidate; the earlier pass at `20cfb16b8` does not transfer (ticket). Baseline diagnostic only (section 5, row 17). |
| 4 | TEN-FINAL | Open | Failed at `6ae8b58b6` (A5: 352 passed, 2 failed, `test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit`; cause long paths, remedy T-IGX-150-A). Baseline diagnostic only (section 5, row 16). |
| 5 | ENT-A-PRD-01 | Gap fixed outside the program; consumed here; the candidate pass is open | U-09 (spec 1.5): outside the program. The fix is in `development`: `29b399884` (qdrant-client install and gate embedding provider) and the governance tier job `vector-qdrant` extra (PR #1073). Diagnostic: the gate fails in a default environment and passes with `--extra vector-qdrant` (section 5, rows 17 to 21). A pass at a new candidate is still required under any route (Amendment 01 A1.5 step 4 proposes it; not in force). |
| 6 | T-IGX-150-A prerequisite | Closed (verified) | `gh pr view`: PR #1073 `fix: long P03 evidence paths and qdrant extra in the governance tier job (T-IGX-150-A)` MERGED 2026-12-07T15:50:43Z, merge `a0ab4a8f9392152e328e05f4c4883b13f99df86d`; PR #1080 merge `01c504badf3b8a99a8d95f8e0a04e3f364654dd0` (independent review PASS); PR #1110 merge `d0a639c90ce7412b8870b05c34f00ad1ff63b6af` (open full-run item recorded). All three are ancestors of the baseline (`git merge-base --is-ancestor`, exit 0). PR #900 (TENANT-X fix, merged 2026-12-05) precedes them. The register blocker "T-IGX-150-A not merged" is stale. |
| 7 | New-candidate baseline | Open | Proposed by Amendment 01 A1.3 (not in force, so not a governing route): `T` = a `development` tip chosen at freeze time; `R` (adoption paths reset to the pre-adoption reference `4aae44a76`) and `C` (paths set back to `T`) on a dedicated branch; proof that `C^{tree}` equals `T^{tree}`. Not built: choosing the route (re-adopt Amendment 01 or a replacement), freezing `T` and authorizing the heavy qualification runs are Operator decisions (section 9). This record is a documentary re-verification at the baseline, not that candidate. |
| 8 | Independent qualification | Open | Ticket "Review: Pending". This record's own review: PENDING (section 10). |
| 9 | G6 | Open, Operator-reserved | Register: `formal G6 NOT_REACHED`. |

## 4. Reconciliation of chapter 14, T-IGX-079-A findings, README scope and EOL drift

Chapter 14 inventory (plan lines 82-290): 49 core plus 137 record-only paths, all pinned in section 2.2; the plan's 50-path write-set is the 49 core paths plus the promoted qualification index path.

- T-IGX-079-A: the plan proposes narrowing its `docs/`-wide scope to the enumerated write-set and keeps its lifecycle as `in_progress`. Closing or superseding it needs separate authority, and per-task tickets no longer exist after PR #1345; nothing is changed here.
- README scope: `README.md` line 405 reads "Architecture and Master Roadmap ratified (OD-INTELLIGENCE-01) - complete runtime implementation and qualification not established; W1 NOT_AUTHORIZED", with the three canonical links; they resolve. README drifted +208/-237 lines (AFS public README rewrite); the Intelligence row survived. No global PROPOSED to RATIFIED replacement occurred: the only "Intelligence ... PROPOSED" line in the 49 core paths is the deferred UEA line (section 2.2).
- EOL drift: of the 182 paths present at the baseline, `git ls-files --eol` reports 172 LF, 6 mixed (CONTEXT_ENGINEERING, ORCHESTRATION, PLATFORM_FOUNDATION, REASONING_AND_COGNITION, SKILLS, SFX-MASTER-PLAN) and 4 CRLF (`UNIFIED_EXECUTION_ARCHITECTURE.md`, `DOCUMENTATION_MAP.md`, `MCP_SERVER_X_INDEX.md`, `scripts/qualification/pdc_x_inventory.py`). The register (F-W0B-23) records "no mass EOL conversion". Converting would rewrite whole files and break the blob pins carried by the II-W0-01 to II-W0-04 records (UEA), so no EOL edit is made. For the 3 other CRLF files (`DOCUMENTATION_MAP.md`, `MCP_SERVER_X_INDEX.md`, `scripts/qualification/pdc_x_inventory.py`) and the 6 mixed-EOL files the grounds are the same F-W0B-23 ("no mass EOL conversion") plus churn risk: a conversion rewrites every line of the file, changes its blob, obscures the real drift in the diffs of section 2.2, and (for the three documents and the script) touches paths other programs own or pin (`pdc_x_inventory.py` is a script outside the plan write-set). Disposition: recorded drift, no change.

## 5. Procedure (commands and exit codes)

Run in the record worktree on the baseline tree plus the section 6 edit. Exit codes as observed. Helper scripts (pin comparison, link and anchor check) live in the session scratchpad and are not committed; their logic is described in 5.1.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `git fetch origin development`; `git rev-parse origin/development` | 0 | `4d3accabf33443598ca18034ebb552ca86145bee` |
| 2 | `gh pr view 1073`, `1080`, `1110` (state, mergedAt, merge commit) | 0 | MERGED, 2026-12-07, merge commits in section 3 row 6 |
| 3 | `git merge-base --is-ancestor <merge commit> 4d3accabf` for `a0ab4a8f9`, `01c504bad` (#1080) and `d0a639c90` (#1110), re-run at review | 0, 0, 0 | all three are ancestors of `4d3accabf` |
| 4 | pin script: `git rev-parse origin/development:<path>` for the 186 register paths | 0 | section 2.2 counts |
| 5 | `git diff -w --ignore-space-at-eol --numstat/-U0 <pinned> <current>` for the 57 drifted paths | 0 | section 2 judgements |
| 6 | `git ls-files --eol -- <182 paths>` | 0 | section 4 |
| 7 | link and anchor script over 54 canonical files (5.1), before the edit | 1 | 8 broken file targets (one record placeholder), 41 broken anchors |
| 8 | the same, after the edit and with this record present | 1 | section 5.1 final numbers |
| 9 | `uv run pytest tests/unit/docs/test_architecture_links.py tests/unit/docs/test_architecture_residual_guards.py tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py -q` (first attempt with `-p no:cacheprovider`) | 4 (config error, `cache_dir`; no test ran) | not evidence |
| 10 | the same three files without that option | 0 | 15 passed |
| 11 | `uv run python scripts/docs/check_docs_domain_pairs.py` | 0 | `OK (23 domain pairs; 8 feature pairs)` |
| 12 | `uv run python scripts/qualification/pdc_x_inventory.py --check` | 0 | `365 items, 0 UNMAPPED, anchors resolved` |
| 13 | `git diff --check` | 0 | clean |
| 14 | `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-E.md`; `verify_ticket_lifecycle.py` | 2 | file not found: validators retired by PR #1345 (stale Q07 commands) |
| 15 | `git grep -l` for the validator names in `*.py` and `*.yaml` | 1 (no match) | no code or policy references the retired validators |
| 16 | `uv run pytest tests/qualification/tenant_x/test_tenant_x_final_current_head.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_01.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ten_identity.py -q` (default environment, no semantic flag) | 0 | 1 passed (TEN-FINAL head test), 2 skipped (ENT-A files need `ENT_AUDIT_X_SEMANTIC=1`), 157.73 s |
| 17 | `ENT_AUDIT_X_SEMANTIC=1 uv run pytest <ENT-A-PRD-01 file> <TEN-IDENTITY file> -q -m ent_semantic_gate` (default environment) | 1 | 1 passed (TEN-IDENTITY), 1 failed (ENT-A-PRD-01), 63.14 s |
| 18 | `uv run python scripts/gates/check_application_production_gates.py` (default environment) | 1 | legal, local_workspace, research: `Qdrant integration requires qdrant-client` |
| 19 | `uv sync --extra dev-ci --extra vector-qdrant --frozen` | 0 | environment of the plan A1.5 |
| 20 | `uv run python scripts/gates/check_application_production_gates.py` (with the extra) | 0 | `application production gates: OK` |
| 21 | `ENT_AUDIT_X_SEMANTIC=1 uv run pytest <ENT-A-PRD-01 file> -q -m ent_semantic_gate` (with the extra) | 0 | 1 passed, 224.70 s |
| 22 | tier check of the changed paths | not run | `igx_gov tier` is not allowed to a sub-agent (hook). Manual check: `governance/merge_policy/protected_paths.yaml` has no entry for `intelligence_x/w0/` or `technical/guides/`; `igx_gov prepush` classifies the diff |

Rows 16, 17, 21 are diagnostics at the baseline in a worktree, not qualification evidence for a candidate: no clean checkout of a frozen candidate, no accepted manifest, no EVOL-X run, not bound to `R..C`. Their only use is to show that the TEN-FINAL long-path failure did not recur at the baseline and that the ENT-A-PRD-01 failure depends on the `vector-qdrant` extra (U-09, consumed).

### 5.1 Link and anchor check

The repository has no markdown link checker with anchor support. Existing tools check local file existence only: `tests/unit/docs/test_architecture_links.py` (two documents), `tests/unit/docs/test_architecture_residual_guards.py` (every architecture and capability document; row 10) and the public-docs contract tests; `check_docs_domain_pairs.py` checks pairs. Neither covers `docs/project/technical/guides/` (where the broken link of section 6 sat) or anchors. The scratchpad script therefore checks, for 55 files (the 49 core paths, the INTELLIGENCE_X index and two matrices, the register, the trial specification and this record): inline and reference links outside code fences and inline code; targets resolved relative to the source; anchors compared with a GitHub-style heading slug. Final run (this record included):

- files read 55; local links 2948; external links not followed 42.
- Resolved: 2561 file targets, 340 anchors.
- Broken file targets: 5, all in `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` (lines 405, 840, 903, 1022 twice): files removed by governance retirement (`governance/agent-control-plane/task_lifecycle.yaml`, `governance/tickets/README.md`, `.cursor/rules/intergrax-test-process-budget.mdc`, `docs/project/technical/adr/README.md`). That plan is an external program plan: spec Excluded, not edited.
- Broken anchors: 42 in total (41 in 16 architecture documents, plus the guide's `#54-...` anchor, section 6), for example `#16-canonical-ownership-matrix` in UEA (heading is now section 22), `#evidence--proof` in RAG, `CODE_CRAFT.md#codecraft-safety-boundary`, `UNIFIED_EXECUTION_ARCHITECTURE.md#24-architectural-invariants-uea-inv`, and section anchors into `maintainers/plans/` documents. Full list reproduced by the script; each belongs to a domain document owned by other programs.
- Origin check: for every broken target the same link text occurs in the pre-adoption blob at `4aae44a76`, so none was introduced by the II-W0-05 package. The 5 ASF-SEF file targets were valid at the publication and broke when PR #1345 deleted the files (2026-12-09); only their link text is older. The 42 anchors are stale heading references older than the package. The register's link table (lines 467 onward) covers introduced and modified links only and is consistent with this result.
- The adoption links themselves hold: the three canonical documents, `README.md` line 405, `DOCUMENTATION_MAP.md`, `capabilities/README.md`, `PUBLIC_DOCUMENTATION_MAP.md` and the trial specification have 0 broken targets.

The script exits 1 because of the above; exit code 1 is the true result of the whole set, not of the adoption delta.

## 6. Edits made to canonical documents (complete list)

1. `docs/project/technical/guides/IDEAL_HARNESS_AI_ARCHITECTURE.md`, line 848: two relative link targets `architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` changed to `../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` (the source is two directories below `docs/project/`). Pure path correction; link text and meaning unchanged; file is LF; the file is in the plan's write-set (`STATUS_RECONCILIATION`). After the edit the file target resolves; the anchor `#54-adaptive-harness-intelligence-ahi--l4-runtime-addendum` still does not (no such heading exists), and is left because choosing a replacement heading is a semantic decision for the document owner.

No other canonical document was edited. Deliberately not edited: all 42 broken anchors and the ASF-SEF plan links (owned by other programs; the anchor fixes would retarget section numbers, a semantic choice), UEA (deferred, pinned), the register and ticket (status), the Master Roadmap (protected), EOL (section 4).

## 7. Duplicate WBS and duplicate semantics

- Package IDs: six tracked files carry all 69 packages as table rows: the Master Roadmap (sole canonical WBS per plan), the delivery specification (declares itself the canonical task source and says other lists are historical or derived), the requirement trace, the execution register (status only, no titles), `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` ("orchestration aid, non-normative; the master plan wins") and the `w1/II-W1-01_INVENTORY.md` baseline candidate (read-only).
- Consistency: 69 Master Roadmap headings; the execution plan and the requirement trace carry 69 titles each, 0 mismatches against the headings (normalised comparison). The register has no title column (ticket and status columns only). No second WBS is declared.
- Other duplicate semantics: the environment trial families in the trial specification are the five rows of Master Roadmap section 10 (section 9). No second definition of EXIT-W0, FOUNDATION-ACCEPTED or a gate was found in the checked files; the register keeps all gates `NOT_REACHED`.

Producer result: PASS (documentary), limited to ID and title comparison and declared roles.

## 8. Oracle results

Producer results; neither is a runtime proof or an independent review.

- Positive oracle ("canonical paths and SSOT links agree, historical evidence is intact, plan approval is explicit"): PARTIAL. Paths and SSOT links agree for the adoption links (section 5.1). Historical evidence is intact: D1 unchanged, D2 drifted only by the authorized T-IGX-079-G amendment with section 10 unchanged, every cited publication and candidate commit is an ancestor except `a57ca1ede` (object present, never merged). Plan approval is not explicit: the current digest was never approved and the mandate that replaced approval is retired (section 3 row 1); this record does not supply an approval.
- Negative oracle ("reject stale links, duplicate WBS, invented approval, unapproved writes or treating plan preparation as environment qualification"): NOT SATISFIED over the canonical set: the link check exits 1 with 5 broken file targets and 42 broken anchors (section 5.1), so "reject stale links" is not met for the set. It holds only over the adoption delta (links introduced or modified by the package: 0 broken). The 5 `ASF-SEF-MASTER-PLAN.md` targets broke when PR #1345 deleted their target files (2026-12-09), after the publication; only the link text is older. The 42 anchors are not in the adoption delta (their link text is in the pre-adoption blob `4aae44a76`); 1 file-link pair was fixed (section 6). Overall negative-oracle result: PARTIAL. Duplicate WBS: none found (section 7). Invented approval: none made here. Unapproved writes: two files changed (section 6, this record). Authority: the Operator's order for IIS-W0-05 and the delivery specification (task block IIS-W0-05: documentary correction within scope; Excluded covers only semantic edits to external plans). The guide path is inside the register write-set with role `STATUS_RECONCILIATION` (adoption register line 28). Environment qualification: the trial specification states "no trial execution, ENV-QUALIFIED not declared, W1 NOT_AUTHORIZED"; nothing here changes that.

### 8.1 Environment trial specification re-verification

Read in full (94 lines) against Master Roadmap section 10 at the baseline (section 10 byte-identical to the blob it cites, section 2.1):

- Five trial families, observable acceptance and hard failures match section 10 row by row. Differences in wording only: family 1 is named "Bounded documentation fixture" (section 10: "Bounded documentation / code fixture") and "Any bypass" appears as "Bypass" in family 4.
- Plan contract fields (plan lines 362-376): disposable workspace and immutable `BASE_SHA`, permitted scope and prohibited writes, fixture per family, task, oracle, hard failures, evidence format (`.tmp/proof/<trial-id>/`), resource and time budgets locked by II-W1-07, separation of document-only preparation from executable qualification (header status and "Negative declarations"), thresholds not invented at W0. All present.
- Cross-reference check against the specification: thresholds and samples are locked by IIS-W1-07 and ENV-QUALIFIED is recorded by IIS-W1-08 (spec lines 126, 421-425); the trial specification names "II-W1-07" as refinement owner, consistent with section 10.
- Observations (no edit): (a) Trial 1 requires "one permitted link-validation command"; the repository has no command that validates links and anchors (section 5.1), so IIS-W1-07 must name one. (b) Section 10's rule that a harness or material permission change requires a risk-based recheck is not restated in the trial specification; the delivery specification states it (line 1361). (c) The file starts with a UTF-8 byte order mark (F-W0A-44 class).

Producer result: PASS (documentary).

### 8.2 Regression and risk/rollback

- Spec Regression: the existing documentary checks run on the branch tree stay green: `test_architecture_links.py`, `test_architecture_residual_guards.py` and `test_p6r_feature_docs.py` 15 passed (exit 0), `check_docs_domain_pairs.py` exit 0, `pdc_x_inventory.py --check` exit 0, `git diff --check` exit 0, the pre-push gate exit 0. No runtime or product file changed. Result: PASS (documentary).
- Risk/rollback: risk is limited to a new record file and one corrected link target. Rollback is `git revert` of the single commit of this change; no data, status, gate or policy is touched, so nothing else needs undoing. Result: PASS (no residual risk).

### 8.3 Reviewer verdict

Independent reviewer verdict on this record (relayed by the coordinator): PARTIAL-OPERATOR-BLOCKED. The record is accurate and may be merged as documentation, but merging it does not meet the IIS-W0-05 acceptance: the open elements need the Operator decisions of section 9. No status is changed by this verdict. The formal field below stays unchanged.

## 9. Operator decisions and Operator-tier actions still required

Nothing below is done, claimed or implied by this record.

1. The authority and digest of T-IGX-079-E after PR #1345: the M-005 wording in the register, the U-03 R2 annex digest mismatch, and the status of Amendment 01 (not in force by its own terms, plan line 530). Decide whether to re-adopt Amendment 01 or to choose a replacement route; its `Ref:` trailer and ticket parts also need a ruling, because those mechanisms were retired.
2. Freezing `T`, building `R` and `C`, and authorizing the heavy runs (A5 selected population, 354 nodes; ENT-AUDIT-X affected-change and certifying runs; governance smoke) under the chosen route. These are Operator-mode runs; the sub-agent does not start them.
3. EVOL-X A8: owner acceptance of a new candidate-scoped manifest naming its digest and the candidate SHA (the earlier acceptance binds only `6ae8b58b6`); baseline and owner acceptances (EVOL-X, TENANT-X, ENT-AUDIT-X) are Operator-reserved.
4. The certifying TEN-IDENTITY, TEN-FINAL and ENT-A-PRD-01 runs at `C`, in the environment `uv sync --extra dev-ci --extra vector-qdrant --frozen` (section 5, rows 16 to 21 are diagnostics only).
5. The independent reviewer and qualifier (for this record and for the candidate qualification), a party other than the producer.
6. Formal G6, any change of the II-W0-05 register status, EXIT-W0, and the eligibility of II-W0-06 (it waits for II-W0-05 closure).
7. Owner routing of the 5 broken file targets (`ASF-SEF-MASTER-PLAN.md`, external program plan) and the 42 broken anchors (section 5.1), the UEA `PROPOSED` label (deferred), the stale Q07 validator commands of `PLAN_T-IGX-079-E.md`, and the stale register blocker text "T-IGX-150-A not merged" (section 3 row 6). Whether to amend them is not decided here.
8. Closing or superseding T-IGX-079-A (separate Operator authority).

## 10. Carried accepted limitations and deferred duties

Carried non-blocking, source `II-W0-A_CLOSURE_MATRIX.md`:

- F-W0A-43: premature older-candidate publication; resolved with history preserved.
- F-W0A-44: itemized evidence limitations (BOM and CRLF exports, workspace preservation not independently proven, historical Q07 counts); partially resolved. The CRLF and BOM observations of sections 4 and 8.1 are the same class.
- F-W0A-45: historical non-reconstructable qualification-binding limitation.
- F-W0A-46, F-W0A-47: resolved through immutable Git reconstruction.
- F-W0A-48: resolved through subsequent independent checks.

Deferred runtime duties (X-22): the documentary closure carries no runtime test; runtime and executable verification stays with IIS-W1-04 and IIS-W4-04. Nothing in this record claims it as satisfied.

## 11. Limitations of this re-verification

Comparisons are textual, at one baseline; the 57 drifted documents were judged on changed lines, not re-read in full. The marker check counts lines by pattern. The link script is mine and is not a repository tool; its anchor slug rule approximates GitHub's and may differ on unusual headings. Diagnostics (section 5, rows 16, 17, 21) ran in a worktree with the section 6 edit and are not candidate evidence. Qualification of the new candidate (EVOL-X, A5 population, ENT-AUDIT-X, formal G6) was not run. `igx_gov tier` could not be run by a sub-agent. `origin/development` advances continuously; this record binds to the baseline SHA in section 1 only.

## 12. Independent review: PENDING

A party other than the producer of this record must review it. No review result is claimed here.
