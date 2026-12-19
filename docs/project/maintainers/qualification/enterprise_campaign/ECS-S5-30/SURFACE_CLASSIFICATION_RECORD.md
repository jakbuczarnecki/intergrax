# ECS-S5-30 surface classification record (Campaign C, R16), revision R2

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-30; R16; C-DOC, C-RUN; V-RUN, V-DOC).

Product revision (the one base for the whole classification, unchanged by R1): `5da1f1462bfc8168581bba5ccc2b21e5b0f11160`. `6dad587fa` (PR 1710) and `8120018b3` (PR 1717) are ancestors of it.

R1 corrects the first classification (PR 1726) after the independent verdict NOT ACCEPTED (PR 1729, `INDEPENDENT_VERDICT.md`, not edited). This record was written by the implementer of ECS-S5-30-R1. It is not an independent verification; a separate agent verifies it. Nothing was replayed and no PT-Q gate was run; no qualification status is changed.

## Counting: 18 surfaces

The specification lists 20 tokens. `EBH-5`, `EBH-6` and `EBH-7` are one surface, one id `EBH-5/6/7` in `CAMPAIGN_C_LAYER_IDS` (`intergrax/core/qualification/campaign_c_requalification.py`), so the list yields 18 rows. A test checks that the ids of the JSON equal `CAMPAIGN_C_LAYER_IDS`.

## Method

1. Qualified revision: for each part of each surface the last qualification record naming the revision was found with `git grep`; every revision is verified with `git cat-file -t` (commit) and `git merge-base --is-ancestor <rev> <base>`. R1: every part must name a record (`parts[].record_naming_revision`) or be disclosed in `unbound_parts`; each row has a `binding` strength (STRONG or WEAK, with the reason). A WEAK binding cannot carry `NO_PRODUCT_DELTA`.
2. Path set: gate files tracked at the base (a regex per surface); the imports and path string literals of each gate module are resolved to product files or directories; an anchor regex adds modules the gates reach only by behaviour.
3. Delta: `git diff --name-status -M <qualified revision> <base>` over `intergrax`, `agents`, `applications`, `scripts`, `.github`, `tests`, filtered by path-set membership (old or new name).
4. Change kind per path (AST comparison with docstrings removed): `added`, `deleted`, `moved`, `textual`, `behaviour`, `record_text`, `document_read`, `data`. R2: any rename is at least `moved`; a document is `record_text` only when no shipped, copied or read role covers it.
5. R1 `second_level_check` (per row, method stated in the row): import-only resolution one level beyond the path-set files, reporting changed modules the set does not contain. It is report-only: every row with such modules is FULL_REQUAL_REQUIRED, and the checker rejects a lower class on a row with such modules.
6. R1 `witness_check` (rows with a TARGETED witness, and the first-step files of FULL rows): static import closure of the witness files (test imports, product imports; conftest and `__init__` files are deliberately not followed, otherwise any witness would reach what a shared conftest imports; product path literals; a directory reference covers the directory). It lists the behaviour-bearing changed paths the closure does not reach. Reach is a necessary condition only, and a closure does not see directory scans.
7. Class rules, now enforced by `problems()` in the builder (and tested): `NO_PRODUCT_DELTA` needs zero behaviour-bearing changes (`moved` does not count), a STRONG binding and no unreached second-level behaviour changes. `TARGETED_REPLAY` needs a stated mechanical claim, existing witness files whose closure reaches every behaviour-bearing changed path, no open precondition, and a `gate_change_review` when changed gate files sit in the closure. `FULL_REQUAL_REQUIRED` needs an owner task or a stated missing task. No class was lowered for cost.

Files: `build_surface_classification.py` (`--write`, `--check`), `SURFACE_CLASSIFICATION.json` (18 rows, `blockers`), `B2_PATH_CLASSIFICATION.json` (962 paths), `SURFACE_JUDGEMENTS.json` (human input). `--check` recomputes every git-derived part of both JSON files at the pinned base (about 2 to 3 minutes) and fails on any difference.

## Result

Count per class: `NO_PRODUCT_DELTA` 1, `TARGETED_REPLAY` 0, `FULL_REQUAL_REQUIRED` 17, `UNKNOWN` 0. (R0: 1, 3, 14.)

| Surface | Class | Binding | Owner (ARCH-FREEZE task) |
|---|---|---|---|
| TOOL-LIFE-X | FULL | STRONG | AFS-W6-03 (PT-Q08) |
| SKILL-X | FULL | WEAK | missing task (named only as a legacy ref of AFS-W6-13) |
| DIST-SCALE-X | FULL | WEAK | AFS-W6-03 (PT-Q09) |
| TENANT-X | FULL | STRONG | AFS-W6-06 (PT-Q07) |
| CONFIG-X | FULL | STRONG | no surface-level task (FRZ rows by family) |
| GOV-X | FULL | STRONG | no surface-level task (FRZ rows by family) |
| CTRL-X | FULL | STRONG | no surface-level task (FRZ rows by family) |
| TRACE-X | FULL | WEAK | AFS-W6-05 (PT-Q06) |
| STATE-X | FULL | STRONG | AFS-W6-05 (PT-Q06) |
| DUP-X | FULL (was TARGETED) | WEAK | AFS-W6-04 (PT-Q05) |
| COMPAT-X | FULL | STRONG | AFS-W7-07 (CMP-REVAL), with AFS-W2-05 and AFS-W7-05 |
| EBH-5/6/7 | FULL | STRONG | AFS-W6-11 (EBH-7 only); EBH-5 and EBH-6 no surface-level task |
| ROADMAP-REPLAY-X | FULL (was TARGETED) | STRONG | AFS-W6-04 with AFS-W5-02 (PT-PB, Operator) |
| ENT-AUDIT-X | FULL | WEAK | AFS-W6-08 |
| IIAC | FULL | WEAK | AFS-W4-01 and AFS-W4-02 (PT-Q02, PT-Q03) |
| MCP-SERVER-X | FULL | STRONG | AFS-W6-06 (PT-Q07) |
| PDC-X | FULL (was TARGETED) | STRONG | missing task (named only in the legacy refs of AFS-W6-13 and norm N3) |
| CODEOWNERS_DELTA | NO_PRODUCT_DELTA | STRONG | AFS-W7-02 (PT-Q13) binds the zero delta |

AFS-W6-13 requires 10 of 10 predecessors CLOSED, SKILL-X and PDC-X among them. No AFS task (W6-03, 04, 06, 08, 11; W7-02 is the FREEZE certifying run and names neither) audits SKILL-X or PDC-X: that task is missing, and it is stated as missing in the rows.

Delta counts per surface (changed paths by kind, commits, gate files changed) and the second-level results are in `SURFACE_CLASSIFICATION.json`; they are not repeated here so that one source stays authoritative.

## R1 findings: what changed and what did not

| Finding | What changed | What was not changed, and why |
|---|---|---|
| F1 PDC-X | TARGETED_REPLAY to FULL_REQUAL_REQUIRED. The three replay files import no product module (verified with `git grep`); the claim rests on about 200 gates in `tests/qualification/pdc_x` (161 import product modules), 60 changed and one was added. Test functions: 12 removed, 19 added (1017 to 1024). Removed with no equivalent: six ticket-section tests of `d5_repair/test_d5r_promotion_and_gate.py` (target `governance_authorization` no longer exists; the mechanism became subject and trusted-source binding; partial coverage only in `tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py`). Replaced by a different assertion: `xd08_gate_script_authorizes_only_from_a_governance_ticket` (now ignores an approval written into the checked tree), the default call-link stability test (now: a reference without a call id is refused). Equivalent: three `exactly_85_checks` renamed `exactly_91_checks`, the 1.0.1 history test replaced by 1.1.0. The verdict counted 11; the diff has 12 (six ticket tests, not five). | The pdc_x directory was not run (a broad Operator-mode run, and replays are out of scope). No owner task exists; stated as missing. |
| F2 DUP-X | TARGETED_REPLAY to FULL_REQUAL_REQUIRED. Path set now has `agents/web_search_qualifier/search_provider_resolver.py` (renamed out of the product tree into `tests/system/functional_diagnostics_q3/`), the Tier-3 `applications/*/host/factory.py`, the shared `*_wiring.py` and both LLM resolvers; `gate_files_changed` lists the four changed gates (exit-gate test, rw_own05, the ebh_6 and trace_x census helpers). The census gates are floors (resolver census >= 5, host factories >= 9, registry >= 1) over the whole product roots, so they cannot reject an added duplicate. The eight-file witness (seven `test_dup_x_*.py` plus rw_own05) is recorded as `first_step_files`, with `witness_check`. | The eight files were not run (ECS-S5-31 REPLAY_1 ran three: 32 passed, exit 0, not this witness). Their static closure leaves some paths unreached, among them the host factories, which the census reads by directory scan; so reach under-reports for scan gates and the class does not rest on it. |
| F3 ROADMAP-REPLAY-X | TARGETED_REPLAY to FULL_REQUAL_REQUIRED, decided at the pinned base with no reliance on a later act. `e62ffb538` is an ancestor of the base, so the path named in B1 is named in a ledger at the base (checked). The static match still finds product paths after the window end that no ledger names (blockers.B1.computed). The ledgers are self-attested, B6 is vacuous, and PT-PB (AFS-W5-02) is an Operator decision, not made. The checker rejects a lower class while B1 has unscoped paths or the preconditions are listed. | The six files were not run. The first-step witness reaches every changed path by static closure, but reach is not detection. |
| F4 path sets | GOV-X (the whole `intergrax/runtime/governance`, `intergrax/runtime/policy` and `intergrax/contracts/governance` trees, the continuation contract, the CI workflow; R2 completed it, see the R2 table), MCP-SERVER-X (shared `mcp_*`, `fastapi_mcp`, definition contract, exporter, result bounds, eight application servers) and DUP-X. Method for the other 15 sets: the second-level check (one more import level, import-only). It found changed modules beyond the set on all 17 rows with a non-empty set; those rows are FULL, so the class is unaffected. Deltas recomputed. | The second-level modules were not folded into the sets of rows other than the three repaired, so their delta counts stay lower bounds. Not proven: dynamic imports, string-registered modules, plugin discovery, files read by path from data, imports deeper than one level. |
| F5 B1, B2, B6 | B2: all 962 window paths classified by rule (R1 count; R2 count in the R2 table), with surface membership and carried evidence state (951 OPEN, 11 COVERED), `B2_PATH_CLASSIFICATION.json`, checked by `--check`; 22 paths are in no surface set. B1: classification part done (ROADMAP-REPLAY-X FULL), unscoped paths listed statically. B6: not repairable in this scope. | B2 is not closed: nothing was replayed and no evidence was created; the NO_PRODUCT_DELTA rows rest on AST equality. B1 is not closed: the gate was not run and the five listed paths are a static string match; scoping them is ECS-S5-31 (goal item ECS-S5-31-RR). B6 is not closed: the vacuous counter is in `tests/qualification/roadmap_replay_x` (forbidden here) and the gate-meaning change is PT-PB, an Operator decision; candidate register rows are proposed in the blocker text only. |
| F6 enforcement | The builder now rejects: a TARGETED row whose witness does not reach every behaviour-bearing changed path, names no mechanical claim, has open preconditions or changed gates without review; NO_PRODUCT_DELTA on a WEAK binding; a lower class over unreached second-level behaviour changes; an undisclosed unbound part; a FULL row without an owner task or a stated missing task; a blocker claimed closed. Seeded mutations in the test: GOV-X as TARGETED with `tests/qualification/dup_x/__init__.py` (red, by a committed-row check and by a rebuild through a judgement override), ROADMAP-REPLAY-X as TARGETED on its six files (red on open preconditions and gate changes). | One mutation was also applied to the on-disk judgement file and restored; see the run report. |
| F7 owners | Owner gates replaced per the ARCH-FREEZE sources (table above). IIAC is PT-Q02 and PT-Q03 (W4-01, W4-02), not PT-Q11; PDC-X is not PT-Q13. | No task was created for SKILL-X, PDC-X or the surface-level verdicts of CONFIG-X, GOV-X, CTRL-X, EBH-5, EBH-6: a new task is a requirement change, not decided here. |
| F8 stale judgement text | Corrected: TOOL-LIFE-X (re-review ACCEPTED at `f3ae49ef4`, residuals R-1 and R-2; the first review NOT ACCEPTED was at `889c64e6e`), SKILL-X (re-check 2 ACCEPTED with residuals at `91a3b0bad`), DIST-SCALE-X (the missing input is an independent acceptance at the scoped ceiling; the 14400 s soak is not required by PT-Q09), MCP-SERVER-X (terminal report on development, `051178472`), stale counts replaced by references to the delta. Weak bindings disclosed per row: IIAC, DIST-SCALE-X, TRACE-X, DUP-X, SKILL-X, ENT-AUDIT-X. | A review of a later revision does not change a class: ACCEPTED re-reviews are reviews at one revision, by AI sessions, and do not requalify the claim at this base. |
| F9 workflows | `.github/workflows/unit-tests.yml` added to GOV-X (it runs the governance suites; no workflow names the gov_x2 gates directly) and `.github/workflows/enterprise-*.yml` to ENT-AUDIT-X; their changes show in the deltas as data. | Whether a workflow change alters the gate meaning was not read; both rows are FULL. |

## R2 findings (second independent verdict `INDEPENDENT_VERDICT_V2.md`, ACCEPTED WITH FINDINGS): what changed

Counts: 18 surfaces, 17 FULL_REQUAL_REQUIRED, 1 NO_PRODUCT_DELTA (CODEOWNERS_DELTA), 0 UNKNOWN, base `5da1f1462` unchanged; no surface changed class. B2 (962 paths): before 932 FULL and 30 NO_PRODUCT_DELTA, after 950 FULL and 12 NO_PRODUCT_DELTA (18 paths became FULL, none became less strict). The verdict's estimate of 27 NO_PRODUCT_DELTA is lower than the result because the reader search found 15 documents named by code or a gate, not only the three it read.

| Finding | What changed | Not changed, and why |
|---|---|---|
| V2-1 renames | Any rename (byte-equal or reformatted, code or document) is at least `moved` (FULL); a rename with a behaviour or data change keeps that stronger kind. `application_runtime_graph.py`, `build_deploy_doc.py` and the external_project README are now `moved`, FULL. | Nothing else. |
| V2-2 documents by role | `doc_readers()`: a document under `intergrax/` is shipped; any other document is read when its file stem is named by a tracked code or configuration file of intergrax, agents, applications, scripts, tests, .github or pyproject at the base. Such a document is `document_read` (FULL). All 20 changed documents were re-examined, each B2 row carries `document_readers`. 4 stay `record_text` (`DOCKER_VERIFY_RUNBOOK.md`, `ASK_WORKSPACE_DISCOVERY.md`, `KNOWLEDGE_ACCESS_IMPLEMENTATION_CONTRACT.md`, `USER_JOURNEY.md`: no reader found); 16 are FULL (the README files, `BUILD_AND_DEPLOY.md`, `QUICKSTART.md`, the LKW matrix, the template README). | The stem match is broad on purpose (a generic README stem matches every reader of README), so it can only raise strictness. Readers by dynamic path or glob that name no stem are not found (not proven). |
| V2-3 path sets | GOV-X set: every module of the governance, policy and `contracts/governance` trees (25 to 117 files). DUP-X set: every wiring, composition and registry module of the product roots (26 to 194 files). Wording: GOV-X is no longer called repaired; it is completed in R2. The other 13 rows: each row now lists every changed module reached one import level beyond its set (`second_level_check.changed_beyond_set`, complete, not 15 examples), 0 UNKNOWN and all FULL. | Those 13 sets were not enlarged: the beyond-set modules are disclosed, not folded in, so their delta counts stay lower bounds. No class depends on it. |
| V2-5 | The invented sub-unit name of ECS-S5-31 was replaced by "ECS-S5-31 (goal item ECS-S5-31-RR)". | |
| V2-6 workflows | `unbound_changes` lists the 11 changed `.github` files that no surface binds, each with a reason (`SURFACE_JUDGEMENTS.json`); the builder computes the set and `problems()` rejects an entry without a reason. Only `unit-tests.yml` (GOV-X) and `enterprise-*.yml` (ENT-AUDIT-X) are bound. | Whether a workflow change alters a gate meaning was not read. |
| V2-7 | `--check` prints the differing values by dotted path (for example `blockers.B6.state`, `rows[GOV-X].class_reason`). | |
| V2-4 | Not done here: owner tasks belong to ECS-S5-31-RR. | |
| F2, F4, F9 remainder | F2: DUP-X set completed (V2-3). F4: GOV-X completed and the 13 other rows disclosed per module (V2-3). F9: unbound workflows listed (V2-6). | |

## What each replay item must now run

No surface is TARGETED_REPLAY. ECS-S5-31 therefore has no class-reducing replay to execute. The files below are first steps only and prove nothing about the class (original Windows environment, no Docker, none run here):

- DUP-X: `tests/qualification/dup_x/test_dup_x_*.py` (seven files) and `tests/unit/architecture/test_rw_own05_duplicate_mechanisms.py`.
- ROADMAP-REPLAY-X: the six `tests/qualification/roadmap_replay_x/test_*.py` files, only after the open preconditions are met (scoping of the unscoped paths, a non-vacuous blocker register, the PT-PB decision).
- CTRL-X `test_ctrl_x_proof_replay_gates.py`; GOV-X the three `test_governance_e2e_*.py` files; COMPAT-X the two r5 files (after RP2); EBH-7 the `tests/qualification/ebh_7/` directory (A2-030 d); PDC-X the `tests/qualification/pdc_x/` directory (Operator-mode).

CODEOWNERS_DELTA needs no replay.

## Carried blockers and findings

- B1: OPEN (above). B2: CLASSIFIED, replay and evidence OPEN. B6: NOT_REPAIRABLE_IN_THIS_SCOPE. Their states are in `SURFACE_CLASSIFICATION.json` under `blockers`; none is closed.
- B3 (counters 0 at FCS), B4 (independent acceptance of the register closure), B5 (roadmap line 574 text): not changed by this item; B3 is carried into ROADMAP-REPLAY-X.
- A2-030: b, c and d are carried into ROADMAP-REPLAY-X and EBH-5/6/7. A2-001 and A2-002 (carried, not re-verified here) into TOOL-LIFE-X; the COMPAT-X F1 failure into COMPAT-X.

## Parallel work

COMPAT-X and ROADMAP-REPLAY-X are re-pinned by ECS-S2-01-RP2. They are classified at this base only; none of that item's files were touched. Re-evaluate both rows when it merges.

## Limits and weakest judgements

- Path sets are over-approximated by gate scan roots and under-approximated by dynamic reach; the second-level check shows the second effect, and it is not folded into the counts of most rows.
- `behaviour` means the AST differs after removing docstrings; it does not say the change is a defect, and the judgement per group is not a review of each diff.
- `delta.commits` is capped at 200 per surface; `commit_count` is the full count.
- The witness check is static reach, not coverage of assertions.
- The first-step files were not run; the verdict asked that no replay or PT-Q gate be run in this item.
- The weakest judgements: GOV-X (smallest FULL delta; whether the gov_x2 suite suffices is an Operator requirement decision) and the NO_PRODUCT_DELTA rows of B2 (AST equality only).
