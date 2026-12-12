# ECS-S5-30 independent verdict (item ECS-S5-30-V)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-30; C-DOC, C-RUN).

Subject: commit `4715ccc6220b9224014f151e1e336113df726885` (PR 1726, merged on `development` as `cee8531e6`). Product base of the subject: `5da1f1462bfc8168581bba5ccc2b21e5b0f11160`. The verifier did not produce the subject and changed no file of it; every mutation below was applied uncommitted and restored with `git checkout`.

## Result: NOT ACCEPTED

The formal acceptance (18 rows, 0 UNKNOWN, base after Campaign B) is met and reproducible. The class is wrong, and too low, on two TARGETED_REPLAY surfaces (PDC-X, DUP-X); a third (ROADMAP-REPLAY-X) is too low by the producer's own stated condition. NO_PRODUCT_DELTA (CODEOWNERS_DELTA) and all 14 FULL_REQUAL_REQUIRED rows I agree with. The path sets also under-approximate (finding F4), which the record does not disclose.

## What I ran

| Run | Command | Exit |
|---|---|---|
| Builder check (bounded, 98 s) | `igx_bounded run --name ecs-s5-30-v -- python .../build_surface_classification.py --check` | 0 |
| Test file once | `uv run pytest tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py -q` | 0 (12 passed, 99 s) |
| Own delta, no builder | `git diff --name-status -M <qualified rev> 5da1f1462 -- intergrax agents applications`, filtered by the row's path set (script `.tmp/delta.py`, reading only the path set from the JSON) | n/a |
| Qualified-revision check | `git cat-file -t`, `git merge-base --is-ancestor`, `git grep <rev10> 5da1f1462 -- <record>` for every part (script `.tmp/revs.py`) | n/a |
| Mutations (section below) | builder `--check`, `--write`, cheap tests | see below |

An earlier test invocation with `-p no:cacheprovider` failed with exit 4 (`Unknown config option: cache_dir`); it was my option, not the subject, and was rerun without it.

Own delta (name-status counts inside the path set; `A+M+D+R`): GOV-X 5 (producer: 5 behaviour); DIST-SCALE-X 18 (18); MCP-SERVER-X 21 (1 added + 20 behaviour, 2 of them renames); IIAC 2 inside `intergrax/agents/applications` (producer 14 includes `scripts/`); CODEOWNERS_DELTA 0 (0); DUP-X 226 (11 A, 2 D, 213 M; producer 11 + 2 + 208 behaviour + 5 textual, so equal); ROADMAP-REPLAY-X counters rev `7b85af7aea` 54 and acceptance rev `5a3a05347a` 584 (producer 54 and 584 summed over kinds); PDC-X 338 (producer 339 including one non-source path). The counts match; the disagreements below are about class and path-set membership, not about arithmetic. I rely on the producer's AST kind split (behaviour versus textual); I did not recompute it.

## Rows

| Surface | Class | Verdict | Reason |
|---|---|---|---|
| TOOL-LIFE-X | FULL | agree | revision and record verified; 22 delta files; review at `889c64e6e` NOT ACCEPTED is carried. |
| SKILL-X | FULL | agree | 39 delta files in the path set. |
| DIST-SCALE-X | FULL | agree | 18 behaviour changes confirmed. Weak binding: `df485a9626` is an operator scoped tip with "pytest @ publication = 0" (no executed run); disclosed by the producer. A weak binding can only raise the class. |
| TENANT-X | FULL | agree | 707 behaviour changes (upper bound by scan root). |
| CONFIG-X | FULL | agree | |
| GOV-X | FULL | agree | Not too high: policy engine, admission and continuation changed, and the true delta is larger than 5 files (F4). A lower class would be unsound. |
| CTRL-X | FULL | agree | |
| TRACE-X | FULL | agree | `69d8b111e8` is a PASS row of the FRZ matrix with a "PRODUCTION_EFFECTIVE" evidence column (weak, a matrix cell and not a certification record); can only raise the class. |
| STATE-X | FULL | agree | |
| DUP-X | TARGETED_REPLAY | DISAGREE | too low as specified; F2. |
| COMPAT-X | FULL | agree | Re-pin `1de775f897` is named in `ECS-S2-01/REPIN_2.md`, not in the cited certification record; it is an ancestor and a real commit. |
| EBH-5/6/7 | FULL | agree | Three revisions, three records (`EBH_5` reconciliation, `EBH_6` ledger, `EBH_7` audit report); each names only its own revision, as the producer says. |
| ROADMAP-REPLAY-X | TARGETED_REPLAY | DISAGREE | too low until B1 and B6 are settled; F3. |
| ENT-AUDIT-X | FULL | agree | |
| IIAC | FULL | agree | `f8c29fb8df` is the policy activation SHA ("OD-01 decision + phase 1 activation record"), not a verifier qualification; disclosed. Delta from an activation SHA is a lower bound; class can only rise. |
| MCP-SERVER-X | FULL | agree | `eadb1c2116` is named by the P8 dossier, final closure report, SHA ladder and certification record as the audited implementation (`PASS_SCOPED`), so the correction from `c228799785` is right. Path set misses modules (F4). |
| PDC-X | TARGETED_REPLAY | DISAGREE | too low; the replay does not exercise the claim; F1. |
| CODEOWNERS_DELTA | NO_PRODUCT_DELTA | agree | `git ls-tree -r` finds no CODEOWNERS path at `5da1f1462` or at `258bbf6abb`; the history shows add `8cee3c5a9` and remove `f17388661`; the EQO row `EQO_C_DRIFT.jsonl` line 18 says the same. No behaviour-bearing change exists. The `.github` workflows changed a lot since `258bbf6abb`, but that is not a CODEOWNERS delta (see F9). |

## Findings

Ratings: HIGH = a wrong class or a witness that cannot reach its claim; MEDIUM = a defect in evidence or process that can hide a wrong class; LOW = a disclosure or wording defect.

**F1 (HIGH) PDC-X replay does not exercise the claim.** The replay list is `tests/unit/governance/test_pdc_x_inventory.py`, `test_pdc_x_requirements.py`, `test_pdc_x_wbs.py`. These check the document inventory, the requirement table and the WBS (the WBS test loads `scripts/qualification/pdc_x_wbs.py` and checks that committed outputs are current). None imports a product module. The PDC-X claim is the eight domain certifications D1 to D8, whose gates are the 200 files under `tests/qualification/pdc_x/` (D1 lifecycle, D3 model runtime, D6 security, D7 background, D8 artifacts, XD-01 to XD-11); the product delta is 302 behaviour changes in agent distribution, background tasks, context budget, artifacts and evaluation. The replay would pass whatever the product did. In addition, 59 of those gate files changed since `feaa2a87d4`; with `--ignore-space-at-eol` the diff is 660 insertions and 201 deletions, and 11 test functions disappeared by name (`test_xd08_gate_script_authorizes_only_from_a_governance_ticket` and five ticket-section tests; three `..._exactly_85_checks` tests; `test_history_keeps_the_recorded_1_0_0_entry_and_adds_1_0_1`; `test_the_default_call_link_is_stable_per_artifact`). The log shows PR 1079 (T-IGX-223-A, authorization bound to subject and trusted source) and the manifest 85 to 91 reconciliation as the causes; I did not establish that each removed test has an equivalent. A gate that changed this much is no witness without a reading, and the record's own limit names it. Correct class: FULL_REQUAL_REQUIRED (or a replay of the `tests/qualification/pdc_x` directory, which is a broad run and Operator-mode). The owner `PT-Q13` is "Enterprise audit FULL at M3" and does not name PDC-X (F7).

**F2 (HIGH) DUP-X replay is narrower than the known witness and partly vacuous.** (a) `ECS-S5-24` Amendment 01 and `DISPOSITION_RECORD.md` ran the 7 `tests/qualification/dup_x/test_dup_x_*.py` files: 44 passed (`0d71b7212`; reproduced by the independent verdict at `103f0e74e`). The subject lists 3 of the 7 and omits `test_dup_x_wave_b_authority_gates.py` (shadow slug reads, lab paths not imported from sanctioned roots), `test_dup_x_tools_base_production_import_gate.py` and the two NPSC files: exactly the files that read product source. (b) The three listed files mostly read `_findings_register.py` (static counts `count_unresolved_*` must be 0) and floor thresholds (`len(discover_registry_class_census()) >= 5`, `>= 9` host factories, `PRODUCTION_COMPOSITION_SITE_REGISTRY >= 1`); neither rejects a new duplicate mechanism. (c) The new architecture guard `tests/unit/architecture/test_rw_own05_duplicate_mechanisms.py` (the single host LLM resolver) is added in the window, is the one mechanical duplicate gate, and is not in the replay list. (d) The two changed gate files are not the whole gate change: `tests/qualification/ebh_6/_closed_world_discovery.py` and `tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py` (five registry sites removed, line numbers moved) feed `assert_dup_x_closed_world_integrity()` and changed since `a7d83925b3`; `gate_files_changed` lists only 2. (e) The `test_dup_x_mechanical_exit_gates.py` change flips the dossier check from "NOT CLOSED" to "CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)"; that is a status string assertion, consistent with the register (`OD-DUPX-08` APPROVED), not a weakening, but it is not product evidence. (f) The path set omits the deleted resolver `agents/web_search_qualifier/search_provider_resolver.py`, every Tier-3 `applications/*/host/factory.py`, and most `intergrax/applications/_shared/*_wiring.py` modules (only 12 named files of that directory are in the set) that the closed-world census scans (F4). Correct class: TARGETED_REPLAY only if the replay is the 7 files plus the rw_own05 guard, and the path set and gate list are corrected; otherwise FULL_REQUAL_REQUIRED. As specified: wrong.

**F3 (HIGH, conditional) ROADMAP-REPLAY-X is TARGETED_REPLAY only by an act not yet done.** The producer's own limit says a counter that cannot scope B1 "turns this into FULL_REQUAL_REQUIRED"; `A5_007_EXACT_BLOCKERS.md` confirms B1 (`sqlite_provider_invocation_store.py`, `b7cc95a8b`) is unscoped and the unscoped-delta gate is expected red on later `development`. B6 (`unresolved_replay_blockers` is vacuous with 0 register rows) means a pass of that counter proves nothing. The gate absorbed the window by adding eight self-attested ledgers (`_afs_w2_08_*_prod_delta.py`, `_afs_w2_09_...`, `_afs_w3_22_...`, `_ecs_s5_13_res_...`) whose evidence strings read "Path-exact; not an independent replay"; a replay re-reads those rows, so it witnesses that every changed path has a row, not that behaviour is unchanged. The owner `PT-Q05` depends on `PT-PB` ("gate-meaning change - NOT delegated", Operator) in `WP12_DAG.md`; the record does not say so. The qualified revision `7b85af7aea` (82 passed per `ECS-S5-36`) is verified. Correct class at this base: FULL_REQUAL_REQUIRED, or TARGETED_REPLAY after B1 is scoped, B6 made non-vacuous and PT-PB decided, each as an exact precondition.

**F4 (MEDIUM) Path sets under-approximate; the record discloses only the opposite error.** Examples at the base (path-set membership by the JSON): GOV-X has 19 files; changed governance modules outside it include `intergrax/runtime/governance/root_execution_authority_admission.py`, `governance_policy_decision_evidence_recording.py`, `policy_actions.py`, new `post_run_governance_binding.py`, `production_governance_composition.py`, `local_history_continuity.py`, `intergrax/runtime/policy/pre_model_policy_evaluation.py`, `pre_output_policy_bridge.py`, `pre_context_policy_audit.py`, and `applications/governed_contractor_application/host/strict_post_run_governance_composition.py`. MCP-SERVER-X has 47 files; changed and missing: `mcp_engine_concurrency.py`, `mcp_import_guard.py`, `mcp_invocation_id.py` (new), `mcp_nexus_server.py`, `mcp_transport_detachment_supervision_coupling.py`, `mcp_wire_errors.py` (new), `intergrax/tools/mcp_result_bounds.py`, and all eight `applications/*/mcp/server.py`. DUP-X: see F2(f). No FULL row changes class because of this, but the "smallest FULL delta" statement for GOV-X and every delta count of these rows is an understatement, and any later narrowing of a replay scope from these sets would be unsound.

**F5 (MEDIUM) B2 and B6 are assigned to ECS-S5-30 and are carried, not settled.** `ECS-S5-36/A5_007_EXACT_BLOCKERS.md`: B1 owner "ECS-S5-30 (classification), ECS-S5-31 (targeted replays and binding)"; B2 (962-path window `4dc76c0ea..4cc2afcb9`, 951 paths with no evidence, all UNKNOWN) owner "ECS-S5-30 (classification), ECS-S5-31 or ECS-S6-01 per class"; B6 owner "ECS-S5-30 or the gate owner" (`INDEPENDENT_VERDICT_2.md` of ECS-S5-36 already noted that ECS-S5-30 does not cover B6). The record states "this classification does not close it". The surface-level "0 UNKNOWN" is true; the 951 UNKNOWN paths of B2 are not classified by this item, and the record should say that the row-level class does not discharge B2. B3, B4, B5 are carried as the source records give them (B3 FCS, B4 separate verifier, B5 roadmap line 574, owners without item ids per the same verdict). A2-030: `(a)` DUP-X re-run exists (F2); `(b)` historical artefacts lost, `CONFIRMED_EVIDENCE_GAP`; `(c)` EBH-7 `tests/qualification/ebh_7/` directory (42 files) is an Operator-mode run, blocker confirmed in `AMENDMENT_01_PREREGISTRATION.md`; carried correctly.

**F6 (MEDIUM) The builder and tests do not enforce the class rules the record states.** See the mutation results: a FULL row with a behaviour delta can be lowered to TARGETED_REPLAY by naming any existing file, and nothing checks that the named witness imports or covers the delta. `names_revision` is computed per record candidate but never asserted; a wrong qualified revision is caught only because the record lookup then finds no record.

**F7 (LOW to MEDIUM) Owner gates for several FULL rows do not name the work.** `PT-Q12` ("Family verification suites at FCS (independent session)", FRZ rows, ENT-AUDIT-X population E, L3 families) is the owner for SKILL-X, CONFIG-X, GOV-X, CTRL-X, COMPAT-X, which need formal recertification; the node is a suite run. `PT-Q11` (EBH-7 final pin) is named for IIAC, whose rebind node is `PT-Q03`. `PT-Q13` is named for PDC-X and does not mention it. In `ARCH_FREEZE_NODE_LEDGER.md` (head `51edb2a7`) PT-Q05 to PT-Q13 are `UNK` with no closure cite; PT-Q10 is VOID. The nodes exist; that they accept the work is not shown. I did not rerun any PT-Q gate (the item forbids it).

**F8 (LOW) Weak bindings are disclosed but class-neutral.** IIAC `f8c29fb8df` (activation SHA), DIST-SCALE-X `df485a9626` (scoped tip, no executed pytest), TRACE-X `69d8b111e8` (matrix cell), DUP-X `a7d83925b3` (B6 PASS SCOPED by an evidence review with no auditor-run pytest; the closure matrix abbreviates it `a7d83925b…`, the C0 record has it in full). PDC-X: the audited revision is `969cbd964c` and `feaa2a87d4` is the closure publication; `git diff 969cbd964c feaa2a87d4 -- intergrax agents applications` is empty (26 documentation commits), so the anchor does not hide a delta.

**F9 (LOW) `.github` workflow changes are bound to no surface.** The `EQO_C_DRIFT.jsonl` CODEOWNERS row says sibling branch-protection and workflow changes "are tracked in GOV-X and ENT-AUDIT-X"; no GOV-X path set entry is under `.github/`, and dozens of workflows changed since `258bbf6abb`. Class-neutral (both rows are FULL) but the binding the source promises is absent.

## Product changes after the base (check 7)

`git log 5da1f1462..origin/development -- intergrax applications agents` lists one commit, `b1d6fa20b` (PR 1725, ECS-S5-13-A07): `applications/local_workspace_application/hosting/{foreground,profile,runtime}.py`, `serving/workspace_routes.py` modified, one test added. By the JSON path sets these files are in TENANT-X (workspace_routes), COMPAT-X and EBH-5/6/7 (all four); all three rows are already FULL_REQUAL_REQUIRED, so no class moves. The runtime change adds an `on_app_built` callback and a drain at shutdown. The files are in no DUP-X, PDC-X or ROADMAP-REPLAY-X path set. PR 1726 itself (`cee8531e6`) is merged; this branch merges `origin/development` so that the PR holds only this file.

## Mutation results

| # | Mutation (uncommitted) | Builder | Tests | Verdict |
|---|---|---|---|---|
| M1 | `SURFACE_CLASSIFICATION.json`: TRACE-X class set to `UNKNOWN` | `--check` exit 1, "committed file differs: TENANT-X, TRACE-X" | `test_no_unknown_and_classes_are_the_three_allowed` and `test_every_row_has_the_required_evidence_fields` fail | caught |
| M2 | same file: TENANT-X (707 behaviour changes) set to `NO_PRODUCT_DELTA` (applied with M1, same run) | same `--check` | `test_class_matches_its_derived_delta` fails ("TENANT-X") | caught |
| M3 | builder spec: STATE-X revision `bd54941d93` replaced by the valid ancestor `5ccb72fccd` (TENANT-X's), then `--write` | `--write` exit 1, "STATE-X: field qualification_record missing or empty" | not run separately | caught, but only because no record names that revision |
| M4 | `SURFACE_JUDGEMENTS.json`: GOV-X set to `TARGETED_REPLAY` with the file `tests/qualification/dup_x/__init__.py` as its witness (a behaviour delta, an irrelevant but existing file), then `--write` | `--write` exit 0, no PROBLEM line | 9 cheap tests passed (the 3 recomputation tests pass trivially on a consistent regenerate) | NOT caught |

All mutated files were restored with `git checkout -- docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-30`; `git status` was clean afterwards. The two recomputation tests (`test_check_reproduces_the_whole_file`, the single-surface test) detect a tampered JSON but not a consistent change of the human judgements, which is the input that sets the class; this is F6.

## What I did not verify

- The AST kind split (behaviour, textual, moved, record text) for any path: relied on the producer's builder; my counts are name-status counts.
- Path-set membership of every one of the 18 sets: I tested DUP-X, GOV-X, MCP-SERVER-X (missing modules found) and used PDC-X and ROADMAP-REPLAY-X sets as given; I did not test SKILL-X, TOOL-LIFE-X and the rest for missing modules.
- Every one of the 61 PDC-X gate diffs and the semantics of the 11 removed test names; only the removed names and two causes from the log.
- The ROADMAP-REPLAY-X ledgers row by row; whether the six counters pass at the base (running them is the PT-Q05 replay, not this item).
- That any replay passes at the base: no replay was run, as the item forbids rerunning PT-Q gates; the finding on DUP-X and PDC-X is about reach, not about a result.
- The 14 FULL rows' impact judgements one by one: I accepted FULL when the delta and the claim overlap is evident (behaviour changes in the claimed area) and checked GOV-X, MCP-SERVER-X, DIST-SCALE-X and IIAC counts.
- The terminal MCP verification report on `mcp-p8-closure` (not on `development`; the producer discloses it).
- Whether PT-Q nodes would accept the work (F7): only their definitions were read.

## Reliance on the producer's statement

I relied on the producer for: the base `5da1f1462` being "after Campaign B corrections" (I verified only that it is an ancestor chain of the records and that `6dad587fa` and `8120018b3` merge-base checks were stated); the EQO correction `c228799785` to `eadb1c2116` (I verified the latter in five MCP records, not the EQO row text); that `7b85af7aea` ran 82 passed (taken from `ECS-S5-36` records, not reproduced); and the `delta.commits` cap behaviour.
