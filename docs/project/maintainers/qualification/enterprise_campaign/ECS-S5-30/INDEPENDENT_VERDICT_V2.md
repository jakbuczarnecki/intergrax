# ECS-S5-30 second independent verdict (item ECS-S5-30-V2)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-30; C-DOC, C-RUN).

## Subject revisions

- Verified tree: `origin/development` at `1aab09e96aa528b7cb56ab66a02290fd171fd999`, which contains `8db4d1fc51dbaf1b978c31896ade228de027bc0d` (PR 1742, ECS-S5-30-R1; `git merge-base --is-ancestor` exit 0).
- Product base of the classification: `5da1f1462bfc8168581bba5ccc2b21e5b0f11160`. All 18 qualified revisions are commits and ancestors of it (checked with `git merge-base --is-ancestor`, all 18 ok).
- B2 window: `4dc76c0eaf2375e617c9e5a3c3bb0c9a50556b15..4cc2afcb9f384ca3ab8a3b541b22d408307167a2` (ancestor relation checked).
- First verdict: `INDEPENDENT_VERDICT.md` (PR 1729, NOT ACCEPTED, F1 to F9), not edited.

I produced none of the subject. I changed no file of it. Every mutation was applied uncommitted and restored with `git checkout`; `git status --short` was empty afterwards (checked after each).

## Result: ACCEPTED WITH FINDINGS

The specification asks for 18 of 18 surfaces classified with change-impact evidence and 0 UNKNOWN, against the product revision after Campaign B. That is met, reproducible and, in the direction that matters (a class lowered by mistake), sound: the one NO_PRODUCT_DELTA surface is confirmed by my own git reads, and all 17 FULL_REQUAL_REQUIRED rows have a non-zero direct behaviour-bearing delta, so none is overclassified. The two classes the first verdict called too low (PDC-X, DUP-X) and ROADMAP-REPLAY-X are now FULL. Findings remain: three B2 paths are lowered to NO_PRODUCT_DELTA that the producer's own rule says must be FULL (V2-1), one scaffold template is classed as record text although `intergrax init` copies it (V2-2), path sets of GOV-X and DUP-X still under-approximate although the record says they were repaired (V2-3), and six FULL rows have no owner task and no consolidated blocker for ECS-S5-31 (V2-4). None of them changes the class of any of the 18 surfaces.

## Clause table (ECS-S5-30, quoted literally)

| # | Clause | Verdict | Evidence |
|---|---|---|---|
| 1 | Goal: "every one of the 18 surfaces is classified by its real change impact." | MET | 18 rows in `SURFACE_CLASSIFICATION.json`; each has `delta`, `impact_judgement`, `class_reason`. I recomputed the delta with `git diff --name-status -M <rev> 5da1f1462` for PDC-X, DUP-X, GOV-X, MCP-SERVER-X, ROADMAP-REPLAY-X, CODEOWNERS_DELTA (own script, reads only the path set): GOV-X 10 (producer: 7 behaviour + 3 added; the 1 data file is `.github`, outside my three roots), DUP-X 378 (producer 380 incl. non-product roots), MCP-SERVER-X 36 (36), PDC-X 338 (339, one non-source path), ROADMAP-REPLAY-X 54 and 584 (54 and 584), CODEOWNERS 0 (0). Counts agree; "real impact" is limited by V2-3 (set lower bounds). |
| 2 | Scope: "TOOL-LIFE-X, SKILL-X, DIST-SCALE-X, TENANT-X, CONFIG-X, GOV-X, CTRL-X, TRACE-X, STATE-X, DUP-X, COMPAT-X, EBH-5/6/7, ROADMAP-REPLAY-X, ENT-AUDIT-X, IIAC, MCP-SERVER-X, PDC-X, CODEOWNERS delta; classes NO_PRODUCT_DELTA, TARGETED_REPLAY, FULL_REQUAL_REQUIRED." | MET | 18 surface ids (20 tokens; EBH-5, EBH-6, EBH-7 are one id); only the three allowed classes occur (17 FULL, 1 NO_PRODUCT_DELTA, 0 TARGETED). |
| 3 | Requirements: "R16 binding text" | MET | R16 is "Campaign C: 18 surfaces, targeted replays, PT-Q with owner" (specification traceability table). Classification here, replays and binding to ECS-S5-31, PT-Q owner per row. |
| 4 | Requirements: "no UNKNOWN" | MET | `class_counts` has no UNKNOWN; my test run (below) passes `test_no_unknown_and_classes_are_the_three_allowed`; B2 has 0 UNKNOWN in 962 paths. |
| 5 | Requirements: "classification computed against the product revision after Campaign B corrections." | MET | Base `5da1f1462` is the head after PR 1710 (Campaign B closure refresh), its verdict and PR 1717. Three product-touching commits came later (`b1d6fa20b`, `9a33246a3` `spine_payload_codec.py`, `c7a5253b7` `impact_map.py`); the files are in FULL rows only (membership checked by JSON), so no class moves. |
| 6 | Contracts: "C-DOC; C-RUN." | MET | Record, JSON, builder (`--check`) and test file are committed; the builder recomputes at the pinned base. |
| 7 | Results: "18-surface classification." | MET | See clause 1 and 2. |
| 8 | Acceptance: "18/18 surfaces classified with change-impact evidence; 0 UNKNOWN." | MET | Clauses 1, 2, 4. |
| 9 | Evidence: "V-RUN; V-DOC." | MET | V-RUN: `--check` exit 0 and the test file 24 passed (my runs). V-DOC: `SURFACE_CLASSIFICATION_RECORD.md`. |

## Check 2: first verdict findings F1 to F9

| Finding | State | Evidence |
|---|---|---|
| F1 PDC-X replay does not reach the claim | CORRECTED | PDC-X is FULL_REQUAL_REQUIRED, STRONG binding, no replay. Owner: stated missing task. Open input: a task and an Operator-mode `tests/qualification/pdc_x` recertification (V2-4). |
| F2 DUP-X replay narrow and vacuous | CORRECTED for the class; path set PARTLY open | Now FULL; first step files are recorded, not claimed. The deleted resolver is in the set as the rename into `tests/system`, host factories and two LLM resolvers are in. About 30 changed composition and wiring modules are still outside (V2-3). |
| F3 ROADMAP-REPLAY-X TARGETED only by an act not done | CORRECTED | FULL; checker rejects a lower class while B1 has unscoped paths and B6 is listed (mutation below). Owner AFS-W6-04 with PT-PB (Operator). |
| F4 path sets under-approximate | PARTLY CORRECTED, OPEN | MCP-SERVER-X: 0 changed `mcp` paths outside the set (my check by name), eight `applications/*/mcp/server.py` in. GOV-X: 21 changed files under `intergrax/runtime/governance` and `intergrax/runtime/policy` are still outside, among them four that F4 named (`governance_policy_decision_evidence_recording.py`, `policy_actions.py`, `pre_output_policy_bridge.py`, `pre_context_policy_audit.py`). The test asserts only three GOV-X modules (the ones repaired). V2-3. |
| F5 B2 and B6 carried, not settled | CORRECTED (honest) | B2: 962 paths classified, state `CLASSIFIED_REPLAY_OPEN`, `not_done` says nothing replayed and the blocker is not closed. B6 `NOT_REPAIRABLE_IN_THIS_SCOPE`, owner AFS-W6-04 and PT-PB. Not stated as closure anywhere I read. B3 to B5 carried unchanged. |
| F6 builder and tests do not enforce the rules | CORRECTED | 7 in-memory and 4 on-disk mutations of mine, all rejected (below). |
| F7 owner gates | CORRECTED | PT-Q02/03 to AFS-W4-01/02, PT-Q05 to W6-04, PT-Q06 to W6-05, PT-Q07 to W6-06, PT-Q08/09 to W6-03, PT-Q11 to W6-11, PT-Q13 to W7-02 match `ARCH_FREEZE_NODE_AFS_DISPOSITION.md` lines 54 to 65. Six rows state a missing task (V2-4). |
| F8 weak bindings | CORRECTED | Each weak binding carries a `binding.why`; `f3ae49ef4`, `91a3b0bad`, `051178472`, `889c64e6e` exist as commits. I did not re-read every judgement text. |
| F9 `.github` workflows bound to no surface | PARTLY CORRECTED, LOW | `unit-tests.yml` is in GOV-X, `enterprise-*.yml` changes in ENT-AUDIT-X; other workflow changes since `258bbf6abb` (branch protection, merge policy) are still bound to no row. Class-neutral (both rows FULL, CODEOWNERS row has an empty set). |

## Check 3: the 18 surfaces

- Count: 17 FULL_REQUAL_REQUIRED, 1 NO_PRODUCT_DELTA; confirmed by `class_counts` and the test.
- CODEOWNERS_DELTA, NO_PRODUCT_DELTA, recomputed by me: `git ls-tree -r --name-only` finds no path matching `codeowners` (case-insensitive) at `5da1f1462` or `258bbf6abb`; `git log` shows add `8cee3c5a9` (2026-11-20) and remove `f17388661` (2026-11-21), both after `258bbf6abb` (2026-11-15) and net zero; `EQO_C_DRIFT.jsonl` line 18 names `258bbf6abb` and says the same. Class correct, binding STRONG.
- Overclassification: every FULL row has a direct behaviour-bearing delta (22 TOOL-LIFE-X, 39 SKILL-X, 18 DIST-SCALE-X, 934 TENANT-X, 640 CONFIG-X, 11 GOV-X, 741 CTRL-X, 1031 TRACE-X, 889 STATE-X, 371 DUP-X, 1163 COMPAT-X, 1223 EBH-5/6/7, 572 ROADMAP-REPLAY-X, 59 ENT-AUDIT-X, 14 IIAC, 36 MCP-SERVER-X, 326 PDC-X). The smallest, GOV-X (11) and IIAC (14), are not overclassified: the GOV-X path set is a lower bound (V2-3) and IIAC's base is an activation SHA. Overclassification is not a problem here; a lower class would be unsound.
- Path-set coverage: PDC-X gates that scan Tier-3 roots by name (`d4r_composition_root_gate`, `p6_impact_tier3_root_rule`) do not put `applications/local_workspace_application` or `governed_contractor_application` trees in the set; class-neutral (FULL) and covered by the disclosed "dynamic reach not proven" limit. ROADMAP-REPLAY-X set (586 files) is broad; four changed `intergrax/runtime/replay/*` files are outside it, which I read as TRACE-X territory; class-neutral.

## Check 4: B2 (962 paths, 932 FULL, 30 NO_PRODUCT_DELTA)

I read the real diff (`git diff <window old> <window new>`) of 13 of the 30: all 10 `.py` files (`application_runtime_graph.py`, `registry_projection_descriptor.py`, `redirect_policy.py`, `provider_error.py`, `retry/policy.py`, `assembly_runtime_deps.py`, `agent_state.py`, `tool_input_defaults.py`, `tool_operation_termination.py`, `build_deploy_doc.py`) and three documents (`QUICKSTART.md`, `LKW_PLATFORM_CERTIFICATION_MATRIX.md`, `external_project/README.md`).

- Nine of the ten `.py` files are formatter changes (line wrapping, blank lines, line endings; `assembly_runtime_deps.py` and `tool_operation_termination.py` differ by two blank lines and one blank line with `--ignore-space-at-eol`); `provider_error.py` is a module docstring edit read by nothing at runtime. For `build_deploy_doc.py` I checked that the backslash continuations inside the template give the same string value, so the rendered document is unchanged. These are correctly NO_PRODUCT_DELTA.
- `application_runtime_graph.py` (from `intergrax/applications/_shared/` to `intergrax/`) and `build_deploy_doc.py` (to `intergrax/scaffold/`) are renames. Neither uses `__file__` or `importlib`, but both change the import path. The builder returns kind `moved` (FULL) only when the bytes are equal (`build_surface_classification.py:291-293`); a reformatted rename becomes `textual`. `yaml_loader.py`, a pure rename, is FULL. The same fact gets two classes (V2-1).
- `intergrax/applications/harness/external_project/README.md` (renamed, content changed) is the template that `intergrax/applications/cli/init_project.py:21` copies into a generated project; the changed curl line adds `"tenant_id":"local-dev"`. A shipped template is product output, not record text (V2-2).
- `QUICKSTART.md` documents a behaviour change (key generation) and is named by `scripts/proof/public_proof_references.py:19`; `LKW_PLATFORM_CERTIFICATION_MATRIX.md` changes matrix id, commit and artifact digests and is read by `tests/unit/applications/local_workspace_application/test_lkw_platform_certification_matrix.py:29` and `tests/unit/docs/test_lkw_platform_proof_contract.py`. They are evidence documents; NO_PRODUCT_DELTA is arguable, but the rule is by file extension and does not look at readers (V2-2).
- Honesty of "951 OPEN, 11 COVERED": stated as classification only. B2 `state` is `CLASSIFIED_REPLAY_OPEN`, `not_done` reads "No replay was run and no evidence was created ... The blocker is not closed", and the record limits name AST equality as the weakest judgement. The 30 NO_PRODUCT_DELTA rows themselves keep evidence state OPEN. I find no wording that presents it as closure.

## Check 5: B1 and B6

- B1 (OPEN): exact. Source `A5_007_EXACT_BLOCKERS.md` B1; the named path `sqlite_provider_invocation_store.py` is named in `_afs_w2_09_prod_delta.py` at the base and `e62ffb538` is an ancestor (my `git grep` and `merge-base`). The five paths that the static match lists as unscoped (`nexus/handoff/coordinator.py`, `nexus/planning/{nexus_llm_plan_builder,nexus_plan_bridge,task_planner}.py`, `nexus/retry/retry_engine.py`) have 0 hits in `tests/qualification/roadmap_replay_x` at the base (my `git grep`). Owner and unblocking input are given, but the text says "ECS-S5-31 part 2"; the specification has no parts of ECS-S5-31 (V2-5, LOW).
- B6 (NOT_REPAIRABLE_IN_THIS_SCOPE): exact: missing input is a non-vacuous replay blocker register and the PT-PB decision (AFS-W5-02, Operator, not delegated); owner AFS-W6-04 (PT-Q05); revision is the base.
- Compatibility with acceptance of ECS-S5-30: compatible. The acceptance clause is classification with evidence and 0 UNKNOWN. ECS-S5-31 owns "targeted replays run; full requalifications bound to their owner or an exact blocker" and states "PT-Q gates stay with their ARCH-FREEZE owner; EC binds, never reruns them". Scoping of paths against ledgers and the gate-meaning change are replays and gate work, not classification. Neither blocker leaves a surface UNKNOWN: ROADMAP-REPLAY-X is FULL because of them, and that is the conservative direction. A5_007 assigns B1 and B2 to ECS-S5-30 "(classification)", which is done; it assigns B6 to "ECS-S5-30 or the gate owner", and the gate owner holds it.

## Check 6: do the rules reject a weakened class?

Different from the producer's (GOV-X with an irrelevant witness, ROADMAP-REPLAY-X on its six files):

| # | Mutation | Method | Result |
|---|---|---|---|
| A | GOV-X TARGETED_REPLAY on its three relevant `test_governance_e2e_*.py` files, with a claim | `build(only, judge_override)` then `problems()` | REJECTED: witness does not reach 8 behaviour-bearing paths; 14 changed modules beyond the set |
| B | DUP-X TARGETED_REPLAY on the eight first-step files | same | REJECTED: does not reach 11 paths; changed gate files without review; 48 beyond the set |
| C | TENANT-X NO_PRODUCT_DELTA (STRONG binding) | same | REJECTED: behaviour-bearing delta |
| D | PDC-X FULL without owner or missing input | same | REJECTED: two errors |
| E | CTRL-X TARGETED on a nonexistent file | same | REJECTED: witness missing |
| F | COMPAT-X TARGETED on its two r5 files | same | REJECTED |
| G | MCP-SERVER-X NO_PRODUCT_DELTA | same | REJECTED |
| M1 | B2 file: first behaviour row set to NO_PRODUCT_DELTA | on disk, cheap tests | caught: `test_b2_classifies_all_962_window_paths...` |
| M2 | classification file: PDC-X set to TARGETED_REPLAY | on disk, cheap tests (with M1) | caught: three tests (`required_evidence_fields`, `class_matches_its_derived_delta`, `no_row_stays_targeted...`); 4 failed, 17 passed |
| M3 | judgements file: blocker B6 state set to CLOSED | on disk, builder `--check` | caught: exit 1 "committed file differs from recomputation: structure" (the message does not name the cause) |
| M4 | builder `problems()` NO_PRODUCT_DELTA check disabled and TENANT-X lowered in the committed JSON | on disk, cheap tests | still caught by the independent tests `class_matches_its_derived_delta` and the negative test; 3 failed, 18 passed, exit 1 |

Design limits, not defects: witness reach is a static import closure (necessary, not sufficient, as the record says), and the second-level rule rejects every lower class on every row with changed modules beyond its set, which is all of them. So the checker cannot lower a row at all at this base; that is conservative and cannot be shown to accept a wrong lowering, but it also means a future legitimate TARGETED_REPLAY needs the second-level result to be zero.

## Check 7: reproducibility

`build_surface_classification.py --check` recomputes every git-derived part of `SURFACE_CLASSIFICATION.json` and `B2_PATH_CLASSIFICATION.json` at the pinned base from the committed `SURFACE_JUDGEMENTS.json`: exit 0 in 168.7 s. The committed JSON equals the builder output. `test_check_reproduces_the_whole_file` passes in the test run.

## Findings

Ratings: HIGH = a wrong class on a surface; MEDIUM = a wrong class on a path, or evidence that can hide a wrong class; LOW = disclosure or wording.

| Id | Severity | File:line | Required change |
|---|---|---|---|
| V2-1 | MEDIUM | `B2_PATH_CLASSIFICATION.json:3954` (`intergrax/application_runtime_graph.py`), `:15108` (`intergrax/scaffold/build_deploy_doc.py`); rule at `build_surface_classification.py:291-298` | A rename with a changed byte is `textual` and NO_PRODUCT_DELTA while a byte-equal rename is `moved` and FULL. Classify any rename (old path not equal new path) as `moved` or FULL, then regenerate; B2 totals become 28 NO_PRODUCT_DELTA and 934 FULL (27 and 935 with V2-2). No surface class moves (all eight surfaces that contain these paths are FULL). Add a test that no `R` row is NO_PRODUCT_DELTA. |
| V2-2 | MEDIUM | `B2_PATH_CLASSIFICATION.json:6078` (`intergrax/applications/harness/external_project/README.md`); rule `build_surface_classification.py:296-297` (every `.md` is `record_text`) | The README is a template copied by `init_project.py:21` and its content changed; classify it FULL. Replace the extension rule by one that excludes documents read or copied at runtime (templates under `intergrax/`, files named by a test or script such as `LKW_PLATFORM_CERTIFICATION_MATRIX.md` at `B2_PATH_CLASSIFICATION.json:1698`), or list those as an explicit FULL exception set. |
| V2-3 | MEDIUM | `SURFACE_CLASSIFICATION.json:4881` (GOV-X `path_set`), `:10518` (DUP-X `path_set`); record line 61; test lines 107-112 | GOV-X: add the 21 changed modules under `intergrax/runtime/governance` and `intergrax/runtime/policy` (for example `governance_policy_decision_evidence_recording.py`, `policy_actions.py`, `pre_output_policy_bridge.py`, `pre_context_policy_audit.py`, `continuity_providers/*`) or state in the record that GOV-X was only partly repaired; the F4 wording "Repaired GOV-X" overstates it. DUP-X: about 30 changed `*_wiring.py`, `*_composition.py` and registry modules are outside the set. The record's limits already say deltas are lower bounds, so no class changes. Extend the test to assert every module the first verdict named. |
| V2-4 | MEDIUM | `SURFACE_JUDGEMENTS.json:64,119,137,158,262,362` (`owner_task_missing`: SKILL-X, CONFIG-X, GOV-X, CTRL-X, EBH-5/6, PDC-X) | Six FULL rows have no owner task. They are stated in the rows, but they are not in `blockers` and no row names who decides to create the task (the record calls it a requirement change). Add one blocker entry per row (or one entry for the six) with: missing input, decision owner, revision, unblocking input, addressed to ECS-S5-31, so that ECS-S5-31 binds an exact blocker and not a free text. Not a reason to lower any class. |
| V2-5 | LOW | `SURFACE_JUDGEMENTS.json:9`, `:280` | Replace "ECS-S5-31 part 2" with the actual unit of ECS-S5-31 (the specification has no parts). |
| V2-6 | LOW | `SURFACE_CLASSIFICATION_RECORD.md:66` (F9 row) | Say that only `unit-tests.yml` (GOV-X) and `enterprise-*.yml` (ENT-AUDIT-X) are bound; other workflow changes are bound to no row. |
| V2-7 | LOW | `build_surface_classification.py` (`--check` failure message) | The `--check` message for a changed judgement is only "structure"; print the differing keys. |

## Runs

| Run | Command | Exit |
|---|---|---|
| Start | `git fetch origin development`; `git switch -C ecs-s5-30-v2 origin/development`; `merge-base --is-ancestor 8db4d1fc5 HEAD` | 0 |
| Builder check (bounded, 168.7 s) | `igx_bounded run --name ecs-s5-30-v2 -- python .../build_surface_classification.py --check` | 0 |
| Test file once (bounded, 197 s) | `uv run pytest tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py -q` | 0 (24 passed) |
| Own delta | `.tmp/delta.py` (git diff by path set) and coverage scripts | 0 |
| Mutations A to G | `.tmp/mut.py` (bounded, 65 s) | 0 (all seven REJECTED) |
| M1+M2 | cheap tests (`-k "not reproduces and not recomputed"`) | failures seen (4 failed, 17 passed); exit code not captured (output piped) |
| M3 | builder `--check` (bounded, 151.9 s) | 1 (caught) |
| M4 | cheap tests | 1 (3 failed, 18 passed) |
| After each mutation | `git checkout -- docs/.../ECS-S5-30`; `git status --short` | empty |

No surface replay, no PT-Q gate, no `tests/qualification/pdc_x`, `dup_x`, `roadmap_replay_x` or `ebh_7` run.

## What I did not verify

- The AST kind split for the 932 FULL B2 paths and for the other 400-plus delta paths of the 17 rows: I trust it; I read the diffs of 13 of the 30 NO_PRODUCT_DELTA B2 paths (all 10 `.py`, three documents), not the other 17 documents (README and BUILD_AND_DEPLOY files).
- That any witness or replay passes at the base; the three first-step lists were not run.
- Path-set completeness for the 13 rows not named in check 3 (TOOL-LIFE-X, SKILL-X, DIST-SCALE-X, TENANT-X, CONFIG-X, CTRL-X, TRACE-X, STATE-X, COMPAT-X, EBH-5/6/7, ENT-AUDIT-X, IIAC and the Tier-3 scan roots of PDC-X); the second-level check reports changed modules beyond every set and I did not review them.
- The PDC-X claim of 12 removed and 19 added test functions, and the "no equivalent" judgement for six ticket tests.
- The text of the judgements of F8 beyond the existence of the cited commits; whether any owner node PT-Q05 to PT-Q13 will accept the work.
- That the three product commits after the base leave every class unchanged beyond JSON path-set membership.
- Dynamic imports, string-registered modules and data-read paths (the record's own "not proven").
