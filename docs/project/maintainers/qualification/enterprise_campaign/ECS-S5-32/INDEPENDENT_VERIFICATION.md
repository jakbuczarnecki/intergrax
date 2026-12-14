# ECS-S5-32-V: independent verification (V-AUD) of the Campaign C dossier

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-32 (acceptance: "2/2 findings dispositioned; 18/18 surfaces classified, 0 UNKNOWN; replays and bindings complete; dossier independently verified and reproducible"; evidence V-DSP, V-AUD; section 1.8).
Verified revision: `development` @ `8bd8336135cffeeda9cd5fdb666aa14eaabecbe9` (PR 1853, the dossier). The producer read its inputs at `1ba9fbeb8c601dd0ccb305b0a4916f5db59cd991`; 8 commits lie between the two and none touches the FRZ matrix, the SHA ladder or the ENT-AUDIT-X baseline pin (`git log 1ba9fbeb8..HEAD -- <those three>` is empty).
Verifier: igx-implementer sub-agent. I wrote none of the material (dossier, ECS-S5-28..31 records, classifier) and fixed nothing. Every mutation below was temporary and restored; `git diff` is empty afterwards.

## Overall verdict: NOT ACCEPTED (as closure of Campaign C); the dossier itself is ACCURATE and REPRODUCIBLE

The dossier is a faithful record: every number, class, revision and exit code I re-derived matches, and it states its own NOT MET honestly. It cannot be accepted as closing Campaign C because the literal clause "2/2 findings dispositioned" is NOT MET and nothing at this revision lifts either blocker. Nothing here is agent-correctable that would change that.

## Verdict per clause (literal acceptance)

| Clause | Verdict | Basis |
|---|---|---|
| 2/2 findings dispositioned | **NOT MET** | Section 1.8 defines a disposition and says "An exact blocker is not a disposition". Both records split the finding into a delivered part and an exact blocker (A3-004 part 2; A6-004 part (b) and pin re-promotion). Both independent verdicts are `CONFIRMED_SCOPED`, and both say the finding stays `PLANNED` (matrix rows re-read: `PLANNED`, `PLANNED`). The dossier's literal reading is right. |
| 18/18 surfaces classified, 0 UNKNOWN | **MET** | Recomputed from `SURFACE_CLASSIFICATION.json`: 18 rows, 18 distinct surfaces, 17 `FULL_REQUAL_REQUIRED` + 1 `NO_PRODUCT_DELTA`, 0 UNKNOWN, `surface_count` 18. R2 verified here (below), which closes the residue "no independent verdict covers R2" for V2-1 to V2-7. |
| replays complete | **MET (vacuous for targeted; residue disclosed)** | 0 surfaces are TARGETED_REPLAY, so no targeted replay is required. REPLAY_1 and REPLAY_2 are recorded correctly. REPLAY_2 is red (5 failed); that is a recorded red gate owned elsewhere, not a missing replay. |
| bindings complete | **MET (record only)** | 17 of 17 FULL surfaces carry an owner task or an exact blocker with all four fields. No surface is requalified; every owner is planned (ladder NOT SET). |
| dossier independently verified | **MET by this record, for the dossier as a record** | Not a verdict on closure. |
| dossier reproducible | **MET** | Below. |

## 1. Reproducibility

| Run | Result |
|---|---|
| `build_campaign_c_dossier.py --check`, clean tree | exit 0, "no drift" |
| append a line to input `ECS-S5-31/REPLAY_1.md` | exit 1, "DRIFT: CAMPAIGN_C_DOSSIER.json differ from the inputs" (restored by `git checkout`) |
| change one value in `CAMPAIGN_C_DOSSIER.json` ("NOT MET" to "NOT MET2") | exit 1, DRIFT json (restored). A first sed attempt matched nothing, `git diff --stat` showed no change, so I redid it with a pattern that matched. |
| append a line to `CAMPAIGN_C_DOSSIER.md` | exit 1, DRIFT md (restored) |
| after restore: `git diff --quiet` | exit 0 (empty); `--check` again exit 0 |
| `uv run pytest tests/qualification/enterprise_campaign/s5_30 .../s5_31 .../s5_32` (one package, via `igx_bounded` run `s532v`) | wrapper exit 0, **55 passed** in 188 s |

Note: the input mutation made the JSON differ, while the MD drift message for it was not shown (the check stops at the first differing file); this is a message detail, not a hole.

## 2. Findings A3-004 and A6-004

- Records and verdicts opened: `ECS-S5-28/A3_004_DISPOSITION_RECORD.md` (blocker at section 4), `ECS-S5-28/V_AUD_INDEPENDENT_VERIFICATION.md` (row 14 `CONFIRMED_SCOPED`: "part 2 is an EXACT BLOCKER, not a disposition"; overall `CONFIRMED_SCOPED`, "A3-004 is not closed and stays PLANNED"), `ECS-S5-29/A6_004_DISPOSITION_RECORD.md` (section 3, "EXACT BLOCKER (not a disposition): D-5"), `ECS-S5-29/V_AUD_INDEPENDENT_VERIFICATION.md` (`CONFIRMED_SCOPED`, "the verification does not assess whether re-promotion would resolve part (b)").
- Is NOT MET right? Yes, under 1.8. One caution for the orchestrator: the contract C-DSP reads "one disposition per item with evidence link, or an exact blocker", so a record with a blocker is a valid C-DSP record. The ECS-S5-32 acceptance word is "dispositioned", which 1.8 reserves for delivered fix, completed requalification, settling decision, justified no-action or Operator-accepted limitation. The two readings differ; the literal one is NOT MET. Which reading governs is for the Operator (see section 6).
- Four fields: A3 blocker names missing input, owner (HIST campaign / ARCH-FREEZE; Operator-reserved promotion), unblocking input (ladder G2/R/FCS and a replay at that revision). A6 names missing input (D-5), owner (deciding authority, not an agent), unblocking input (D-5 decision, then re-promotion through `iiac_baseline_promotion.py`). Neither record has a separate "Revision" line in its blocker section; the dossier supplies the record header revision (`a29a917f6`, `2b9dd4c47`) and says so as "Revision". That is acceptable (A6 also quotes the pin and the regenerated digest at its revision), but the revision is inherited, not a stated field of the original blocker. The A3 owner is a campaign name, not a task id.
- Re-probe at `8bd8336` whether later merged work lifts a blocker:
  - FRZ-BND-05, FRZ-PRD-07, FRZ-BND-01: all `OPEN` in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (lines 11, 15, 155).
  - SHA ladder: G2, R, FCS, M3, AUDIT_EXECUTION_SHA, CERTIFICATION_PUBLICATION_SHA all `NOT SET`.
  - `git grep` for `T-B7-PROMOTE`, `TRAIN_PIN` outside the enterprise campaign: only planning rows and old closure notes, no promotion or replay.
  - D-5: baseline pin `check_manifest_digest` is still `0fe966e43a10...1b8b`. The hits of "D-5" in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (EXEC-ENV-W1-D5), the delegated-decisions file and `ENT_AUDIT_X_IIAC_CLOSURE_MATRIX.md` are other decisions named D-5 (known-red policy, REJECTED rows, OD-ENT-02 verifiers), none re-promotes the IIAC pin. `D5_PIN_DECISION_REQUEST.md` has no decision record.
  - The 8 commits since the producer revision (AFS-W3-22-P7/P4, AFS-W2-08-P61, ECS-S5-34-T2, ECS-S2-01-GATE-V, the dossier) add nothing to either blocker.
  - Conclusion: the dossier's finding "neither blocker is lifted" is correct at my revision.

## 3. 18 surfaces and R2

- Recomputed counts: see the clause table. Binding states from `REQUALIFICATION_BINDINGS.json`: BLOCKED 2 (SKILL-X, PDC-X), BOUND 10, ROW_BOUND_SURFACE_BLOCKED 4 (CONFIG-X, GOV-X, CTRL-X, COMPAT-X), PARTLY_BOUND_PARTLY_BLOCKED 1 (EBH-5/6/7), NOT REQUIRED 1 (CODEOWNERS_DELTA). The dossier's counts match.
- The 17 FULL rows each have a non-zero behaviour-bearing delta in the file; the one NO_PRODUCT_DELTA (CODEOWNERS_DELTA) has a zero delta and `path_set` 0. All commits cited (`5da1f1462`, `cee8531e6`, `3b6cfd043`, `1ba9fbeb8`) exist and are ancestors of the verified revision.
- R2 (PR 1753, `ee34255f3`) judged per V2 finding, from the committed classifier output and tests (the 55-test run includes the `test_v2_*` tests; all passed):

| V2 | Verdict | What I checked |
|---|---|---|
| V2-1 rename | RESOLVED | `B2_PATH_CLASSIFICATION.json`: all 16 `R` rows are `moved` and FULL; `application_runtime_graph.py` and `build_deploy_doc.py` are FULL; test `test_v2_1_no_renamed_path_is_no_product_delta_in_b2` passes. B2 now 950 FULL, 12 NO_PRODUCT_DELTA (the V2 estimate of 934/28 differs because of V2-2, direction safe). |
| V2-2 doc role | RESOLVED, conservative | external_project README is FULL with `document_readers` "shipped". The 12 NO_PRODUCT_DELTA are 8 `.py` (textual) and 4 documents. For the 4 documents I grepped the stem (`DOCKER_VERIFY_RUNBOOK`, `ASK_WORKSPACE_DISCOVERY`, `KNOWLEDGE_ACCESS_IMPLEMENTATION_CONTRACT`, `USER_JOURNEY`) in code and config roots at base and at HEAD: hits only in other Markdown, no code reader. The stem rule is broad (16 documents became FULL), which errs toward FULL. |
| V2-3 path sets | RESOLVED for the two sets, DISCLOSED for the rest | GOV-X path set 117 files (the governance, policy and `contracts/governance` trees; the four modules the verdict named are in it, `continuity_providers` 8 files); DUP-X 194 files incl. 81 wiring or composition modules. Every row lists `changed_beyond_set` and its length equals behaviour-bearing plus textual counts for all 18 rows (checked). The record no longer calls GOV-X repaired (line 61, 76). Still open by design: the one-level import resolution does not find dynamic imports, string-registered modules or data reads (stated in each row); no verifier has reviewed the path sets of the 13 other rows. A limit, not a wrong class. |
| V2-4 owner gates | RESOLVED (moved to ECS-S5-31-RR) | The six rows have a four-field exact blocker in the bindings (SKILL-X, CONFIG-X, GOV-X, CTRL-X, EBH-5/6/7, PDC-X). |
| V2-5 wording | PARTLY | `SURFACE_JUDGEMENTS.json` and the record are corrected; `REQUALIFICATION_BINDINGS.json` lines 224-225 still say "part 1/part 2" (the producer disclosed this). Wording only. |
| V2-6 `.github` | RESOLVED | 14 changed `.github` files since the earliest qualified revision (`git diff`): 11 listed in `unbound_changes`, each with a reason, plus `unit-tests.yml` and `enterprise-*.yml` bound. |
| V2-7 `--check` message | RESOLVED | `test_v2_7_check_failure_names_the_changed_judgement` passes; my own `--check` runs name the file. |

Result: the residue "no independent verdict covers R2" is closed for V2-1 to V2-7 by this record. It is not a third `ECS-S5-30` verdict file; if the Operator wants one, it is a separate item. I did not independently rerun `build_surface_classification.py --check` as its own step (the run exceeded the shell limit and its exit code was masked by a pipe); `test_check_reproduces_the_whole_file` in the 55-test run does the same comparison and passed.

## 4. Replays and bindings

- Every TARGETED_REPLAY surface has a replay: none exists (0), so the clause is vacuous. REPLAY_2 itself says "Not applicable in the corrected classification (0 TARGETED_REPLAY)".
- REPLAY_1 (`cee8531e6`, DUP-X, 3 files): exit 0, 32 passed, 0 failed. Matches the dossier. REPLAY_2 (run `s531rr`, `3b6cfd043`, 9 files): exit 1, 114 collected, 109 passed, 5 failed (2 in `..._b6_r2_reconciliation.py`, 3 in `..._mechanical_exit_gates.py`). Matches. The bindings test is quoted as exit 0, 3 passed on an uncommitted tree at `3b6cfd043`; the dossier says "uncommitted tree", correct.
- Quoted evidence: all 29 file:line:quote entries in `REQUALIFICATION_BINDINGS.json` match the cited line text at this revision (script check, 0 mismatches).
- Owner tasks: I opened 22 distinct owner ids in `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. 19 have `####` headers (AFS-W2-05 l.239, W4-01 l.761, W4-02 l.773, W5-01 l.856, W5-02 l.867, W5-10 l.948, W6-03 l.1002, W6-04 l.1011, W6-05 l.1020, W6-06 l.1029, W6-07 l.1038, W6-08 l.1047, W6-11 l.1074, W6-13 l.1094, W7-02 l.1121, W7-04 l.1141, W7-05 l.1151, W7-06 l.1162, W7-07 l.1171); AFS-W7-12, W7-17, W7-18 are rows of the family table (l.1198, 1203, 1204: OBS, REL, RPL). Titles fit the bound surfaces (W6-03 TOOL-LIFE-X/DIST-SCALE-X audits; W6-06 tenant, production-architecture, MCP; W6-08 ENT-AUDIT runs; W7-07 composition re-validation for COMPAT-X).
- BLOCKED and row-bound surfaces opened: SKILL-X and PDC-X appear in the specification only in AFS-W6-13 legacy refs (l.1095) and norm N3 (l.1341), so "no task audits it" is right; CONFIG-X, GOV-X, CTRL-X have FRZ rows accepted by family (e.g. l.1409-1410, l.1426-1431, l.1489) but no surface task; COMPAT-X rows FRZ-CMP-01..08 name AFS-W2-05 and AFS-W7-07 (l.1463-1468); EBH-5/6/7 FRZ-PRD-08 (l.1519). All eight blockers carry missing input, owner, revision, unblocking input. Arithmetic: 15 surfaces with owner tasks, 8 with blockers, 6 with both: matches the dossier.
- Weak points disclosed, not wrong: SKILL-X and PDC-X blockers use "M3 NOT SET" or a past closure commit as revision; ROADMAP-REPLAY-X is `BOUND` with a red gate and a blocker.

## 5. Input oddities (dossier section 6) and others

No oddity changes a clause result:
1. "part 1 / part 2" wording in the bindings: wording only.
2. B1 state `OPEN` in judgements versus `PATH_SETTLED_PART_1_OVERTAKEN_RED_AT_HEAD` in bindings: the dossier uses the later state; no class or clause depends on it.
3. REPLAY_2 bindings test not run before its edits: only the green post-edit run is cited, and no clause rests on the earlier state.
4. DUP-X gate file re-pointed (4 to 3 assertions, substring checks): REPLAY_1 exit 0 is therefore weak evidence, but DUP-X is FULL and unrequalified anyway, so no class or clause moves.
5. Two wording corrections in the A3-004 record (rows 2 and 11 of its V-AUD): wording, scope already CONFIRMED_SCOPED.
6. Found here: dossier section 3 lists "Aborted attempt of REPLAY_1: name ecs-s5-31, exit 4" twice; REPLAY_1 describes two different events (harness error, then a refusal because the name was already used). Cosmetic duplication in the generated text.
7. Found here: the ECS-S5-31 TOOL-LIFE-X note says the classification text "review NOT ACCEPTED (D-1)" is stale; the class stays FULL. No clause effect.

## 6. What is left

- Agent-correctable here (none changes the verdict): add the stated distinction of the two aborted REPLAY_1 attempts in the builder text; unify the "part 1/part 2" wording in the S5-31 bindings; state each blocker's revision as a field in the A3 and A6 records instead of inheriting the header. These are wording fixes in other items' files and a builder change; they are outside my write scope and optional.
- Owned by another campaign (needed to make clause 1 true): ARCH-FREEZE and HIST: ladder G2, R, FCS, M3 set; an independent targeted replay of FRZ-BND-05, FRZ-PRD-07, FRZ-BND-01 on that integrated revision; Operator promotion `T-B7-PROMOTE-BND` and `T-B7-PROMOTE-PRD`. ARCH-FREEZE owners: the 35 unscoped production paths and the two red counters of the ROADMAP-REPLAY-X gate (AFS-W2-03-P12, AFS-W2-08-P49/P50/P56/P57, AFS-W2-09-R2, AHS-XP-01/02/03/07; ECS-S6-01, AFS-W4-04, AFS-W6-04); the requalification of the 17 FULL surfaces by their owners.
- Operator decision: (a) the D-5 decision on re-promoting the IIAC baseline pin (blocks A6-004 part (b)); (b) promotion of the three FRZ rows; (c) whether "dispositioned" in ECS-S5-32 may be met by a delivered part plus an exact blocker (C-DSP) or only by a 1.8 disposition (recommendation: keep the literal reading, record Campaign C as closed-with-blockers for ECS-S5-42 and S6-01, and do not claim 2/2); (d) whether to add ARCH-FREEZE tasks for SKILL-X, PDC-X, CONFIG-X, GOV-X, CTRL-X, EBH-5, EBH-6 (a requirement change), or rule that accepted FRZ rows equal the surface verdict; (e) whether a formal third ECS-S5-30 verdict is wanted beyond section 3 here.

## Runs and exit codes

| Run | Exit |
|---|---|
| `git fetch origin development`; `git switch -C ecs-s5-32-v 8bd8336...` | 0 |
| `build_campaign_c_dossier.py --check` (clean) | 0 |
| `--check` after input mutation / JSON mutation / MD mutation | 1 / 1 / 1 |
| `--check` after restore; `git diff --quiet` | 0; 0 |
| `igx_bounded run s532v`: pytest s5_30 + s5_31 + s5_32 | 0 (55 passed) |
| ad-hoc read-only Python and `git grep` probes (counts, evidence lines, owner heads) | 0 |
| `build_surface_classification.py --check` | not recorded (tool call timed out into background and a pipe hid the code); covered by a passing test |

PT-Q gates and the replay gate were not rerun. No Docker, external service or secret was used.
