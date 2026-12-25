> Auditor's record (AFS-W7-05-P43, repeat stage audit of HARNESS-W7 and HARNESS-W8), saved verbatim, 2026-12-23.
> Transcribed verbatim; the transcriber changed no word.
# Independent stage audit record: HARNESS-W7 and HARNESS-W8 (AFS-W7-05-P43)

- **Item:** AFS-W7-05-P43
- **Role:** independent, read-only stage auditor
- **Date:** 2026-12-23
- **Tree:** `D:/Projekty/intergrax/.claude/worktrees/agent-a5c0f25993c660e19`
- **SHA:** `fb8571ab6fbfd9a940dd49f2900828d7ea14e93a`. HEAD was the same and `git status --short` was empty at the start, after the tests and at the end.
- **Independence:** I was not the first auditor (AFS-W7-05-P38) and not the implementer of the corrections. I judged the records as they stand now. I edited no file, changed no git state, and declare no certification, G6 or IIAC PASS. I close no register row.

**Result:** HARNESS-W7 REJECT, HARNESS-W8 ACCEPT with audit-depth limitations.

**Path abbreviations** (relative to the tree)

| Short | Path |
|---|---|
| Q | `docs/project/maintainers/qualification/` |
| W7 | Q`HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` |
| W8 | Q`HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md` |
| RM | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` |
| SPEC | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |

## 1. Commands

Each test command ran once, serially, without xdist and without `-p no:cacheprovider`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `git rev-parse HEAD`; `git status --short` (start, after tests, end) | 0 | expected SHA, clean |
| 2 | `git diff --stat db5f50fbab HEAD -- intergrax agents applications tests testing_support scripts` | 0 | empty: code equals the re-run SHA |
| 3 | `git diff --stat ea0ab5511c db5f50fbab -- <same paths>` | 0 | empty |
| 4 | `uv run --no-sync python -m pytest <3 host_01 files, 2 bg_01 files> -q --tb=short` | 0 | **42 passed, 0 failed**, 10.08 s |
| 5 | `... test_npsc4_2_residual_compatibility_gate.py` | 0 | **27 passed, 0 failed**, 3.63 s |
| 6 | `... tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py` | 0 | **50 passed, 0 failed**, 5.39 s |
| 7 | `grep -rn execution_wiring tests/qualification/bg_01/ --include=*.py` | 1 | no match |
| 8 | `git blame`, `git merge-base --is-ancestor`, `git show`, `git grep`, `git log -S` | 0, or 1 where "not an ancestor" was the answer | cited below |

## 2. HARNESS-W7 claims

| Claim | Judgement | Evidence |
|---|---|---|
| Status READY FOR AUDIT, "not closure" (W7:3, :199-201, :262-277) | Verified | No closure or acceptance is written in the record |
| HOST-Q1..Q12 PASS (W7:79-90) | Verified at gate level | Command 4. Source search found no production `run_task(` or `_execution_adapter =` in host directories and no NexusLoop import in hosts or `intergrax/applications` |
| Dated statement on `InMemoryAsyncTaskIndex` (W7:98) | Verified | At `5d5442dae7`, `async_task_dispatch.py:119-120` raises TypeError |
| Current fact replacing it (W7:100) | Verified | `async_task_dispatch.py:18, :27-45, :116-129`; change in `a7982d3750` |
| "Tenant 16Q PASS" (W7:104) | Not verified, but no longer claimed as current | W7:106 withdraws the run #4 basis and writes no new verdict |
| Pyright: 30 pre-existing, "0 new errors introduced in this session" (W7:110-114) | Not verified (not repeated); limited to its session | See section 5. The target list is elided with "…" |
| Session runs (W7:118-123) | Not reproducible as written | Run #3 names no files; run #4 has no node IDs or command |
| **`test_bg_01_gates.py` "still imports removed ... execution_wiring" (W7:140)** | **False at this SHA** | Command 7 finds nothing; W8:63 records the fix. Undated, present tense |
| **`test_ue_9a_background_identity_redelivery.py` "missing `REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION` import" (W7:141)** | **False at this SHA** | Imported at line 80, used at :259, :598, :698. Undated, present tense |
| Local venv incomplete (W7:143) | Not verified | Describes the submission-time environment |
| Run #4 "UNCLASSIFIED — EVIDENCE GAP" (W7:144) | Verified | Q`enterprise_campaign/ECS-S3-09/W7_RUN4_RECONSTRUCTION.md` |
| Two residual nodes pass at `3b074fe19` (W7:145-146) | Supported by an artefact | Q`enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md` (2 passed). That commit is not an ancestor of HEAD; `e4f72c4ec`, stated to be code-identical, is |
| Blocker count withdrawn (W7:148, :256) | Verified | No "= 0" remains as a live claim. The old value is still visible at :310 |
| Production delta 0 (W7:185, :247) | Not contradicted | Statement about the submission |
| Demo allowlist count 1 (W7:215-218) | Verified | `test_npsc4_1_execution_boundary_hardening_gate.py:94-97` |
| CLI dated statement and current fact (W7:227) | Verified | At `5d5442dae7`, `external_work.py:65, 76, 172, 217, 320`; now `cli_commands.py:33, 58, 261, 273`; no `offline_demo` under `intergrax/`; change in `8bfee643f2` |
| Re-run at `db5f50fbab` (W7:280-302) | Partly repeated, consistent | Section 4 |
| Pyright 32 errors, 3 on later-changed lines (W7:280-302) | Blame verified, count not repeated | `queue_worker_wiring.py:254` (`5f88e81103`), `:351` (`1919cc7ad2`), `host_task.py:402` (`52b16132fd`), all later than `5d5442dae7` |
| **"Classification: the run #4 failures do not reproduce at the current head" (W7:314)** | **Not supported** | Failures that cannot be identified cannot be shown not to reproduce. It conflicts with W7:144 and :148 |
| 592 passed, 1 failed (W7:314) | Supported by an artefact | Q`enterprise_campaign/ECS-S3-09/V_AUD_FINAL_REVERIFICATION.md:58` |
| "The record text above is unchanged" (W7:306, :314) | Outdated, minor | True on the notes' dates (2026-11-17, 2026-12-12). The text was corrected on 2026-12-23 |

W7:314 does limit itself: it says the run is "scoped replacement evidence for those files, not a reconstruction of run #4". The classification sentence still goes further than that evidence allows.

**Corrections and history.** In `git diff ea0ab5511c HEAD`, the corrections are marked and dated. Old statements are kept as dated text, except the blocker counts, whose withdrawal is disclosed. I found no silent rewriting and no added verdict. The correction pass missed W7:140, :141 and the classification in :314.

## 3. HARNESS-W8 claims

| Claim | Judgement | Evidence |
|---|---|---|
| Status READY FOR AUDIT (W8:3) | Verified | No closure is written |
| W7 "independently closed" is not supported by an audit artefact (W8:12-19) | Verified | No audit artefact at `5d5442dae7` was found |
| Three drift fixes (W8:59-65) | Verified for the two W7 rows above | Command 7 and test line 80. bg_01 is green in command 4 |
| BG-Q1..Q15 PASS (W8:67-87) | Verified at gate level | Command 4. The gates are mostly structural |
| Tenant 16Q, #14 N/A (W8:107-124) | Partly verified | Command 6 passes 50/50. I did not re-derive each answer |
| Pyright 4 errors, "0 new from BG-01 qualification edits" (W8:141-145) | Not repeated; not contradicted | Section 5 |
| Session runs 22; 21; 4; 39 passed + 1 failed (W8:149-154) | Historical, not repeated at that SHA | The failing node is named |
| npsc42 node now green (W8:156, :229) | Verified | Command 5 |
| Resolving commit not established; `59d0fe5d7f` changed the gate (W8:229) | Verified | `59d0fe5d7f` is not an ancestor of `3a9b58e6fa` and is an ancestor of HEAD. It adds the execution-prefix exemption and the materialize-caller allowlist |
| "Strong typing PASS (scoped)" (W8:169) | Not fully verified | It concerns `Any` at transport payloads, not a Pyright result. I did no full scan |
| Regression protection PARTIAL (W8:180) and tracked debt (W8:196) | Verified as dated submission text | W8:201 |
| "IN-SCOPE BLOCKER = 0 · unclassified findings = 0" (W8:199) | Submission-time statement, not relied on | W8:201 dates it, reports the first audit's finding and writes no new count. The one failure behind it was named and is now green |
| Re-run at `db5f50fbab` (W8:213-238) | Partly repeated, consistent | Section 4 |
| Pyright 9 errors, 7 on changed lines, 2 on unchanged lines (W8:231-238) | Blame verified, count not repeated | `e169e7d815`, `abd49e81b3`; unchanged lines date from `91f6c86408` and `c3d5e377db` |

**npsc42 caveat.** The node became green after the gate's own rules changed. W8:229 discloses this. It does not cite the record of that change, Q`EBH_7_NPSC_ALLOWLIST_REFRESH_RECORD.md`. The green result shows conformity to the current gate, not to the gate that failed at submission.

**Corrections and history.** W8 changes are annotations and dated notes. No verdict was added.

## 4. Re-run sections

Both sections state commands, exit codes, counts, environment and SHA. The code at `db5f50fbab` equals the code at the audited SHA (command 2).

| Gate | Recorded | Mine | Match |
|---|---|---|---|
| A: host_01 + bg_01 | 42/0, exit 0 | 42/0, exit 0 | yes |
| W8 E: npsc42 gate | 27/0, exit 0 | 27/0, exit 0 | yes |
| W7 G: B4 tenant isolation | 50/0, exit 0 | 50/0, exit 0 | yes |

**Recorded runs I did not repeat:**
- W7 and W8 gate B (22/0)
- W7 gate F (25/0)
- W8 gate C (21/0) and gate D (4/0)
- both Pyright runs
- the two-directory pytest form recorded with exit 4
- every submission-time session run

Static counts of test functions are consistent with the recorded numbers for gates B, F, C and D.

## 5. Pyright

**Is "0 new" still claimed?** Yes in both records, each limited to its own work:
- W7:113: "0 new errors introduced in this session (production unchanged)"
- W8:145: "**0 new** from BG-01 qualification edits"

Neither claims zero new errors at the current head.

**Does the rise falsify those claims?** No, on the evidence I have:
- **W7:** three current errors are on lines changed by commits later than the record.
- **W8:** seven of nine errors are on later-changed lines. `identity_persistence.py:271` corresponds to the recorded DocumentStore error.
- **W8, the ninth error**, `tests/fixtures/harness_host_task_execution.py:81`, is on an unchanged line, which could suggest a missed error. The called function changed instead. At `3a9b58e6fa`, `environment_host_task_execution.py:45` accepted `EffectiveProfileRevisionAdmissionPort | None`; now line 46 does not accept `None`. `git log -S` names `65f7e1ef48` (2026-10-07) for that change. W8 does not explain this.

**Classification: an open finding, not a failed claim.**
- SPEC:139 requires a finding to name "the mandatory condition, the violation and the evidence". No Pyright threshold for these stages appears in the records, the roadmap rows or the specification.
- SPEC:160 requires typing gates to pass for product-change tasks. These stages record a production delta of 0.
- The typing baseline belongs to AFS-W2-04 (SPEC:253-261) and AFS-W3-17 (SPEC:562).
- I found no CI workflow that runs Pyright.

The additional errors are not triaged in the records, and I did not find them in the deferred register. They should be handed to the typing work.

## 6. W7 run #4: the 7 unidentified failures

- **Does the record make a claim that depends on them?** Yes, W7:314, "the run #4 failures do not reproduce at the current head". W7:144, :148 and :256 make no such claim.
- **Is an ACCEPT possible without a ruling?** No. RM:358-368 requires "no unresolved blocker in the stage scope". Seven tenant or identity failures of unknown cause leave that undecided. The passing B4 run does not identify them.
- **Which ruling is missing?** A decision on whether the 7 unidentified failures of W7 run #4 are accepted as a bound limitation for the HARNESS-W7 stage.
- **Whose ruling?** The Operator's. SPEC:137 (1.8a rule 3): "Reserved to the Operator and not delegated: … waivers and tolerance of a red test …; acceptance of a RESIDUAL, accepted limitation or deferral". `W7_RUN4_RECONSTRUCTION.md` also calls it "a D-2 decision of the Operator".

**Existing rulings do not supply it:**
- EDER-F-0075 is EXCEPTION_ACCEPTED as "known limitation (lost evidence)" (Q`arch_freeze_program/eder_triage/EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md:32`). Its row says it is not a closure and is to be reopened when W7/W8 closure is relied on.
- OD-AF-52 covers nine other rows.
- Q`ARCH_FREEZE_DEFERRED_FINDINGS.md:67` (DF-052) still lists this ruling as outstanding.

W7:148 does not mention the EDER-F-0075 exception. It should.

## 7. Roadmap and register

**Roadmap**
- RM:484 and :485 say "CLOSED" with "exact-SHA audit accepted" at `5d5442dae7` and `3a9b58e6fa`. **Unsupported:** those are the producer commits and I found no audit artefact at them. The rows do disclose that no independent acceptance stamp exists inside the records.
- RM:2109 and :2110 say "CLOSED / independently accepted", with the annotation "not supported by it; status text unchanged".
- RM:396-400 treat such wording as historical with "no independence implied", and keep DP-09 open.
- No roadmap row cites the first stage audit (AFS-W7-05-P38). Q`HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:29-30` also lists both stages as CLOSED.

**Register** (Q`enterprise_debt_register/register.jsonl:763, :767`)

| Row | Closure condition | Literal content met? | Closable? |
|---|---|---|---|
| EDER-D-0524 | "A non-author confirms the HARNESS-W7 row (RM:482) says no independent acceptance stamp exists inside the qualification record" | Yes; the row is now RM:484 | **No** |
| EDER-D-0528 | The same for "the HARNESS-W8 row (RM:483)" | Yes; the row is now RM:485 | **No** |

- **Why not closable:** both rows are TRIAGED with `needs_independent_audit = yes` and an audit reference with verdict FAIL.
- **What closure needs:** the register README (:54, :69) requires closure evidence, the closing SHA, closer, reviewer and an independent G6 auditor session. This audit is not that session.
- **Related row:** EDER-F-0074 (status wording differs between records and roadmap) is a scoped exception, with closing evidence bound to AFS-W7-05.

## 8. Limitations of this audit

- Only three test commands were run. The runs in section 4 were not repeated, including Pyright.
- The HOST-Q and BG-Q answers were checked through their gates and targeted source search. Many gates are structural.
- The 16 tenant answers were not re-derived one by one.
- No live broker, provider or multi-process run was made.
- "No audit artefact found" means not found in this repository tree.

## 9. Verdicts

### HARNESS-W7: REJECT

1. **W7:140** states an import that no longer exists, in undated present tense.
2. **W7:141** states a missing import that is present, in undated present tense.
3. **W7:314** classifies unidentified failures as not reproducing, which its evidence cannot support and which conflicts with W7:144 and :148.
4. **Missing:** the Operator ruling on the 7 unidentified failures for this stage.

The three first-audit failures (W7:98, the CLI row now at :227, and the blocker count) are repaired. Product behaviour is not a reason for this verdict: every test I ran passed.

**What would change it:** date or correct W7:140 and :141, withdraw the classification in :314, and obtain the Operator ruling. With the text repaired but no ruling, the verdict would be NOT DETERMINABLE. A re-audit is needed in either case.

### HARNESS-W8: ACCEPT

No current-fact statement in the record was found false, and the npsc42 failure is green in my own run. The acceptance covers the record at this SHA and is limited only by my audit depth:
- Pyright, gates B, C and D were not repeated.
- The tenant answers and the scoped `Any` claim (W8:169) were not fully re-derived.

**Open findings that do not block it:**
- **FOLLOW-UP:** triage the additional Pyright errors under the typing work.
- **FOLLOW-UP:** cite `EBH_7_NPSC_ALLOWLIST_REFRESH_RECORD.md` at W8:229.
- **FOLLOW-UP:** correct or annotate the roadmap wording in section 7.

**What would change it:** a failure in a run I did not repeat, evidence that any of the 9 Pyright errors came from the BG-01 edits, or a ruling that sets a Pyright threshold for this stage.

This ACCEPT does not close the roadmap row or EDER-D-0528.

DONE: HARNESS-W7 REJECT, HARNESS-W8 ACCEPT, host_01+bg_01 42/0, npsc42 gate 27/0, tenant 50/0