> Transcription note: transcribed on 2026-12-23 by the implementer of AFS-W7-05-P41 from the auditor's final message (the orchestrator's file copy).
> Transcribed verbatim; the transcriber changed no word.

# AFS-W7-05-P36: independent audit of the red-first evidence for NT-01..16 (DF-040, AFS-W6-02 condition 4)

## Header

- **Role and independence:** independent, read-only auditor. I did not produce the evidence judged here. I edited no file, created no worktree and changed no git state. This record is an audit finding. It is not an FRZ mark or an Operator decision.
- **Date:** 2026-12-23
- **Audit tree:** `D:/Projekty/intergrax/.claude/worktrees/agent-aae7a6b7c104481da`, branch `afs-w7-05-p27-nt-red-first`
- **Audited SHA:** `998eb3e76f940725a60844f89b9b89a0bfbb0102`
- **Main checkout:** read for specification section 1.8a, at `cd52492304400b576d63878cbca37fd6bf70091e`

**Short names used below**

| Name | File |
| --- | --- |
| REC | `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_P27_NT_RED_FIRST_EVIDENCE.md` |
| VER | `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md` |
| SPEC | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |
| REG | `tests/unit/campaign_b/_pt_t01_matrix.py` |
| Findings register | `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md` |
| Raw logs | `.tmp/session/p27/` in the audit tree (untracked scratch) |

**Commands**

| Command | Result |
| --- | --- |
| `git rev-parse HEAD` | exit 0, SHA above |
| `git status --short` | exit 0, empty |
| `git diff HEAD --stat` | exit 0, empty |
| `git diff b52e5fa006 HEAD --stat` | four files: three documents and REG; no product file |
| `git merge-base --is-ancestor 1941a42c1d a766d2a7dd` | exit 0: the NT-06 test precedes its fix |
| `git merge-base --is-ancestor 94411240a0 14a85f843f` | exit 0: the NT-08 test precedes its fix |
| `git merge-base --is-ancestor 4179af4966 e06d8f77a7` | exit 1: the NT-15 store fix is not an ancestor of the red commit |
| `git merge-base --is-ancestor 4179af4966 8bead01d02` | exit 0: this NT-11 bridge tenant change precedes the guard test |
| `git merge-base --is-ancestor ea49f744e7 8c537dd8c8` | exit 0: the NT-09 authority precedes its test |
| `git merge-base --is-ancestor ed87e135a1 1a9f34fc5c` | exit 0: the NT-14 scope seal precedes its test |
| `git merge-base --is-ancestor 7720341bb1 adaaa374e4` | exit 0: the older credential commit precedes the NT-16 `xd06` test |
| `git log`, `git show`, `git ls-tree`, `grep`, `sed`, file reads | read-only; exit codes not captured one by one |
| pytest | not run (0 of 3 permitted files) |

No neutralising edit is present in the committed tree or the working tree.

## 1. What condition 4 requires

**The task block.** SPEC, task AFS-W6-02 (about lines 1019-1027), asks for a "red-first check of NT-01..16". It contains no numbered condition. Condition 4 is in VER section 9.

**Quotes**

- VER:165: "Conditions (each blocks a full Campaign B PASS, none is new product breakage):"
- VER:170: "4. Red-first of NT-01..16 is not evidenced (section 7)."
- VER:26 (preregistered method): "replay two rows at the commit where the test landed alone [...]; a row is confirmed when it is red there and green at the pin."
- VER:28: "PASS: everything reproduced and red-first evidenced for all rows."
- C1, VER:127-130: "The field `baseline_red` exists but is empty in **18 of 18 rows**, so red-first is not recorded in the registry."
- C2, VER:131: "Each sample ran in its own detached worktree at the commit where the test landed without a fix".
- VER:136 (NT-11): "**NOT CONFIRMED**: green when it landed, so a guard test rather than red-first".
- VER:141: "Red-first verdict: **NOT EVIDENCED for NT-01..16 as a set**."
- SPEC:73 (Q3): "every product remediation is preceded by a failing (red) test or gate proving the defect, then turned green by the fix."

**What the wording admits**

| Kind of evidence | Admitted? | Basis |
| --- | --- | --- |
| (a) Historical red at a test-only commit | Yes, when the row is also green at the pin | This is the preregistered method (VER:26). |
| (b) Red at the current head by neutralising the check | No | No wording provides for it. The method names the commit where the test landed alone. |
| (c) Test green when it landed | No | NT-11 was judged NOT CONFIRMED for exactly this reason (VER:136). |

I therefore apply this criterion: every mapped file is red at a commit where its test exists without the guarded behaviour, and the row is green at the pin or a later head.

## 2. Verdict for each row

"Raw log: yes" means a log in the scratch directory matches the counts in REC. The logs do not contain the commit SHA. The link between log and commit therefore rests on the text of REC.

| Row | Implementer class | Verdict | Evidence and what is missing | Raw log |
| --- | --- | --- | --- | --- |
| NT-01 | GUARD | FAIL | Green when landed at `d81f21a0c7`, 4 passed (REC:61). The guard is in the parent `8d4b5b37f1`. | yes |
| NT-02 | GUARD | FAIL | Green when landed at `d81f21a0c7`, 9 passed for the file (REC:62). | yes |
| NT-03 | DEMONSTRATED | FAIL | No historical red. `00bcb13f3a` lands both test and guard. The demonstration at `factory.py:150` is sound (REC:102). | yes |
| NT-04a | DEMONSTRATED | FAIL | No historical red. `ff04086a7b` lands both. The demonstration at line 77 is sound (REC:103). | yes |
| NT-04b | DEMONSTRATED | FAIL | No historical red. The edit adds a violation; it does not neutralise a check (REC:104). | yes |
| NT-05 | GUARD | FAIL | Same file, commit and run as NT-02 (REC:62). | yes |
| NT-06 | RED-FIRST | **PASS** | `1941a42c1d` changes three test files only. The fix `a766d2a7dd` is a descendant. Both files are red there by behavioural assertion (REC:63-64). VER:135 confirms the caller file independently. Green now (REC section 5). | yes |
| NT-07 | GUARD | FAIL | Both files green when landed: `609ff979b1`, 2 passed; `51b1f26a7a`, 11 passed (REC:65-66). | yes |
| NT-08 | RED-FIRST | **NOT DETERMINABLE** | The red half is verified. Missing: a green result at the audit pin or the current head (see below). | red: yes; green: no |
| NT-09 | GUARD | FAIL | The persistence file was green when landed at `8c537dd8c8`, 7 passed (REC:68). The other file has a demonstration only (REC:105). | yes |
| NT-10 | DEMONSTRATED | FAIL | No historical red for any of three files. One file is a guard by REC's own rule (REC:106-108; section 3). | yes |
| NT-11 | GUARD | FAIL | Green when landed at `8bead01d02`, 5 passed (REC:69, VER:136). The other file has a demonstration only (REC:109). | yes |
| NT-12 | DEMONSTRATED | FAIL | No historical red. With the edit, 3 nodes failed and 1 passed (REC:110). | yes |
| NT-13 | DEMONSTRATED | FAIL | No historical red for any of four files. One file is a guard by REC's own rule (REC:111-114; section 3). | yes |
| NT-14 | GUARD | FAIL | Green when landed at `1a9f34fc5c`, 3 passed (REC:70). The other file has a demonstration only (REC:115). | yes |
| NT-15 | DEMONSTRATED, one file red-first | FAIL | Only one of three files has a historical red (REC:71). The other two have demonstrations only (REC:116-117). | yes |
| NT-15e | DEMONSTRATED | FAIL | No historical red. `9ad60aada5` lands both. The demonstration at line 497 is sound (REC:118). | yes |
| NT-16 | GUARD | FAIL | All nodes green when landed (REC:72-77). | EBH-7 nodes: yes; `xd06` historical run: none found |

### Red-first rows

**NT-06.** The logs show 8 failed and 5 passed for the caller file, and 2 failed and 1 passed for the migration gate file. The failures are `assert ['zz_synth_t2.agent'] == []` and an existing side-effect marker. Both show that the refusal was absent. Neither is an import or configuration error.

**NT-08**
- `94411240a0` changes four test files only. The function `plan_changed_since_selection` is absent there and arrives in its descendant `14a85f843f`.
- The log shows 12 failed and 6 passed. Ten failures are `AttributeError` for the missing guarded function or names, raised inside the tests, not at import or collection.
- `a06` fails by assertion on rename paths, and `a11` with `DID NOT RAISE ValueError`. The red is tied to the guarded behaviour.
- The row is CONDITIONAL and outside the `campaign_b` run (REC:138-139), so REC gives no current green.
- An independent verifier recorded 19 passed at `ce8b857c1`, which contains the fix (`docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md:40`). That commit is not an ancestor of the audited HEAD, and the impact map has changed many times since the fix.
- One green run of `tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py` at the current head would turn this row into PASS.

### Demonstrated rows

I read the current code at the cited lines and compared the logs with REC. Counts and first assertion lines match. Points to record:

- **NT-04b:** the edit appends `def _p27_probe(tenant_id: str = "default")` to a product file and leaves the detector unchanged. It proves that the detector finds a violation, but it does not meet REC's own definition of DEMONSTRATED.
- **NT-10, Redis file:** the edit removes the whole tenant part of the key. `8ce6083d8e` introduced only the escaping of that part; plain tenant scoping was older. The edit is broader than the guard that landed with the test.
- **NT-12:** the node that stayed green is `test_unscoped_routing_record_is_consumed_once`. It is not demonstrated, and REC does not name it.
- **NT-13, registry file:** two separate guards were edited. This does not match "one uncommitted edit" in REC section 1, although REC:112 discloses both.
- **NT-15, store file:** the red is real, a `TypeError` on the missing `tenant_id` argument. However, the product change `4179af4966` is dated 2026-11-23 and the red commit 2026-11-24, on a parallel line. REC:87-88 discloses the parallel line. This is a red without the fix, not a test that came before the fix in time.
- **NT-15e:** only the intents query was neutralised, not the outcomes query at line 576.
- **All rows:** REC shows a red per file, not per node (REC:24).

### Guard rows sampled

I checked the test file and the guarded product side for four rows: NT-01, NT-09, NT-11 and NT-14. The claim that the protection predates the test holds in all four.

| Row | Protection | Test |
| --- | --- | --- |
| NT-01 | `8d4b5b37f1`, 2026-11-20 06:55:02 (replaces the second router with the loop's own router) | `d81f21a0c7`, 06:55:10 |
| NT-09 | `ea49f744e7`, 2026-09-04 13:00:12 | `8c537dd8c8`, 13:00:22 |
| NT-11 | the tenant binding is present in the parent of the test commit; bridge change `4179af4966`, 2026-11-23 | `8bead01d02`, 2026-11-27 |
| NT-14 | `ed87e135a1`, 2026-08-12 | `1a9f34fc5c`, 2026-12-12, no RAG product change |

For NT-01 and NT-09 the protection precedes the test by seconds, in the immediately preceding work. They are guards by commit order, not tests of long-standing behaviour.

For NT-02, NT-05, NT-07 and NT-16 I checked the commit contents and logs, not the full product history. I did not verify in code the demonstrated second files of NT-09, NT-11 and NT-14. This does not affect those verdicts.

## 3. Accuracy of the ten `baseline_red` texts

No demonstrated row is worded as a historical red-first. Each such text says "not a historical red". Three texts state more than the evidence supports:

1. **NT-04b (REG:68-69), overclaim.** "check neutralised at b52e5fa006" is not what happened. A violation was added and the check was left intact.
2. **NT-10 (REG:133-135), overclaim.** The text says tests and guards landed in `ca83689b0c`, among others. The key `(tenant_id, key)` was already in the parent of that commit, including in `claim()`. The protection predates that test.
3. **NT-13 (REG:175-177), overclaim.** The text says tests and guards landed in `42b85f0ff6`, among others. The neutralised guard in `cost_forecast_wiring.py` existed since `80752c139e` (2026-06-10). The only product file that `42b85f0ff6` changes is `hook_runtime_guard.py`.

**Effect on the classes.** By REC's row rule (REC:22-23), one GUARD file makes the whole row a GUARD TEST row. REC defines GUARD by two facts: the protection predates the test, and the file passed when it landed. The first fact is shown for one file each of NT-10 and NT-13. The second was not run for either file. REC therefore does not support "DEMONSTRATED" for these two rows, and they probably belong with the guard rows. The same statement at REC:96-97 is wrong for these files.

The texts of NT-03, NT-04a, NT-06, NT-08, NT-12, NT-15 and NT-15e are supported. The NT-12 text does not say that one of its four nodes stayed green.

## 4. Verdicts, marks or decisions written by the implementer

I found no formal verdict, FRZ mark or Operator decision. REC:5-7 says that it "writes no verdict", "marks no FRZ row and makes no Operator decision". REC:148-149 leaves condition 4 to the auditor. W6C-A3 is stated to remain unchecked (REC:150), and DF-040 remains open.

Two sentences are borderline and should not be cited as findings:

- REC:145: "No row is NOT EVIDENCED." This is true only under the implementer's own classes. Under condition 4 as written, 16 rows fail.
- REC:22: "a row is evidenced only when every mapped file of the row is RED-FIRST or DEMONSTRATED." This treats a demonstration as evidence, which is the open question.

The DF-040 row also says "Remaining: the Operator ruling on the 8 guard rows; the auditor's verdict on condition 4, including whether demonstrations count" (findings register, line 55). My answer on the second point is that the text of condition 4 does not admit demonstrations. The demonstrated rows therefore need a ruling as well.

## 5. What remains for DF-040

**Rows that need a ruling: 16**

- **Guard rows (8):** NT-01, 02, 05, 07, 09, 11, 14, 16.
- **Demonstrated rows (8):** NT-03, 04a, 04b, 10, 12, 13, 15, 15e. NT-10 and NT-13 each also contain one file whose protection predates its test.

**What the ruling would have to say, in one sentence:** for the 16 named rows, a test that was green when it landed (guard) or that was shown to fail at the current head by a neutralising edit or a seeded violation (demonstrated) is accepted for AFS-W6-02 condition 4 in place of a historical red at a test-only commit.

**Work that needs no ruling**

- Run the NT-08 test file once at the current head and record the result.
- Correct the three registry texts, REC:96-97 and the classes of NT-10 and NT-13.

**Textual basis for who may rule** (SPEC in the main checkout, section 1.8a, from line 119)

- *For a routine decision:* rule 3 lets the delegate take "routine methodological decisions (choices that this specification and recorded decisions already determine [...])".
- *For the Operator:* rule 3 reserves "criteria and requirement changes; waivers and tolerance of a red test [...]; acceptance of a RESIDUAL, accepted limitation or deferral", and adds "The delegate signs no Operator decision".
- The preamble says that the rules "lower no criterion".
- Invariant I-9 (SPEC:85) says requirement changes "are recorded by the deciding authority, never inferred".
- DF-040 names the alternative to per-row evidence as "an explicit Operator ruling that the registry rows are guard tests".

I found no text in the specification or a recorded decision that already accepts guards or demonstrations in place of red-first. The text therefore points to the reserved category. I do not decide the question.

## 6. Deviations of this audit

- Exit codes were captured only for the commands listed with one in the header.
- Some searches of program documents ran in the main checkout instead of the audit tree.
- I did not run the NT-08 file, although one run was permitted. My role instructions forbid any command that writes files, and pytest does. This is why NT-08 is NOT DETERMINABLE.
- I did not repeat any historical or neutralised run. The verdicts rest on git history, current code and the implementer's logs.
- For NT-02, NT-05, NT-07 and NT-16 I did not trace the full product history.

DONE: PASS 1, FAIL 16, NOT DETERMINABLE 1, overclaims 3