# AFS-W7-02 FREEZE certifying run record (Q13)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-02). Contracts C-RUN, V-RUN.

## Verdict

**Acceptance MET at M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412`.** M3' is ratified by OD-AF-14A (PR #2201, merge `e716f29d`) and W7-01 is re-locked to it by #2202. At M3': FULL run `50333804756` success (gate-closeout included), push regression run `50333490087` success (governance-fast green), EBH-7 L3 replay run `50340215596` PASS, FRZ-AUD-10 LIVE (section 9), EDER populated (section 6), unclassified reds 0 (section 9.4).

The independent FRZ-AUD-10 re-audit is done (read-only `igx-reviewer`, 2026-12-19): **FRZ-AUD-10 VERDICT: LIVE**, no blocking findings, 6 minor findings, all addressed in section 9 (`AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md`).

Sections 1 to 7 record the earlier run at the superseded candidate M3 (`26e8fa20...`, history, verdict NOT MET there); sections 8 and 9 are the current state and override them.

## 1. Pin and clean checkout

- M3 = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = IMPLEMENTATION_SHA (ladder `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md`; lock record `arch_freeze_program/w7_records/AFS_W7_01_FREEZE_SHA_LOCK_RECORD.md`).
- Branch `qual/w7-02-m3` points exactly at M3. Dispatch command:
  `gh workflow run unit-tests.yml --ref qual/w7-02-m3 -f profile=full`
- Run `50316003460`, workflow "Regression gate" (`unit-tests.yml`), `headSha` = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (equals M3: yes). The runner checks out that ref fresh (clean checkout). Created 2026-12-18T14:30:36Z, updated 14:44:11Z (about 13.6 min).
- Collected with `gh run watch 50316003460 --exit-status` (exit 1) and `gh run view 50316003460 --json jobs,conclusion,headSha,createdAt,updatedAt`.

## 2. Level mapping (L1, L2, L3)

No repository document defines L1/L2/L3 as FULL job sets. The mapping below is derived by the implementer from the master plan vocabulary (`ARCH_FREEZE_COMPLETE_IMPLEMENTATION_AND_CERTIFICATION_MASTER_PLAN.md`: `L1-LADDER`, `L2-*` gate/boundary checks, `L3-*` certifying pytest and replay runs; `ARCH_FREEZE_PLAN_TRACEABILITY_VALIDATION.md`) and `.github/workflows/unit-tests.yml` job names. It is an interpretation, not a cited definition.

| Level | Constituent | Result |
|---|---|---|
| L1 (ladder, SHA identity) | SHA ladder at M3 plus the clean-checkout head check (`headSha` = M3) | PASS (sections 1; W7-01 record) |
| L2 (governance and boundary gates) | `gate-governance-tier`, `gate-governance-wiring`, `gate-closeout` | tier success, wiring success, closeout **skipped** (needs `gate-tests`) |
| L3 (certifying test runs) | FULL shards plus EBH-7 L3 replay | shards: 11 of 12 success, `runtime` failure; replay PASS (section 4) |

## 3. FULL job results (run 50316003460)

Conclusion per job (start to end, UTC, 2026-12-18):

| Job | Conclusion | Start | End |
|---|---|---|---|
| diag-final-external-proof | success | 14:30:41 | 14:31:29 |
| durable-diagnostics-external-proof | success | 14:30:41 | 14:33:50 |
| platform-plugin-windows-e2e | success | 14:30:42 | 14:31:55 |
| gate-governance-tier | success | 14:30:42 | 14:32:36 |
| gate-governance-wiring | success | 14:30:42 | 14:36:23 |
| gate-tests-shard (runtime-qual-5f-r1) | success | 14:30:42 | 14:33:53 |
| gate-tests-shard (runtime-qual-5f-r2) | success | 14:30:41 | 14:36:06 |
| gate-tests-shard (runtime-qual-5f-r3) | success | 14:30:41 | 14:42:58 |
| gate-tests-shard (runtime-qual-5e) | success | 14:30:41 | 14:37:14 |
| gate-tests-shard (integrations) | success | 14:30:42 | 14:34:36 |
| gate-tests-shard (applications) | success | 14:30:41 | 14:35:52 |
| gate-tests-shard (governance-quality) | success | 14:30:42 | 14:36:26 |
| gate-tests-shard (rest) | success | 14:30:42 | 14:36:08 |
| gate-tests-shard (runtime) | **failure** | 14:30:42 | 14:44:05 |
| gate-tests | **failure** | 14:44:08 | 14:44:10 |
| gate-closeout | **skipped** | 14:44:11 | 14:44:11 |

Skipped by profile (not part of `full`): ci-smoke, sdd-correction-qualification, governance-policy-pin, ebh7-p03-l3-qualification, evol-x-p3-l3-qualification, diagnostics-full-qualification, pt-v03-qualification, pt-b01-qualification, evol-x-b4-preflight, adas-tests, ci-enterprise, governance-changes, pt-b02-qualification, governance-fast.

Exit codes: the job log of `gate-tests-shard (runtime)` ends `1 failed, 8041 passed, 3 skipped, 12 warnings in 749.68s` and `Process completed with exit code 1`. Other jobs: conclusion `success` (exit 0).

Artifacts: `gh api repos/jakbuczarnecki/intergrax/actions/runs/50316003460/artifacts` returned **0 artifacts**, so there are no artifact digests for this run. The run's evidence is the job conclusions above (GitHub run record), not stored files.

### Red classification (I-8)

- Failed test: `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py::test_npsc5f_final_head_matches_origin_development`, `AssertionError: assert '26e8fa20c6d6...d9a4691e6abf0' == '143271056042...087dafe6cdd77'`.
- Mechanism (test source, line 283 onward): it asserts `git rev-parse HEAD == git rev-parse origin/development`. M3 is no longer the `development` head (docs-only commits followed it), so it is red by construction at any pinned SHA behind the head. `HARDENING_9_NPSC5F_PROTECTED_DRIFT_REQUALIFICATION_V5.md` line 387 documents it: "red on an unmerged branch". The product tree at M3 equals G2 and the current development tree (docs-only commits since, W6-11 record).
- Register search: `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` contain no row for this test or for HEAD-vs-origin drift (grep for `npsc5f`, `origin/development`, `head_matches`: no matching row).
- Classification: **ENV** (red only because of the checkout position relative to `origin/development`), assigned by this record on the coordinator's instruction, without a register row. Not proven ENV by a proving run. **DF-054 candidate:** known-red row missing for a HEAD-vs-origin test.
- All other tests of the run passed (no other red).

## 4. L3 at M3 (reused, not re-run)

EBH-7 L3 replay run `50301552995`, profile `ebh7_p3_l3`, TEST = EVIDENCE = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`, RESULT=PASS; junit tests=766 passed=757 failed=0 skipped=9; skip disposition 9/9. Source: `arch_freeze_program/w6_audits/AFS_W6_11_M3_PIN_RECORD.md` section 5 and the EBH-7 L3 replay record.

## 5. FRZ-AUD-10 LIVE check (read-only, 2026-12-18)

Command: `gh api repos/jakbuczarnecki/intergrax/rulesets/20844442` (GET).

- Ruleset `Protect main`, enforcement `active`, target branch `refs/heads/main`, `updated_at` 2026-12-16T21:53:29+01:00.
- Rules: `deletion`, `non_fast_forward`, `pull_request` (0 approvals), `required_status_checks` with contexts `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates` (not strict).
- Trials (W4E-04 record `arch_freeze_program/AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md`): negative #2136 (guard, `boundary-gates` failure) and #2137 (GitHub BLOCKED on `main`) verified.
- Live read now: `.github/workflows/boundary-gates.yml` on `main` returns HTTP 404; PRs into `main` are only closed probes plus open "sync" PR 866 (no accepted promotion). Therefore no `boundary-gates` context can be reported on `main` and the accepted positive trial required by the activation criteria (register AF-SPEC-C3) does not exist.
- Conclusion: criteria (a) enforcement active and (b) blocked negative trial are met; (c) accepted positive trial is not. **FRZ-AUD-10 is NOT LIVE** at M3, as W4E-04 finding F-01 and deferred finding DF-028 state (promotion of `development` to `main` is the Operator's step, after CLOSED).

## 6. EDER populated

Command: `uv run python -m scripts.qualification.eder_freeze_counters` (exit 0, seconds). Inputs: `enterprise_debt_register/register.jsonl` sha256 `e8d8dfbecd933fa12e9f1b095f2bb3540225f5e3a6536406f60ee44ff3fb79be` (identical at M3 and this branch base; `git diff --quiet` exit 0), `partial_inventory.jsonl` sha256 `65afc24860100599c6c28ceb37edabb3a0c535f1b07741012c1a50e148fa129a`.

| Counter | Value |
|---|---|
| rows | 1073 |
| ACCEPTED-RESIDUAL | 598 |
| FIXED | 249 |
| N/A-EVIDENCED | 194 |
| N/A-UNEVIDENCED | 0 (not output; absent) |
| UNDISPOSED | 32 (CURRENCY_UNVERIFIED 2, DECISION_PENDING 1, DOC_PATCH_PENDING 2, REQUALIFY_PENDING 7, TRIAGE_PENDING 20) |
| PARTIAL | ESTABLISHED_NONZERO: assessed 1073, partial 33, unassessed 0 |
| freeze_ready | **false** |

Matches `enterprise_debt_register/EDER_FINAL_APPLICATION_EVIDENCE_AFS_W2_03.md`. EDER is populated and fully assessed, but PARTIAL is not 0 and `freeze_ready` is false.

## 7. Acceptance check

| Criterion | Result |
|---|---|
| All levels exit 0 except classified ENV/OUT | NOT MET as a complete FULL run: the one red is classified ENV (no register row), but `gate-closeout` was skipped, so FULL did not complete |
| FRZ-AUD-10 LIVE | NOT MET |
| EDER populated | Populated yes; `freeze_ready` false, PARTIAL 33 |

## 8. Update: new candidate M3' (Operator-approved option A, 2026-12-18)

Source of the facts below: coordinator message of 2026-12-18 and read-only `gh run view <id> --json conclusion,jobs`; no CI was started by this record.

1. **Why M3 is superseded.** Separately from the ENV red of section 3, `governance-fast` was red at M3 on `test_pdc_x_inventory.py` (2 tests): #2168 added the UNMAPPED directory `tests/qualification/campaign_b_omega`. This is an unclassified red (I-8); per I-2 the item returns to W6. PR #2198 (merge `4ca3faaa6c935424ecfb4ac027ae6222317cb412`) moved it under `tests/qualification/enterprise_campaign/`. **M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412`**; executable diff against M3: only the moved runner and its unit test (as stated by the coordinator, not re-diffed here).
2. **FULL run at M3'.** Run `50333804756` (workflow_dispatch `unit-tests.yml`, profile `full`, ref `qual/w7-02-m3prime` = `4ca3faaa`): `headSha` `4ca3faaa6c935424ecfb4ac027ae6222317cb412`, conclusion **success**, created 2026-12-18T16:05:02Z, updated 16:18:30Z. Non-skipped jobs all success: `gate-governance-tier`, `gate-governance-wiring`, `diag-final-external-proof`, `durable-diagnostics-external-proof`, `platform-plugin-windows-e2e`, all `gate-tests-shard` (runtime, runtime-qual-5e, 5f-r1, 5f-r2, 5f-r3, integrations, applications, governance-quality, rest), `gate-tests` and `gate-closeout`. The M3 ENV red does not appear in this run (the development head equals M3', so HEAD equals `origin/development`). Push "Regression gate" run `50333490087` at `4ca3faaa`: success (`governance-fast`, `governance-policy-pin`, `ci-smoke`, `adas-tests`, `evol-x-b4-preflight` success). Run 50333804756 has 0 artifacts (see section 9.7).
3. **L3 at M3'.** The EBH-7 MANIFEST re-pin to M3' is PR #2199 (in review). The L3 replay at its merge commit is **PENDING**; nothing is claimed. The L3 PASS of section 4 (run 50301552995) belongs to M3 and does not carry over.
4. **FRZ-AUD-10.** NOT LIVE yet (section 5 unchanged). The Operator approved promoting `development` to `main` (PR #866) with the four required checks green; this awaits Operator action after the L3 replay. M3' itself needs a new Operator M3 decision (OD-AF-14 amendment): pending. The ladder and register are not edited here.
5. **EDER binding check.** Counters unchanged at this branch base (section 6; register and inventory files unchanged). `partial_inventory.jsonl` has 33 PARTIAL rows. AFS-W2-03 permits PARTIAL only where bound to AFS-W6-11, AFS-W6-13, AFS-W7-04 or AFS-W7-17. Check: 28 rows name one of these four items in their inventory `basis` (W6-13: 13, W7-04: 6, W7-17: 5, W6-11: 4). The other 5 rows: EDER-D-0023 (bound to AFS-W7-17 by `OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md` line 53 and the earlier EDER_RESIDUAL ruling), EDER-D-0024 (SUPERSEDED by D-0023, counted N/A), and EDER-D-0344, EDER-D-0364, EDER-D-0460 (bound to AFS-W7-17 by `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` lines 37, 38, 40 and by the W2_03_FINAL table lines 104, 105, 108, with the closure condition on the register row naming AFS-W7-17). **PARTIAL rows not bound to those four items: 0.** PARTIAL stays 33, `freeze_ready` false until those items close.

| Criterion | Status at M3' |
|---|---|
| All levels exit 0 except classified ENV/OUT | FULL success at M3'; L3 replay at M3' PENDING |
| FRZ-AUD-10 LIVE | NOT MET (pending promotion after the L3 replay) |
| EDER populated | populated (1073 rows, 0 unassessed); PARTIAL 33 all bound; `freeze_ready` false |
| Operator M3' decision | pending |

## 9. Final state at M3' (updated 2026-12-19)

Facts in 9.1, 9.2 and 9.4 come from the coordinator message of 2026-12-19 and the cited PRs (not re-derived here); 9.3 and 9.5 are checked against the copied evidence files.

### 9.1 Pin and ladder

- M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412` ratified by OD-AF-14A (PR #2201, merge `e716f29d`); W7-01 re-locked to M3' by #2202. M3' is an ancestor of `2556f44e6f2e50bdce3316959e3f89fc1a8d88a5` (the head of PR #866; `git merge-base --is-ancestor`, exit 0).

### 9.2 Levels at M3'

| Level | Evidence | Result |
|---|---|---|
| L1 (ladder) | re-lock #2202, OD-AF-14A; FULL `headSha` = M3' | PASS |
| L2 (governance gates) | FULL run `50333804756`: `gate-governance-tier`, `gate-governance-wiring`, `gate-closeout` success; push regression run `50333490087`: `governance-fast` success | PASS |
| FULL | run `50333804756`, workflow_dispatch `unit-tests.yml` profile `full`, ref `qual/w7-02-m3prime`, head M3', conclusion success, all shards, `gate-tests`, `gate-closeout` success (section 8.2) | PASS |
| L3 | EBH-7 replay run `50340215596` (replay head `151951fd`): 766 tests, 757 passed, 0 failed, 9 skipped; recorded by #2200 | PASS |

L3 identity: TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA = `4ca3faaa` (M3'). The replay log of run `50340215596` shows the lines `TEST_EXECUTION_SHA: 4ca3faaa...` and `P03_REPLAY_HEAD_SHA: 151951fd...`; `test_execution_sha=4ca3faaa` was validated fail-closed in the step "Validate EBH-7 SHA inputs (fail closed)" of that run. The replay head `151951fd` differs from M3' only by the 9 allowlisted docs paths (`executable_tree_identity` PASS; as reported by the auditor and the coordinator).

The independent B6 audit returned PASS WITH CONDITIONS; both conditions are met: (b') by #2200, (d) by OD-AF-14A.

### 9.3 FRZ-AUD-10 LIVE (criteria of section 1.8)

Evidence files (copied verbatim from `.tmp/proof/w7-02-frz-aud-10/`, in `arch_freeze_program/w7_records/AFS_W7_02_evidence/`):

| File | sha256 |
|---|---|
| `ruleset_protect_main.json` | `07e9a602bce0c56a675ecace125662523586cb8c387ef7569513e520b67c6298` |
| `positive_trial_866.txt` | `8d41252492ba95b6b3d5b0014fabb6de8ecd8eb8d7e281016067b5ab77edf125` |

- (a) Activation: ruleset `Protect main` (id 20844442): `enforcement` `active`, `bypass_actors` `[]`, conditions `include` `refs/heads/main`, rules `deletion`, `non_fast_forward`, `pull_request`, `required_status_checks` with contexts `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates` (JSON read; `updated_at` 2026-12-16T21:53:29+01:00).
- (b) Blocked negative trial: #2137 (`mergeStateStatus` BLOCKED, `boundary-gates` failing), as recorded in `AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md`.
- (c) Accepted positive trial: PR #866 (`development` to `main`, `headRefOid` `2556f44e6f2e50bdce3316959e3f89fc1a8d88a5`), state MERGED by GitHub as `c84c6b073679f6a4c626055ef6a1571e98dfad42` at 2026-12-19T05:20:34Z. The required checks at the head all pass: `boundary-gates` (runs 50359258073 and 50359275940), `ci-smoke`, `governance-fast`, `governance-policy-pin` (run 50359276042).
- This resolves the W4E-04 F-01 and DF-028 precondition (the promotion carried `boundary-gates.yml` to `main`). Conclusion: **FRZ-AUD-10 LIVE** on `main`; the independent re-audit is done and confirms LIVE (section 9.6). Section 5 and the NOT LIVE statements of sections 7 and 8 are superseded.

### 9.4 Known-red

The npsc5f HEAD-vs-origin test (`test_npsc5f_final_head_matches_origin_development`) is classified ENV by OD-AF-14B (PR #2204, merge `2556f44e`); the classification applies to FULL at a non-tip pinned SHA. The FULL run at M3' showed no red. Unclassified reds: 0. The DF-054 candidate of section 3 is addressed by that decision (register row not edited here).

### 9.5 EDER

Unchanged from section 6 and section 8.5: 1073 rows, 0 unassessed, PARTIAL 33 (all bound to AFS-W6-11/W6-13/W7-04/W7-17; unbound 0), `freeze_ready` false until those items close.

### 9.6 Independent re-audit

Verdict file: `AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md`. Result: **FRZ-AUD-10 VERDICT: LIVE** (checks a, b, c met; d mostly met; no blocking findings; 6 minor findings addressed in this section).

Evidence that `boundary-gates.yml` is on `main`: `AFS_W7_02_evidence/main_boundary_gates_present.txt` (sha256 `c5edcddf2f7e42f551bec03d9234cfc57dd37cf2e418f3b5ec5f5d5313babd5b`) shows `gh api repos/jakbuczarnecki/intergrax/contents/.github/workflows/boundary-gates.yml?ref=main` exit 0 with blob `46d5c5f0ef3d1e64cfbe3039baf115b4b48ea5f5`, and `git ls-tree origin/main .github/workflows/boundary-gates.yml` exit 0 with the same blob.

W4E-04 F-02 carried forward: negative trial #2137 shows the BLOCKED state through a failing required check (`boundary-gates`) while `governance-fast` was still pending; the path "required context missing blocks the merge" is evidenced only indirectly (all PRs into `main` stayed blocked while `boundary-gates.yml` was absent on `main`, W4E-04 section on F-01).

### 9.7 Artifacts

- Push regression run `50333490087` (head `4ca3faaa`, conclusion success): artifact `governance-fast-4ca3faaa6c935424ecfb4ac027ae6222317cb412-50333490087-1`, digest `sha256:49163161072d1aeac7cbbdb097079116b423f6399ea344638bbd6c69d94dfd12`, size 105837 bytes (checkpoint JUnit).
- FULL run `50333804756`: 0 artifacts. Its evidence is the GitHub job conclusions of section 8.2.

### 9.8 Commands behind each evidence file (all exit 0)

| File | Command |
|---|---|
| `ruleset_protect_main.json` | `gh api repos/jakbuczarnecki/intergrax/rulesets/20844442` (GET) |
| `positive_trial_866.txt` | `gh pr view 866 --json baseRefName,headRefName,headRefOid,mergeCommit,mergeStateStatus,mergedAt,mergedBy,number,state`; `gh pr checks 866 --required`; `gh api repos/jakbuczarnecki/intergrax/rulesets` (the file's `== PR 866`, `== required checks at head` and `== rulesets` sections) |
| `main_boundary_gates_present.txt` | `gh api repos/jakbuczarnecki/intergrax/contents/.github/workflows/boundary-gates.yml?ref=main -q .path+" "+.sha`; `git ls-tree origin/main .github/workflows/boundary-gates.yml` |

The `--json` field list for `gh pr view 866` is reconstructed from the fields visible in the file; the exact original field list is in the coordinator's proof run, not in the file.

| Criterion | Final status at M3' |
|---|---|
| All levels exit 0 except classified ENV/OUT | MET |
| FRZ-AUD-10 LIVE | MET (independent re-audit: LIVE, section 9.6) |
| EDER populated | MET |

Reviewer note: git commands, digest recomputation and test runs are out of review scope; the reviewer checks the diff and cited files only.

## 10. M3 `af686cd497310f2133eae49caac86428a2a77546`: certification by equivalence (AFS-W7-02-P411, 2026-12-29)

Sections 1 to 9 are history for earlier M3 candidates. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-02; contract C-RUN allows "actual tested SHA or independently confirmed scoped equivalence under 1.8a"). M3 is delegate-pinned and not Operator-ratified. Reviewer: AI agent session `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`; it produced none of the runs below except the local run of 10.3, which is its own and is not reviewed by anyone else.

### 10.1 Verdict

**AFS-W7-02 at M3: MET by scoped equivalence under section 1.8a rule 2, with the limits of 10.6.** No full CI run, workflow dispatch or job rerun was made. No source run is relabelled: each result keeps its own SHA. This verdict says nothing about AFS-W6-13 (NOT MET, see its table), `ARCH_FROZEN` or `CLOSED`.

### 10.2 Inputs compared with git

| Comparison | Result |
| --- | --- |
| `924360fe` to M3 | 24 files, all under `docs/` |
| `7f6de042` to M3, `6c0f71a0` to M3 | no file outside `docs/` |
| M3 to `5f0d22e1` (head of the L3 replay) | no file outside `docs/` |

So source, tests, scripts, workflows, `pyproject.toml` and `uv.lock` are identical; the only differing inputs are documents, and only a test or gate that reads one of them needs verification (section 1.8a rule 2).

### 10.3 Document-reading tests at exactly M3

- Earlier local run at `af686cd4`, recorded in [AFS_W4_04_FCS_G9_RECORD](../AFS_W4_04_FCS_G9_RECORD.md): 27 files, 2461 nodes, union of green runs 2458 passed, 3 skipped, 0 failed (its JUnit files were read by this review). Its run A had three red `test_w402_01` nodes under the default temporary root (DF-263).
- This review derived the reading set statically (test files that name a changed document directly or through an import; then the `glob`, `rglob`, `os.walk` and `git ls-files` calls of the matched modules). Ten files were in neither run: they are listed with their result below. The only Markdown walker found (`tests/unit/docs/test_architecture_residual_guards.py`) walks `docs/project/architecture` and `docs/project/capabilities`, which did not change.
- Run of the ten files: clean detached worktree at M3, `uv run pytest <files> -q --basetemp=<short path> --junitxml=m3.xml`, under `igx_bounded.py`, no xdist. Result: **388 passed, 0 failed, 0 errors, 0 skipped**, exit 0 (`m3.xml` sha256 `a21ef8590fc26b35f4a52e2428637f995705ada732e2b6c4ddefae03eb58c0f6`, under `.tmp/proof/w7-02-g9/`, not tracked). Two earlier attempts ran no test: the admission gate refused at 2.0 GiB free RAM, then an option passed by this review (`-p no:cacheprovider`) stopped pytest at configuration.

| File | Result |
| --- | --- |
| `tests/qualification/ent_audit_x/unit/test_baseline_promotion_iiac.py` | 36 passed |
| `tests/qualification/ent_audit_x/unit/test_formal_closure_preflight_gates.py` | 61 passed |
| `tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py` | 26 passed |
| `tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py` | 19 passed |
| `tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_a5_006_gate_files.py` | 8 passed |
| `tests/qualification/enterprise_campaign/s5_25/test_ecs_s5_25_corrected_probes.py` | 7 passed |
| `tests/unit/governance/test_package_b_binding.py` | 207 passed |
| `tests/unit/governance/test_package_b_runs.py` | 16 passed |
| `tests/unit/governance/test_publish_delegation.py` | 5 passed |
| `tests/unit/qualification/test_ecap_w5_09_revision.py` | 3 passed |

- CI script gates of `unit-tests.yml`: none of the scripts it calls directly names a changed document. `boundary-gates`, `held-path-freeze`, `arch-freeze-manifest-drift`, `enterprise-debt-register` and `ent-audit-nightly` check runs on M3 read success.

### 10.4 Levels

| Level | Evidence | Stands for M3 because |
| --- | --- | --- |
| L1 (ladder and clean pin) | SHA ladder and OD-AF-107; detached clean checkout of 10.3 | read at M3 |
| L2 (governance gates) | gate jobs of full run 52233897973 (`924360fe`); governance-fast run 52175547677 (`7f6de042`) | non-documentation inputs identical; document readers verified in 10.3. Run 52175547677 is not relied on for documents (DF-261) |
| L3 (certifying shards, EBH-7 replay) | full run 52233897973 (all non-skipped jobs success; governance-fast skipped there); L3 replay 52577791260 | full run: as above. Replay: run on M3 |
| PT-B01 (dup_x, tenant_x, trace_x, R15 node) | run 52265229407 (`6c0f71a0`), success | non-documentation inputs identical; its sources name no changed document for `dup_x` and `roadmap_replay_x` |

The level names L1 to L3 are not defined in a document; the mapping follows section 2 of this record.

### 10.5 FRZ-AUD-10 and EDER

- FRZ-AUD-10 **LIVE** (GET only, 2026-12-29): ruleset `Protect main` 20844442 `active` on `refs/heads/main`, `bypass_actors` empty, `current_user_can_bypass` `never`, rules deletion, non-fast-forward, pull request and required status checks `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; unchanged since 2026-12-16. Reading: [ruleset_protect_main.json](AFS_W7_02_M3_G9_evidence/ruleset_protect_main.json). `boundary-gates.yml` is on `main`; positive trial PR #866 is merged (`c84c6b07`). The negative trial (#2137) is taken from the earlier record and was not repeated.
- EDER **populated**: `eder_freeze_counters.py --check` on the register and inventory as committed at M3: 1073 rows, 0 unassessed, but exit 1 (`UNDISPOSED` 1, partial 1: EDER-D-0569, closed after M3 by the register update of AFS-W6-11-P402). At `ba18033ad8`: exit 0, partial 0, `freeze_ready` true. AFS-W7-02 asks for a populated register; the final PARTIAL=0 belongs to AFS-W7-10 and is not claimed at M3.

### 10.6 Limits

- A scoped equivalence, not one certifying run on one SHA; the full run is at `924360fe`.
- The reading set comes from static analysis; a reader that builds a document path at run time and is outside the walk calls inspected can be missed.
- The local runs are on the Operator's Windows machine, not on CI. JUnit of the full run shards was not opened; job conclusions were read.
- Full CI runs `tests/unit` and gates; `tests/qualification` suites outside PT-B01 and the replay are not part of this verdict.
- Three PDC-X impact-map nodes and the prod_q ext4 probe are class OUT for this M3 (OD-AF-107): not PASS.
- The reviewer is an AI agent of the same model family as earlier auditors; independence here means it produced neither the judged evidence nor the judged tables.

## Superseding note on AFS-W6-13 (2026-12-30, AFS-W7-05-P445)

The statement of section 10.1 that AFS-W6-13 is NOT MET is superseded by the later re-ruling of row 6 in the
[AFS-W6-13 closure table](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md) `:141-158` (PR 2414): row 6
CLOSED-with-residual, 10/10, an advisory ruling with the limits stated there. The text above is kept as written.
