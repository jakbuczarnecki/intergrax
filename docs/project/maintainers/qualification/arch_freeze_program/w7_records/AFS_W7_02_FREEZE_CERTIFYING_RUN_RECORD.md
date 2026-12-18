# AFS-W7-02 FREEZE certifying run record (Q13)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-02). Contracts C-RUN, V-RUN.

## Verdict

**Acceptance NOT MET.** Three findings, none repaired (acceptance first):

1. FULL run `50316003460` concluded `failure`: one test red in shard `runtime` (classified ENV below, no register row, DF-054 candidate); `gate-tests` failed because of it and `gate-closeout` was therefore **skipped**, so the FULL profile did not complete.
2. FRZ-AUD-10 is **NOT LIVE** (live check below; positive trial on `main` still missing, DF-028).
3. EDER register is populated (1073 rows, 0 unassessed) but `freeze_ready` is `false` (PARTIAL 33, UNDISPOSED 32).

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

Reviewer note: git commands, digest recomputation and test runs are out of review scope; the reviewer checks the diff and cited files only.
