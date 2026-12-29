# PT-Q02 formal verdict: AFS-W4-01, range a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999

**Updated 2026-12-28 (third ruling): the current verdict is PASS, section 13. It replaces the verdicts above and in section 12. R17 and PT-V04 are not green; they are accepted as red by OD-AF-104.**

**Verdict: NOT PASS (evidence incomplete)** for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. It is not a FAIL on a defect: the reading of the delta found no violated mandatory condition (blocking findings: 0). It is not a PASS: 50 of the 98 obligations in section 7 are neither covered by evidence at this G2 nor carried by equivalence. AFS-W4-01 accepts exactly PASS, so this record does not satisfy it.

Condition under which the verdict can be re-issued as PASS: every obligation marked (c) is run at this G2 with no new red result, or is dispositioned by the Operator in a decision that names this G2, and the auditor confirms the result. OD-AF-76 covered the previous G2 only.

## 1 Subject and SHAs

| Name | Value |
| --- | --- |
| Range | `a73d15ab341b30e9748aad03894f6faa75ad4e09`..`4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (5539 commits, 9167 files) |
| G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, tree `94974dc4f2505c42326b859f217c6225c450f12a` |
| `development` head audited | `aa126327a6e21a38989ac27b5409ecc1ddcacf8c` (PR 2366) |
| G2 of the previous verdict | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Delta read anew | `7587937793`..G2: 92 commits, 256 files (39 `intergrax`, 16 `applications`, 40 `tests`, 2 `testing_support`, 159 `docs`; none under `agents`, `scripts`, `.github`; `pyproject.toml` and `uv.lock` unchanged), 55 held files |

## 2 Scope

All product and IIAC changes in the range, G2 determinism (E-14), and for each obligation of AFS-G2-01 and AFS-W4-01 the state of its evidence at this G2. Specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, sections 1.8 and 1.8a, task blocks AFS-G2-01 and AFS-W4-01. A finding is a violated mandatory condition. A recorded observation is not a finding.

## 3 Method

- Git ancestry, diff and history checks.
- Reading of the held delta (tenant gates, fail-closed paths, changed signatures, removed definitions, changed tests).
- Import of the changed non-test modules; static import-closure and CI-selection analysis of test files.
- Read-only reading of CI runs, job logs and the JUnit artifact of `governance-fast`.
- Run at `aa126327a6`: `verify_held_path_freeze --head HEAD` (exit 0, "FREEZE_HOLD: 0 held path(s) changed since 4d605cc0..., 0 without a valid exception"), `check_arch_freeze_manifest_drift.py check --root .` (exit 0, "the final manifests of G2 4d605cc0... match the HEAD tree"), `check_intergrax_no_applications_imports.py` (OK).
- I ran no pytest and dispatched or re-ran no CI workflow (OD-AF-98, OD-AF-100).

## 4 G2 and pin checks

| Check | Result |
| --- | --- |
| G2 is an ancestor of `development` | yes |
| Previous G2 is an ancestor of G2 | yes |
| Held-path diff G2..`aa126327a6` | 0 paths |
| Freeze record | `ACTIVE`, `FREEZE_HOLD`, `g2_sha` = G2, exceptions empty, last history entry OD-AF-99 |
| `FINAL_INDEX.json` | `g2_commit` = G2 |
| SHA ladder G2 row | G2, `LOCKED`, pinned by the delegate (OD-AF-99), not ratified by the Operator; the R, FCS, M3 and later rows still belong to the previous G2 and are marked stale |

### 4.1 E-14

Confirmed. G2 is the last commit on its line that changes a held path. PR 2361 was merged as a merge commit (`7f6de042208e7b643574bd4dbd73933fe78269f2`) and every later commit is documents only.

### 4.2 History entry

OD-AF-99 pins G2 by delegate (section 1.8a rule 3) and declares no PASS. Ratification is open. It is not a condition of E-14.

## 5 CI evidence at G2 content

| Evidence | Value |
| --- | --- |
| Full run | [52233897973](https://github.com/jakbuczarnecki/intergrax/actions/runs/52233897973), "Regression gate", `workflow_dispatch`, `development`, head `924360fe6139d3e9dbb49d865108dfbc734cca14`, attempt 1, success, 2026-12-28T05:44:22Z to 05:59:18Z |
| Equivalence to G2 | `git diff 4d605cc0ce 924360fe61`: 36 files, all under `docs/project/maintainers/qualification` |
| Jobs success (16) | `gate-tests-shard` applications, runtime, runtime-qual-5e, 5f-r1, 5f-r2, 5f-r3, governance-quality, integrations, rest; gate-governance-wiring; gate-governance-tier; platform-plugin-windows-e2e; two external-proof jobs; gate-tests; gate-closeout |
| Jobs skipped | `pt-b01`, `pt-b02`, `pt-v03`, `governance-fast`, `ebh7-p03-l3` and nine other jobs outside this profile. A skipped job is not PASS (section 1.8) |
| Test counts (logs; no artifacts) | applications 2910 passed; runtime 8117 passed, 3 skipped; 5e 178; 5f 29, 33, 40; governance-quality 2062; integrations 3492; rest 192; windows e2e 34; governance-tier 23; no `FAILED` line |
| `governance-fast` | push run 52175547677 at `7f6de04220` (held diff to G2: 0), job 161340584126, success; JUnit 5000 tests, 0 failures, 0 errors, 2 skipped; artifact digest `sha256:df1325f5cbe79d2129799ef4b346ef721ff9d872880f3bcf8bddd6f22b5b1a1e` |
| PR checks at `4d605cc0ce` | Regression gate 52172255111, boundary-gates, debt, ENT-AUDIT-X (two test files only), RAG and drift green; held-path freeze red against the old pin |

Full shards run `gate and not no_ci` on `tests/unit` only. `tests/qualification`, `tests/integration` and application test directories are not executed by them.

## 6 Delta `7587937793`..G2 (read)

### 6.1 Results

- **Tenant gates.** The new `host_tenant_gate.py` refuses a foreign tenant; `TenantBoundHostTaskExecution.bind` copies every field of `HostTaskExecution` and overrides `execute` only, and `dataclasses.replace` keeps the binding. A self-composed worker now requires `host_tenant_id`. The tool invoker and the wired-store, vector, database, document, graph and queue handlers refuse a tenant mismatch or an unbound store. No weakening of an existing refusal was found.
- **Changed definitions.** Signature and base-class changes only; no removed definition with a remaining use was found.
- **Imports.** 43 of 45 changed non-test modules import; `mcp_server_engine` and `celery_task_queue` need optional dependencies that are not installed. No added `intergrax` import of `agents` or `applications`.
- **Suppressions.** 12 added `noqa`: 11 formatting or pyupgrade codes in product, one F401 in a test.
- **Tests and gates.** No weakening found. The weakened composition test named by the fourth review is replaced by a real binding and direct foreign-tenant tests. Updated counts and pins are those of the COMPAT-X, EBH-7 and replay-X changes; `_prod_delta_disposition.py` accepts one more exact head for two FRZ-DEBT-03 paths. No file under `scripts` or `.github` changed. `testing_support` changes only advance NPSC-5F sentinel baselines.
- **IIAC.** The protocol is unchanged; the differences under IIAC paths are the g8 certification and activation records of the previous G2.
- **FRZ-SEC-06 input.** `core/plugins`, memory and plugin bootstrap, `rag/bootstrap`, plugin and policy loading and media resolution are not in the delta.

### 6.2 Tests

None run by me. Run results are those of section 5.

## 7 Obligations at this G2

(a) covered by existing evidence at this G2; (b) carried by equivalence from `75879377930b`; (c) not covered.

| Group | (a) | (b) | (c) | Total |
| --- | --- | --- | --- | --- |
| CI and governance evidence (runbook 4, 5, 8) | 3 | 0 | 4 | 7 |
| PT-B manifest rows | 10 | 0 | 18 | 28 |
| PT-V04 | 0 | 0 | 1 | 1 |
| Replay-X rows of `_afs_w7_05_p353_prod_delta.py` | 31 | 0 | 25 | 56 |
| Other AFS-G2-01 conditions | 1 | 3 | 2 | 6 |
| **All** | **45** | **3** | **50** | **98** |

### 7.1 CI and governance evidence

| Obligation | Class | Evidence or gap |
| --- | --- | --- |
| `governance-fast` evidence | a | run 52175547677, section 5 |
| CI head run green | a | run 52233897973, section 5 |
| Expected-red set | a | `known_red_register.v1.json`: no `EXPECTED-RED-UNTIL` row open, so the set is empty; 0 failures observed |
| Expected-red probe | c | not run at this G2; the earlier probe belongs to another SHA and OD-AF-76 waived it for the previous G2 only |
| `pt_b01`, `pt_b02`, `pt_v03` (3) | c | no run on G2 held content; the latest successful runs are on trees that differ in held paths |

The two EBH-7 nodes `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated` stay expected red until the M3 rebinding and are outside the set.

### 7.2 PT-B rows

| Rows | Class | Evidence or gap |
| --- | --- | --- |
| R00, R21 | a | `test_current_repo_state_passes` runs the traceability verifier on the repository; in the JUnit of 52175547677 |
| R01a, R20 | a | `test_cli_default_mode_passes_structure_on_live_plan` runs the command and asserts exit 0; same artifact |
| R01b, R23 | a | `gate-governance-tier` in 52233897973 |
| R02 | a | `tests/unit/governance` in 52175547677 |
| R10, S01, S02 | a | every file fully selected by the full shards of 52233897973 |
| R03, R05 | c | no job runs the script on the repository (the lint tests use temporary files) |
| R17 | c | no job runs it; previous result was exit 1 `STALE` |
| R04, R24, R25 | c | not run; the overlay probes under `.tmp/campaign-b-overlay` are absent |
| R06 | c | the two unit files ran; the two `mcp_server_x` files did not |
| R07, R09, R11, R12, R14, R22 | c | outside `tests/unit`; their import closures changed since `f80f04b6e2`, so no equivalence |
| R08, R15, R16, S03 | c | part of `pt_b01` or `pt_b02`; closures changed |
| R13 | c | the governance node ran; the two `ent_audit_x` files did not |

PT-V04: (c). Not run at this G2; the closures of its sets changed.

### 7.3 Replay-X rows (by position in `_ENTRIES`)

- **(a), 31 rows:** 1-11, 13-27, 36, 51, 54-56. The named evidence file was selected and green in 52233897973. Row 12 is excluded and counted below.
- **(c), 22 rows:** 28-35 and 37-50. The named evidence file is not executed by any job at this G2.
- **(c), 3 rows:** 12 (documentation; no test exercises the file), 52 (reach of a node not established), 53 (no node known to exercise the changed line). A run alone does not close these; each needs a named node or a disposition.

The rows remain "PENDING VERIFICATION" in the data file and no independent per-row replay disposition exists. My (a) records executed evidence only; it is not that disposition.

### 7.4 Other AFS-G2-01 conditions

| Condition | Class | Evidence or gap |
| --- | --- | --- |
| PT-G01 gates green | a | the ten files of the gate-set record are selected by the full shards of 52233897973 |
| S1.6 dispositions recorded | b | node ledger unchanged `7587937793`..G2, section present |
| Absorbed scope (AFS-W3-23) | b | disposition record unchanged `7587937793`..G2 |
| W3 and W3G deliverables landed; SCOPE predecessor landing | b | G2 descends from the previous G2, no removed definition with a use; later reverts were not searched beyond the delta reading |
| Pre-G2 phase check 12/12 | c | plan references include files changed in the delta; no job runs `--pre-g2` on the live plan expecting success |
| Closed-world `strict-certify` | c | product files changed; no job runs it |

### 7.5 What closes the (c) list

Nothing below was run. It needs the Operator's consent or an Operator disposition naming this G2.

Heavy (CI); `S` is the `development` head at dispatch with held paths equal to G2:

1. `uv run python -m scripts.governance.igx_gov ci-run --profile pt_b01 --sha <S> --ref development` (also covers R08, R15, R16)
2. the same with `--profile pt_b02` (also S03)
3. the same with `--profile pt_v03`
4. Expected-red probe: a draft pull request with one comment line, one Regression gate run; or an Operator waiver.

Light scripts:

5. `uv run python scripts/governance/verify_rw_plan_phase_check3.py --pre-g2`
6. `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-01/b1`
7. R03: `... arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world`
8. R05: `uv run python scripts/governance/lint_iiac_closure_regex.py`
9. R17: `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` (expected exit 1 until M3 rebinding; needs a disposition)

Targeted local pytest (moderate; manifest commands of `scripts/qualification/campaign_b_w2_manifest.v1.json`):

10. R06 remainder (`--extra mcp`): `tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py` and `..._p7_l3_invoke_security.py`
11. R07, R09, R11, R12, R14, R22, and the two `ent_audit_x` files of R13
12. PT-V04: `uv run python scripts/qualification/run_pt_v04_s1_baseline.py`
13. Replay rows 28-35 and 37-50: `uv run pytest tests/unit/queueing/providers/test_celery_task_queue.py tests/unit/applications/test_queue_worker_active_work_wiring.py applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py applications/research_application/tests/host/test_research_host_tenant_gate.py applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py applications/legal_application/tests/host/test_legal_runs_tenant_binding.py applications/legal_application/tests/host/test_legal_host_app.py applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py`, plus the independent per-row disposition

Operator disposition (cannot run as recorded): R04, R24, R25 (overlay absent) and replay rows 12, 52, 53.

## 8 Per-item verdicts and observations

| Item | Mandatory condition | Violated | Evidence |
| --- | --- | --- | --- |
| E-14 | G2 deterministic | no | section 4 |
| Product delta | no blocking defect in changed behaviour | none found | sections 5, 6; bounded by section 7 |
| IIAC delta | no unauthorized change of protocol or authority inputs | no | section 6.1 |
| FRZ-SEC-06 input | fail-closed provenance not weakened | no | section 6.1 |
| Gate non-weakening | no gate or test weakened | none found | section 6.1 |
| Evidence at final G2 | AFS-G2-01 conditions evidenced | **not evidenced** | section 7: 50 (c) |

| Id | Observation | Class |
| --- | --- | --- |
| N-1 | `test_igx_goal_spec` red of the previous report: green in 52175547677 | closed |
| N-2 | No CI run at G2: now PR checks at G2 and a full run on a documents-only descendant | closed for the full profile; the rest is section 7 |
| N-3 | Five provider cutover tests ran only locally: not re-verified | FOLLOW-UP |
| N-4, N-5 | Unresolved supervisor import and untested drift-script refusals: inputs unchanged | FOLLOW-UP |
| N-6, N-7 | Operator-visible behaviour changes; default catalog bootstrap: carried | RESIDUAL, FOLLOW-UP |
| N-8 | Worker pool label test: `tests/unit/runtime/capacity/test_capacity_events_gate.py` is gate-marked and the runtime shard is green | closed |
| O-1..O-11 | Carried with their classes; not re-verified | as before |
| D-1 | The tenant gate is inactive when the host names no tenant; non-harness composition builds an ungated `HostTaskExecution`; governed contractor unauthenticated non-production mode is not gated (the last recorded as open in OD-AF-99) | RESIDUAL, for the TEN row auditor |
| D-2 | Graph node read returns nodes that carry no `tenant_id` | RESIDUAL |
| D-3 | The Celery opener builds the queue without a KV store, so by-id operations are refused there (fail closed) | FOLLOW-UP |
| D-4 | OD-AF-99 records the `document_parser.py` COMPAT-X entry as pending; review finding 4 (verification gap) is answered by 52233897973 only for what the full profile executes | FOLLOW-UP |
| D-5 | G2 pin OD-AF-99 is not ratified | open Operator act |

## 9 Independence statement

I am the auditor session of goal item AFS-W4-01-P377. I wrote none of the product change, I am not the Session B auditor, the certifier or the activation delegate, and I did not prepare the draft (AFS-W4-01-P371). I re-checked the draft values used here and the judgments are mine.

## 10 Limits

- Reading of the delta is not a proof of absence of defects; no behaviour was executed by me.
- Test counts are taken from job logs; the full run has no artifacts.
- Selection of a test file by a shard is read from its markers and the workflow, not from a per-node report.
- The one consented Session B replay (OD-AF-100) is RB-2 certification evidence; I did not read or use it.
- Range content before `7587937793` rests on the previous verdict (sha256 `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778`).

## 11 Proposed register row

`| AFS-W4-01 PT-Q02 audit | a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999 (G2) | NOT PASS (evidence incomplete: 50 of 98 obligations not covered; 0 blocking findings in the delta read) | audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md |`

## 12 Second ruling, 2026-12-28 (item AFS-W4-02-P388)

### 12.1 Verdict

**NOT PASS** for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. It is no longer a verdict of missing evidence. Every obligation now has a result or an Operator acceptance, and two results are red: PT-B row R17 and PT-V04, both from the STALE F10 matrix. Neither is dispositioned by a decision that names this G2, and no known-red register row carries their recurrence. OD-AF-101 says that it gives no disposition for them. It is not a FAIL on a product defect: blocking findings in the delta read remain 0.

### 12.2 New evidence and how it was checked

Read at `development` `2a4f4f1747608dc2f80400f4eddb203d7f3afded`; `git diff` from G2 outside `docs/` is empty. No pytest and no CI run by the auditor.

| Evidence | Check by the auditor |
| --- | --- |
| Full CI 52233897973 | success (read with `gh run view`; already counted in section 7.1) |
| pt_b01 52265229407, pt_b02 52265251696, pt_v03 52268007694 | success; qualification SHA `6c0f71a001` in the three logs; no diff outside `docs/` from G2; pt_b01 1, 238, 44 and 743 passed with its mechanical exit gates, pt_b02 134 passed, pt_v03 134 and 248 passed |
| `continuation/AFS_G2_01_LIGHT_EVIDENCE_G9_4d605cc0.md` (PR 2376) | logs and task records of the local commands found on the machine and read: exit codes and result lines agree with the document |
| P385 `strict-certify` and R03 | two different commands, both exit 0 at `execution_sha` `55d4d99d62`; task records and output summaries read (below) |
| OD-AF-101, OD-AF-102, OD-AF-103 | read |
| IIAC g9 Session B dossier sections 10 to 13 (PR 2375) | read: second replay incomplete; segments A and B 1121 passed, 3 skipped, 0 failed; final verdict PASS. It is RB-2 evidence and decides no obligation here (OD-AF-103 concerns RB-2 runbook step 11 only) |
| Replay row 35 reach (`intergrax/applications/_shared/host_tenant_refusal.py`) | the data file records reach as not established. Established here by reading: `applications/legal_application/host/factory.py` uses `TenantBoundRunService` and registers the refusal, and `test_legal_runs_tenant_binding.py` asserts the 403 `host_tenant_mismatch`, run in i13c |

The light-evidence document records no artifact digests, which C-RUN asks for. The auditor computed them over the logs as they lie on the machine (the logs are local and not committed):

| Log | SHA-256 |
| --- | --- |
| i05-pre-g2.log | `8270371f7baed5262d677d44d560c6ab80e91b67e7d029dea1456d2859fb58da` |
| i08-r05.log | `064da83d43fcac2b640b3687e8773557440e3cabd824d7c82e9ffe18124a0b09` |
| i09-r17.log | `69869d5af939fc2bbd7bbfeeff469ecfaf3f82b8179e8f8eea0bfecd9b6fc434` |
| i10-r06.log | `318dee816b2e696bff400993d6518719666afeed511dd81b50bcab90df642f1b` |
| i11-r07.log | `c7fcfcc95f56196e3d197ead209075acbb29466ade7d4c3ee7a39e080f2e3a96` |
| i11-r09.log | `9e7fa70c557e11a147088228bb0e6efd79fa6b9052008f061b92faf06a8d6778` |
| i11-r11.log | `a91fab4ac0869f46dbcb57b4ed6f9e90616a24b64f5aa5f3ff6ee8d85b668031` |
| i11-r12.log | `e7c96cbf8643fb358467d26b067d6c1a813c605a78776ade8803019775135628` |
| i11-r13.log | `3b2c2d7486efdd63a35c8d0c10d7dd83f49139d2592e67dd7fec1735ceae8626` |
| i11-r14.log | `9762d71bde913008d93a79eef087761a6f87428c69b6b0fe918404834cf7f652` |
| i11-r22.log | `bd8936f24580ecd9d7028ea8ccea32d0601db291485bfea99bc1f73d4c8777a0` |
| i12-ptv04.log | `88f06b83299a806ca9eabbb5a3e208367b32190e7fcf4f17d1ff9d6cbcac87f0` |
| i13b-replay.log | `08e530252594c18f876f310efcbe7c021e51351e63bdb7b03b537fafdcf96c76` |
| i13c-replay.log | `6f75da6438fe74cab236b0e804cdd7900851fa8ab993d60b10a9dec5e486f579` |
| p385/r03.log | `ca5695a50b2b0184e0067356c583fa0ee1978a31c831e6d1f48af7f6ad72bd35` |
| p385/strict-certify.log | `ca5695a50b2b0184e0067356c583fa0ee1978a31c831e6d1f48af7f6ad72bd35` |

**The two P385 logs are byte-identical.** `p385/r03.log` and `p385/strict-certify.log` carry the same digest. They are not one run recorded twice:

- The task records name different commands, output directories, processes and times: `--strict-certify` into `.tmp/proof/afs-g2-01/b1`, 18:49:00Z to 18:55:08Z; `--report-only` into `.tmp/session/w2-recovery-01/b1/closed-world`, 18:55:29Z to 18:57:42Z.
- The cause is in `scripts/governance/arch_freeze_b1_closed_world_inventory.py`: the single line it prints carries `ok`, `execution_sha`, `strict_pass` and the classification counts, and neither the mode nor the output directory. On one tree both modes print the same line.
- The two output summaries differ in one field, `strict_certify` (`true` and `false`). The module inventories are byte-identical, as expected for one tree.

Ruling: the log line alone is not sufficient for either obligation, and it does not distinguish them. `strict-certify` rests on its task record (exit 0 in the mode that fails closed) and its summary (`strict_certify: true`, `strict_fail_reasons: []`). R03 rests on its task record and its own summary (`closed_world_gates_pass: true`, no gate failures, 0 mandatory undisposed). In report-only mode the exit code is always 0 and `strict_pass: true` is vacuous, because strict failure reasons are collected only in strict mode; neither is counted for R03. On that basis both rows stay (a) and no count changes.

| P385 run | SHA-256 of the task record | SHA-256 of the output summary |
| --- | --- | --- |
| strict-certify | `d42c4f0ba99b16b4a127c6ab855d696933005685fa449220674acfbbb5fee2d4` | `65fd097e1c7d136ff39672cde1aa1b690171e170ede9fa488349311a92f9fc59` |
| r03 | `b4e2fcabcbb37909540874554def38d0577363617c168084815bbe5f7f8644ee` | `cdc14032aaf72bd1c2b4a39f619605f499548084e1a47e255919e9e2433b9e0c` |

### 12.3 Obligations, re-ruled

All 98 obligations of section 7. (a) evidenced at this G2 or on a tree identical outside `docs/`; (b) carried by equivalence; (W) not run or not demonstrated, accepted by the Operator for this G2 (OD-AF-101), which is not a PASS of the obligation; (R) run and red, without a disposition.

| Block | Total | (a) | (b) | (W) | (R) |
| --- | --- | --- | --- | --- | --- |
| CI and governance (7.1) | 7 | 6: governance-fast, CI head green, expected-red set, pt_b01, pt_b02, pt_v03 | 0 | 1: expected-red probe | 0 |
| PT-B (7.2) | 28 | 24: R00, R01a, R01b, R02, R03, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14, R15, R16, R20, R21, R22, R23, S01, S02, S03 | 0 | 3: R04, R24, R25 | 1: R17 |
| PT-V04 | 1 | 0 | 0 | 0 | 1: PT-V04 |
| Replay-X (7.3) | 56 | 53: rows 1 to 11, 13 to 51, 54 to 56 | 0 | 3: rows 12, 52, 53 | 0 |
| Other AFS-G2-01 (7.4) | 6 | 3: PT-G01, pre-G2 phase check, strict-certify | 3: S1.6, absorbed scope, W3 and W3G landing | 0 | 0 |
| Total | 98 | 86 | 3 | 7 | 2 |

Notes on the (a) rows. The pre-G2 phase check rests on exit 0 with `PRE_G2_OP_B_SETTLEMENT=PASS`; its output does not print the 12 rows and states `RW_PLAN_AUDIT=NOT_PERFORMED`. Replay rows are executed evidence, composed of several runs on trees identical outside `docs/`; this is not an independent per-row disposition. The expected-red set rests on the green CI head run; the probe itself was waived.

The seven (W) rows are accepted by the auditor as dispositions, because OD-AF-101 names this G2 and lists each of them. A PASS would rest on that decision for these seven, not on evidence.

### 12.4 R17 and PT-V04

**Facts.** `render_ebh7_f10_normative_matrix.py --check` prints STALE (exit 1; i09, and the first step of i12). The other parts of PT-V04 passed (190 pytest, traceability). A read-only recomputation by the auditor shows the F10 certification gates C1 to C5 computed BLOCKED with every obligation missing, against PASS in the committed report. The executed tree differs from `TEST_EXECUTION_SHA` `277d417a70050850833c078bab1818be92d36145` in 83 non-allowlisted executable paths. Whether anything besides that identity gate would block after a re-pin is not established. The green CI head run does not stand for these checks: the F10 `--check` and PT-V04 are red on the same tree.

**Why the schedule does not remove them.** The F10 pin is bound to the final ladder and its last rebinding is M3 (AFS-W6-11), which comes after PT-Q02; specification lines 149 and 153 put such proof at its real trigger. AFS-W2-08 does not ask for green: it asks that each run is recorded and each failure classified or assigned. The runs are recorded. The failure is not classified at this G2: register row KR-09 covers these nodes, says FIXED with 0 red (after the re-pin of AFS-W3-22-P3), and nothing records that they are red again. An expected mechanism is not a disposition. OD-AF-76, which left the same nodes to the M3 rebind, did not count R17 among its points and covered the previous G2 only.

**What closes them** (either one, then the auditor confirms):

| Path | Who | Content | Cost and limit |
| --- | --- | --- | --- |
| Operator disposition (recommended) | Operator | a decision naming G2 `4d605cc0` that accepts R17 and PT-V04 (the F10 `--check` and the two `test_b6_f10_*` nodes) as red for PT-Q02 until the M3 re-pin | one decision; no run; the nodes stay red and I-8 still requires them green at M3 |
| Re-pin before PT-Q02 | agent work, with the Operator's consent for the run | move `TEST_EXECUTION_SHA` to the G2 content, L3 replay of EBH-7, re-render; F10 `--check` IN SYNC and PT-V04 `complete: true` | a CI run that is not consented today; changes files under `tests/qualification`, so its effect on G2 and the held paths has to be ruled first; M3 pins again later |

Not sufficient: an agent-written register row of class EXPECTED-RED-UNTIL. The specification allows that class for a red that only a named later task removes, but AFS-W3-22 limits the reclassification to KR-08 ("no other row may"), and FCS requires that no such row is left unfixed. The M3 re-pin itself cannot close PT-Q02, because it comes after it.

Agent work that is due in any case and does not by itself change this verdict: record the recurrence against KR-09.

### 12.5 Condition for PASS

One of the two paths of section 12.4 is taken for R17 and PT-V04, and the auditor confirms it on a tree identical to G2 outside `docs/` (or, for the second path, on the tree that the ruling on G2 allows). Nothing else in section 7 is open. A later product change voids this.

### 12.6 Observations and limits

- The dossier notes that the RB-2 order (step 10 before step 11) is not met as a PASS while this verdict is NOT PASS. That is an input for RB-2 activation, not for this verdict.
- A waiver or a RESIDUAL acceptance is not a PASS of the row. FCS, M3 and ENTRY have their own conditions and OD-AF-101 does not cover them.
- The local logs exist only on one machine; if they are removed, the digests above cannot be checked again.
- The mapping of nodes to rows for the local pytest commands and the CI jobs rests on the commands as recorded; the output of the CI jobs was checked as counts, not node by node.
- The limits of section 10 on the delta reading are unchanged.

### 12.7 Proposed register row

`| AFS-W4-01 PT-Q02 audit, second ruling | a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999 (G2) | NOT PASS (R17 and PT-V04 red without disposition; 86 evidenced, 3 by equivalence, 7 accepted by OD-AF-101; 0 blocking findings) | audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md |`

## 13 Third ruling, 2026-12-28 (item AFS-W4-01-P391)

### 13.1 Verdict

**PASS** for AFS-W4-01 (PT-Q02) at G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Blocking findings: 0. The verdict is not conditional.

R17 and PT-V04 are **not green**. The F10 `--check` and the two `test_b6_f10_*` nodes stay red. The PASS rests on the Operator's acceptance of them, and of seven rows not run or not demonstrated, not on a passing result.

### 13.2 OD-AF-104, checked

Read at `development` `3160397b021740080c1e226ad10889b481ad75de` (PR 2379): the record `operator_decisions/OD-AF-104-PT-Q02-R17-PT-V04-RED-UNTIL-M3-REPIN-2026-12-28.md`, its register row and section 2c of `KNOWN_RED_REGISTER.md`. `git diff` from G2 to that head outside `docs/` is empty. No pytest and no CI run by the auditor.

| Test | Result |
| --- | --- |
| A real Operator act | yes. Checked in the session transcript `c1bf33ea`, not only in the record: the question at 2026-12-28T19:51:07Z, then a message of human origin at 19:51:12Z, main chain, reading `Opcja A` |
| Names this G2 | yes: the closing question carries the full SHA `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Covers what section 12.4 asked | yes: R17 and PT-V04, that is the F10 `--check` and the two `test_b6_f10_*` nodes, red for PT-Q02 until the M3 re-pin |
| Tree | identical to G2 outside `docs/` |

The condition of section 12.5 is met.

### 13.3 Obligations

Only R17 and PT-V04 change: from (R), red without a disposition, to accepted red.

| State | Count | Content |
| --- | --- | --- |
| (a) evidenced at this G2 or on a tree identical outside `docs/` | 86 | section 12.3 |
| (b) carried by equivalence | 3 | section 12.3 |
| (W) not run or not demonstrated, accepted by OD-AF-101 | 7 | probe, R04, R24, R25, replay rows 12, 52, 53 |
| (RA) run and red, accepted by OD-AF-104 | 2 | R17, PT-V04 |
| (R) red without a disposition | 0 | none |
| Total | 98 | |

The (W) and (RA) rows are dispositions for PT-Q02 and are not a PASS of the rows themselves. In the table of section 8, "Evidence at final G2" now reads: no violated condition on this basis.

### 13.4 Open, not blocking this verdict

| Item | State | Who and when |
| --- | --- | --- |
| R17 and PT-V04 green | required by I-8 at M3; OD-AF-104 gives no tolerance there | agent work at AFS-W6-11 (re-pin and replay), with the consent its run needs |
| KR-09 row and JSON twin | still say FIXED; section 2c records the recurrence and changes neither | agent work; before FCS or M3 relies on the register |
| RB-2 COND-1 | the certifier record of AFS-W4-02-P389 is CONDITIONAL on this verdict | a certifier, by a new dated entry; this ruling certifies nothing |
| RB-2 order | step 10 reads PASS only after steps 11 and 12 were performed | for the certifier to state |
| FOLLOW-UP and RESIDUAL observations of section 8 | unchanged; D-5 (G2 not ratified, OD-AF-99) is no condition of this verdict | as recorded there |

### 13.5 Independence and limits

- Same auditor as sections 1 to 12. The certifier record discloses that one desktop session is recorded as implementation session and as campaign orchestrator. That session also launched this auditor and put the OD-AF-104 question. The separation is between sub-agent identities.
- The limits of sections 10 and 12.6 are unchanged.
- The verdict holds for G2 and for trees identical to it outside `docs/`. A later product change voids it.

### 13.6 Proposed register row

`| AFS-W4-01 PT-Q02 audit, third ruling | a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999 (G2) | PASS (R17 and PT-V04 red, accepted by OD-AF-104; 86 evidenced, 3 by equivalence, 7 accepted by OD-AF-101; 0 blocking findings) | audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md |`
