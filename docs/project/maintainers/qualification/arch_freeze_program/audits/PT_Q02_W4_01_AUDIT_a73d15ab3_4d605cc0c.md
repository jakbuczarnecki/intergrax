# PT-Q02 formal verdict: AFS-W4-01, range a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999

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
