# PT-Q02 independent re-audit result, 2026-12-05 (MEP W4 / WP-12 `PT-Q02`)

**Banner:** Independent re-audit after the 043-H A5 and 051-I A1 remediation. **Not** G2 PASS, **not** RB-2, **not** FCS, **not** ARCH-FREEZE CLOSED. G2 is not set; Operator-reserved gates are not claimed.

| Field | Value |
|---|---|
| **Verdict** | **FAIL** |
| **Audited SHA** | `7b31cddc09d64b7f10326b66f1f622664503a18b` (`origin/development` at audit start; contains `dd2723ce2136c3d70fad614069509a817be63382`, PR 909) |
| **Previous result** | [`PT_Q02_RESULT.md`](PT_Q02_RESULT.md) (CANDIDATE at `ea923cf03`) |
| **ACT-N11 baseline** | `a73d15ab3` |
| **Worktree** | `D:/Projekty/_wt/intergrax/af-ptq02-reaudit` (branch `af-ptq02-reaudit`) |
| **Logs** | `D:/Projekty/_wt/intergrax/_scratch/af-ptq02-reaudit/` |
| **Product or test files changed** | none |
| **Environment** | `uv sync --extra dev-ci --extra dev-unit-cert --frozen`, exit 0 (`00_uv_sync.log`) |

The auditor session did not author or implement any of the audited remediation. Each pytest run used the machine test slot, one pytest per step, no `-n`.

## 1. Why FAIL

1. **MAJOR, T-IGX-043-H: the three A5 target tests are red at the audited SHA.** V4: 3 failed, 16 passed (`02_v4_head.log`). Failing: `test_run_reference_production_activates_composition_before_uvicorn`, `test_run_reference_production_uses_same_composition_stores`, `test_hosted_process_launcher_emits_safe_json`. Error: `MemoryProviderAdmissionError ... reason_code=qualification_evidence_missing; provider_id=sqlite.user_profile`.
   - V4 at `dd2723ce2` (PR 909 merge): 19 passed (`03_v4_dd2723ce2.log`). V4 at `23992731a` (PR 907 merge): 3 failed, 16 passed (`04_v4_pr907merge.log`). The regression entered with the PR 907 merge, after the remediation.
   - Cause: PR 907 makes `wire_application_environment` pass `qualification_evidence_registry=None` and `durability_evidence_registry=None` explicitly. The helper `testing_support/mcp_ac3_strict_product_memory_test_wiring.py` seeds evidence with `kwargs.setdefault`, which does not replace an explicit `None`.
   - Confirmed by a probe plugin outside the repository that drops the `None` values before the helper runs: V4 19 passed (`19_v4_probe_head.log`, `ptq02_none_probe.py`). The probe is diagnostic only and is not part of the verdict evidence.
2. **MAJOR, T-IGX-051-I: mandatory V2 regression is still not green.** 25 V2 files plus the LKW environment profile test file and the AC6 gates: 17 failed, 291 passed (`05_v2_051i_head.log`). 16 failures are in V2 and 1 is the LKW closure test. The stated residuals (4 deploy-gate tests and 1 LKW test) do not cover the 16.

| File (V2) | Failures |
|---|---|
| `tests/unit/applications/test_agent_runtime_governance_wiring.py` | 7 |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py` | 5 |
| `tests/unit/runtime/architecture/test_platform_execution_unification_u3_agent_plugin_execution_closure.py` | 3 |
| `tests/unit/applications/test_package_wiring.py` | 1 |

Error classes seen: missing `skill_profile` for skill-bearing agents (`ApplicationManifestConformanceError`), missing package contract authority, missing embedding provider binding under STRICT or PRODUCT, removed `intergrax/agents/uaep.py` (`FileNotFoundError`). At `dd2723ce2` the same set has 21 failed, 287 passed (`06_v2_051i_dd2723ce2.log`); the only difference is the 4 deploy-gate tests. The two non-deploy-gate failures targeted by A1 (`test_pis_02_f`, install-to-rollback) now pass.

## 2. Stated residuals, verified

| Residual | Finding |
|---|---|
| 4 deploy-gate tests (embedding provider, `qdrant-client`) | Red at `dd2723ce2`, **green at the audited SHA** (fixed by PR 907, `29b399884`). No longer a residual. |
| `test_lkw_package_closure_accepts_pipeline_graph_trigger` | Pre-existing: red at `94096e270` (`09_lkw_closure_94096e270.log`), `dd2723ce2` and the audited SHA with `vector_store 'inmemory' has catalog status beta`. Still open. |

## 3. Ticket-level remediation state

| Ticket | Prior audit 2026-12-04 | Now |
|---|---|---|
| T-IGX-043-A | FAIL | The two red FC-1 tests are green (`01_remediated.log`: 125 passed, 3 failed, all three failures are the 043-H V4 tests). Amendment A4 and finding C1 were not re-reviewed here. |
| T-IGX-043-H | FAIL | **FAIL** (section 1, item 1). V1 green. V2, V3, V5 (26 files): 238 passed, 4 failed, 1 xfailed (`18_043h_v235_head.log`). |
| T-IGX-051-I | PASS code, V2 open | V1 green; **V2 still red** (section 1, item 2). |

043-H V2/V3/V5 failures: `test_environment_wiring_without_llm_selection_does_not_materialize_adapter` (empty OTLP endpoint), two `test_build_acp_session_host_from_harness_strict_tenant_governance_*` tests (`ORG_STORE_NOT_DURABLE`), and the LKW closure test. The count matches the 4 reds recorded earlier for the owner (V2 1, V3 3); their history was not replayed here.

## 4. PT-Q02 wave checks

| Check | Command or scope | Result |
|---|---|---|
| RW negatives and CONFIG-X | 18 files `test_rw_tenant*` / `test_rw_supply*` plus `tests/qualification/config_x/` | 341 passed, exit 0 (`08_rw_neg_configx_head.log`) |
| Fallback census | `git diff a73d15ab3..HEAD -- intergrax/ agents/ applications/`: 557 paths (`product_paths_changed_between`: 555) | accounted, table below (`11_census.log`) |
| `verify_iiac_policy_activation.py` | audited SHA | exit 0: IN_FORCE @ IIAC-2026-11-05.1, IN_FORCE_PRODUCT_NOT_CERTIFIED, 321 product paths since `6d88e7e381` (`10_act_n11.log`) |
| `validate_policy_registry.py` | audited SHA | exit 0 |
| governance-fast | `tests/unit/governance/` | exit 1: 1984 passed, 1 failed, 1 skipped, 15 errors in 2376 s (`07_governance_head.log`); breakdown below |

governance-fast breakdown:

- 1 failure: `test_pfp_post_freeze_policy_gate.py::test_git_failure_is_an_error` (section 5).
- 15 errors: all `test_evol_x_real_repo_fresh_clone.py`, `git` `Filename too long` while cloning into the default Windows temp path.
- Rerun of that file with a short `--basetemp` (`21_fresh_clone_full.log`): 7 passed, 8 failed in 1469 s; all 8 failures are again Windows path-length errors during clone, reset or checkout. These 8 are **not verified** on this machine. A first, shorter rerun hit its timeout (`20_fresh_clone_short_tmp.log`).
- The ACT-N11 failures reported in the previous result did not occur in the other files.

| Census pattern | All patch lines | Added lines |
|---|---|---|
| `InMemory` | 137 | 30 |
| `SandboxSessionManager(` | 6 | 4 |
| `return None` | 339 | 206 |
| `getenv` | 18 | 6 |
| `environ.get` | 68 | 33 |
| `or "log"` | 7 | 1 |
| `or Null` | 1 | 0 |
| `fallback` | 157 | 112 |
| `Stub` | 51 | 20 |

The census is a pattern count; hits were not mapped to ticket residuals.

## 5. PR 909 failing checks

| Check | Touches PT-Q02 | Without PR 909 | At the audited SHA |
|---|---|---|---|
| `governance-fast`: `test_pfp_post_freeze_policy_gate.py::test_git_failure_is_an_error` (CI: 1 failed, 1998 passed, 2 skipped, `13_ci909_govfast.log`) | Only as part of the observational governance suite (check 4). PR 909 changed no governance file. | Reproduces at `93d1efd89` (first parent of the PR 909 merge): `INACTIVE: the held-path freeze is not active` (`14_pfp_ent_93d1efd89.log`) | still red (`07_governance_head.log`) |
| `ent-audit-fast`: `ENT-A-PRD-01` (`12_ci909_entaudit.log`) | Not one of the four PT-Q02 checks; it runs `scripts/gates/check_application_production_gates.py`. | Reproduces at `93d1efd89` with `ENT_AUDIT_X_SEMANTIC=1`: 1 failed (`15_prd01_93d1efd89.log`) | **green**: 1 passed (`16_prd01_head.log`), gate script exit 0 |

Neither failure is caused by PR 909. The `TRACKED_DEBT` findings in the same CI run (`ENT-A-PRD-02`, `REG-03`, `TEN-01`, `TEN-02`) were not examined.

## 6. To reach PASS

1. 043-H: make the strict-product test helper seed evidence when the caller passes `None` (test support only), then rerun V4 and the helper consumers.
2. 051-I: fix the 16 V2 failures under a product ticket, or record an explicit Operator disposition for them.
3. Disposition for the LKW closure test and the 3 other 043-H V2/V3 reds.
4. Re-audit at one pinned SHA; this run shows that a later merge can turn a verified remediation red.

## 7. Limitations

- No mutation of product hunks was performed (this session was barred from editing product code or tests). The RW check is a negative-test replay, as in the previous result.
- Auditor model: Sonnet 5.5 (the MEP session table names Opus).
- PROD-Q, full regression and pyright were not run. Environment stayed frozen (C10/C15).
- T-IGX-043-B/D/E/G, 044-F and 046-D were not re-audited.
- The first run (`01_remediated.log`) ended with exit 124: tests finished in 85 s but the pytest process did not exit before the timeout.
- Nothing merged after the audited SHA is covered.
