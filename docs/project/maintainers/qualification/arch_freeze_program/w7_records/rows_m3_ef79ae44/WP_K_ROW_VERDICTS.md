# W7 row verdicts WP-K (OBS, REG) at M3 `ef79ae447d`

Item: AFS-W7-05-P291 (AFS-W7-12, AFS-W7-16). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Independent row auditor of WP-K. M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`, G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`.

## 1. Evidence

| Key | Evidence | Tested SHA | Result |
|---|---|---|---|
| L1 | own run, `tests/qualification/qual_x` (8 test files) | M3, detached worktree | 98 passed, exit 0 |
| L2 | own run, the 36 proof nodes named by the `qual_x` rollup and P2 to P4 catalogs that are neither gate-marked `tests/unit` nodes nor `qual_x` files | M3 | 36 passed, exit 0 |
| L3 | own run: the OBS spine, conformance, event, export, diagnostics and receipt-scope files, TRACE-X P0, P1 identity, P2 reconstruction, P3 attribution and P6 gates, and `s5_27/test_ecs_s5_27_campaign_b_closure.py` | M3 | 338 passed, exit 0 |
| C1 | `ci full` 51918289595, 16 of 16 non-skipped jobs | `b7606d2721` | success; no JUnit artifact, so node names are not listed |
| C2 | `governance-fast` in run 51926827203 | M3 | success, 5000 tests |
| S1 | WP-D2 run, 7 `state_x` files (record on branch `afs-w7-rows-wpd2-m3-ef79ae44` at `09931a67a5`) | M3 | 567 passed, 6 skipped |
| S2 | own run, the other 6 `state_x` files (13 of 13 with S1) | M3 | 180 passed, exit 0 |
| F1 | WP-E run, `tests/qualification/config_x` (branch `afs-w7-rows-wpe-m3-ef79ae44` at `33a2f69f5c`) | M3 | 199 passed |
| P1 | WP-H run, 11 `compat_x` files with two other files (branch `afs-w7-rows-wph-m3-ef79ae44` at `ca4c05a7be`) | M3 | 281 passed |
| P2 | own run, the other 16 `compat_x` files (27 of 27 with P1) | M3 | **17 failed**, 160 passed, exit 1 |
| T1 | own run, 3 `tenant_x` counter pinning files | M3 | 41 passed, exit 0 |
| K1 | own runs for section 4, separate environments: `--extra dev-ci --extra dev-unit-cert --extra dev`; for the `pdc_x` cases also `--extra llm-all --extra llm-langchain-ollama` | M3 | see section 4 |

Own runs: `python -m pytest <files or nodes> -q -p no:randomly -rfEs --junitxml=<file>`, environment `uv sync --extra dev-ci --frozen`, `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, clean checkout before the runs, Windows 11. They were made because no usable named-node run at M3 exists for these files (`AFS_W7_05_M3_RUN_INDEX.md` sections 1 to 9 are bound to `026479a835`; the M3 pin record states the lanes were not re-run at T3). JUnit files are kept outside the repository.

Carry-forward of C1: `git diff --stat b7606d2721 ef79ae447d -- intergrax agents applications tests testing_support scripts pyproject.toml uv.lock .github` gives one file, `tests/qualification/ebh_7/_constants.py` (4 insertions, 1 deletion). No `tests/unit` file imports it (FCS T3 record, section c). No row below reads it. `git diff --name-only ef79ae447d 524805e7c0` outside `docs/` is empty.

SHA-256 of own JUnit files: P2 `81dde12b22b5e1eb70cd24a1cb016aeb8a847c169a541a215d9de1dc11e6abb8`, S2 `ccb20f6bdf5e6160cee5f2d05c6d515228e8aa5ebad8862da5571b16e3891e6f`, T1 `9e68576eb70cee2e9afef65b765e8d3b74707d8a34819b2f1001f061eb5ff8fe`.

No result of an earlier SHA is used as evidence. My earlier verdicts at `9d91c812` are cited only for which nodes belong to a row.

## 2. Rows

| Row | Verdict | Class | Evidence and reading at M3 | Closing action |
|---|---|---|---|---|
| FRZ-OBS-01 | PASS | - | L3: universal spine scenarios, spine publication budget, typed OTLP sink transport | none |
| FRZ-OBS-02 | PASS | - | L3: exporter failure keeps the canonical event; diagnostic persistence does not mutate reconstruction; TRACE-X P0 | none |
| FRZ-OBS-03 | PASS | - | L3: diagnostics owns no execution lifecycle; reconstruction input immutable; TRACE-X P6 terminal authority gate | none |
| FRZ-OBS-04 | PASS | - | L3: TRACE-X P1 identity, child lineage, W3C trace context, terminal failure correlation | none |
| FRZ-OBS-05 | PASS | - | L3: TRACE-X P6 gates, terminal event persistence scenario, terminal failure problem read model | none |
| FRZ-OBS-06 | PASS | - | L3: TRACE-X P3 tool and provider effect attribution, spine scenarios | none |
| FRZ-OBS-07 | PASS | - | L3: conformance file, delivery receipt tenant scope, TRACE-X P2 reconstruction | none |
| FRZ-REG-01 | PASS | - | L1 (rollup, catalog integrity), L2; the gate-marked `tests/unit` rollup nodes by C1. Scope OD-AF-41 ruling 1 | none |
| FRZ-REG-02 | PASS | - | L1 (P2, P3), L2, C1 | none |
| FRZ-REG-03 | PASS | - | L1 and L2: rollup negative controls, P2 negative ingress, P3 stale allowlist control, HARNESS-01 negative nodes | none |
| FRZ-REG-04 | PASS | - | L1: `test_qual_x_reg04_allowlist_minimality.py`. Scope is the five allowlists of the REG-04 inventory (OD-AF-64 point 6); allowlists outside it are not judged | none |
| FRZ-REG-05 | FAIL | HIGH | The requirement is zero stale inventories. The COMPAT-X closed-world inventory pin is stale at M3 (P2, section 2a): `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py:90-95` and the line-keyed exclusion pins. STATE-X, CONFIG-X, TENANT-X, P3 and s5_27 are green (S1, S2, F1, T1, L1, L3) | re-pin the COMPAT-X inventory against the M3 tree with attribution of each difference, or an Operator decision on this red |
| FRZ-REG-06 | PASS | - | The node that failed this row at `9d91c812` is gate-marked and in the successful runtime shard of C1; its helper uses a spawn context at M3 (`sqlite_tool_life_l3_r8_cross_process_proof.py`). The dependency boundary test file (DF-006, DF-015, DF-057) is gate-marked and in the same shard; `30f433a3d2` and `cc007acb7c` changed those races, `cc007acb7c` after the last recurrence named in DF-057 (at `0f115ea7`), but whether every named race is removed was not established. I found no two-outcome node recorded at M3. Limit: the L3-R8 cause is recorded as not established (DF-110, DF-207) and DF-128 stays unclassified; the verdict rests on the absence of an observed difference, not on a proof of determinism | none |
| FRZ-REG-07 | NOT DETERMINABLE | E | No clean-checkout delta run at M3 exists. 522 `test_*.py` files in 73 directories were added or changed since `026479a835`: a broad run, outside an auditor's test budget, so it was not made. L1 to K1 cover only selected files; P2 already shows reds that the known-red register does not list | the command in section 2b, in Operator mode or CI |
| FRZ-REG-08 | PASS (A) | - | L1: P4 determinism and environment classification; L2 P4 nodes. Live sub-row (B) is EXCLUDED under X-1 (OD-AF-27) | none |
| FRZ-REG-09 | PASS | - | OD-AF-64 point 7: OD-AF-41 ruling 1 applies, so the set is the Population E rollup; it passes (L1, L2, C1) | none |
| FRZ-REG-10 | PASS | - | L1: `test_qual_x_p5_freeze_qualification_suite_assembly.py` | none |

## 2a. FRZ-REG-05 counter review at M3

Method as in `AFS_W7_05_M3_REAUDIT_evidence/REG05_COUNTER_REVIEW_M3.md`. I did not author any of the re-pins.

| Counter | Pinned at M3 | Recomputed at M3 | Method | Judgement |
|---|---|---|---|---|
| TENANT-X head carrier total | 891 | 891 | own AST scan over `git cat-file` content with the exclusion parts of `tenant_x/_discovery.py`; 890 at `026479a835`, the one addition is `KafkaEnvelope.tenant_id` | correct; T1 green |
| STATE-X explicit mechanism classifications | no numeric pin | 217 keys, 217 unique (same count at `9d91c812`) | parse of the dict keys | S1 and S2 green |
| COMPAT-X raw candidates | 7643 | **7640** | `build_closed_world_report()` | **stale** |
| COMPAT-X exclusions | 5510 | **5507** | the same | **stale** |
| COMPAT-X semantic surfaces | 2133 | 2133 | the same | matches |
| COMPAT-X accepted remainder and fingerprint | 7642, `d8c5c8a5...` | **7639**, `9f3d067b...` | P2 assertion messages | **stale** |
| CONFIG-X | no counter in the earlier review | - | suite only (F1) | green |

The 17 failures are in `test_compat_x_event_evolution_r3_r1_gates.py` (7), `test_compat_x_pdc_x_p7_repin_delta.py` (4), `test_compat_x_rp4_pin_negatives.py` (4), `..._versioning_r1_r3_identity_gates.py` (1) and `..._versioning_r1_r5_semantic_identity_reconciliation_gates.py` (1). Eight pinned exclusion ids are not found: wire calls in `uaep_step_bridge.py`, `tool_loop.py` and `tool_planning_service.py`, keyed by line. Those three files lost lines after the last re-pin (measured at `fca028eaa`) in the FRZ-DEBT-03 alias removal (`088c969ddf`, `8d5b8a6c83`), with the same number of `model_*` calls per file, so the ids moved. Which three candidates account for the net difference was not identified. `compat_x` is in no CI workflow, so C1 and C2 do not show it.

## 2b. FRZ-REG-07 command

```
git diff --name-only --diff-filter=AMR 026479a835 ef79ae447d -- ':(glob)tests/**/test_*.py' > delta.txt
uv run --extra dev-ci pytest @delta.txt -q -rfEs -p no:randomly --junitxml=delta.xml
```

From a clean detached checkout of M3, run by the Operator in Operator mode (heavy tests enabled in the process environment) or by CI, with the manifest: interpreter, `uv.lock` hash, extras, OS, `git status --porcelain`.

## 3. Counters

| Family | PASS | PASS (A) | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
|---|---|---|---|---|---|---|
| OBS (7) | 7 | 0 | 0 | 0 | 0 | 0 |
| REG (10) | 7 | 1 | 0 | 0 | 1 | 1 |
| Total (17) | 14 | 1 | 0 | 0 | 1 | 1 |

The excluded live sub-row of REG-08 is not counted as a row.

## 4. Eight older PROVEN-ENV rows (proven before M3)

The register's M3 rule is labelled proposed. It matters for a row that is counted as an expected red at M3.

| Row | Carry-forward to M3 | Basis, or what is owed |
|---|---|---|
| KR-01 | holds | C1 installs the dependency group and the unit shards collect `tests/unit` without a collection error |
| KR-02 | holds | as KR-01, `psycopg` |
| KR-05 | holds | `gate-governance-wiring` succeeded in C1 |
| KR-21 | holds (run at M3) | the register does not enumerate the cases; I ran the 29 test files that import-skip `duckdb`, `anthropic`, `langchain_core`, `fastmcp` or `celery`, name `duckdb`, or use the MCP subprocess fixtures, one area per run: 916 passed, 0 failed, 0 skipped. `pdc_x` needed the provider extras: without them 30 failed and 8 were skipped on `cohere`, `mistralai`, `langchain_ollama` and `google.genai`, which the row name does not list (the register already notes this for `google.genai`) |
| KR-22 | holds | `git diff --stat b7b6dce70 ef79ae447d` over the launcher test and `scripts/enterprise_audit` is empty; `pyproject.toml` only registers a `cuda` marker, `uv.lock` unchanged. Modules the launcher calls outside that directory were not traced |
| KR-25 | holds (run at M3) | both materialization files with a short `--basetemp`: 57 passed |
| KR-29 | holds (run at M3) | `test_redis.py` with the `dev` extra in the K1 environment: 6 passed |
| KR-30 | holds (run at M3) | `test_capability_graph_deploy_gate.py` and `test_package_wiring.py`, `qdrant-client` installed: 14 passed |

## 5. Owed by the Operator

No decision is pending. FRZ-REG-05 closes by the re-pin named in section 2 or by an Operator decision on that red.

## 6. Findings for the deferred register

- At M3 `tests/qualification/compat_x` has 17 failing tests (stale inventory pins, section 2a). They are not in the known-red register, so its proposed M3 rule (red set equals the ENV and OUT rows) does not hold for this suite.
- The `required_input` text of EQOA-A4-027 in `ECS-S5-27/build_campaign_b_closure.py` and its committed record cites `fastapi_router.py:23`, `:17`, `:17` and `tool_wiring.py:105` as `'lab'` tenant sites; at M3 those lines contain no `'lab'` tenant literal.

## 7. Limits

- A PASS states that the row's named proof runs hold at M3; rows were not re-audited beyond those inputs.
- C1 does not list node names; a gate-marked node is taken as passed because its shard succeeded.
- `igx_goal test-claim` and `test-record` were not run: the order gives no claim for this sub-agent.
