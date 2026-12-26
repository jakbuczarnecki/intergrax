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

Own runs: `python -m pytest <files or nodes> -q -p no:randomly -rfEs --junitxml=<file>`, environment `uv sync --extra dev-ci --frozen`, `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, clean checkout before the runs, Windows 11. They were made because no usable named-node run at M3 exists for these files (`AFS_W7_05_M3_RUN_INDEX.md` sections 1 to 9 are bound to `026479a835`; the M3 pin record states the lanes were not re-run at T3). JUnit files are kept outside the repository.

Carry-forward of C1: `git diff --stat b7606d2721 ef79ae447d -- intergrax agents applications tests testing_support scripts pyproject.toml uv.lock .github` gives one file, `tests/qualification/ebh_7/_constants.py` (4 insertions, 1 deletion). No `tests/unit` file imports it (FCS T3 record, section c). No row below reads it. `git diff --name-only ef79ae447d 524805e7c0` outside `docs/` is empty.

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
| FRZ-REG-05 | NOT DETERMINABLE | E | Shown at M3: P3 inventory integrity (L1) and the s5_27 builder and record (L3). Not shown: the recomputed counters of the compat-x, config-x and state-x inventories. Neither C1 nor C2 collects these directories (48 test files, above the targeted limit), and only single state-x nodes are in L2 | run `tests/qualification/compat_x`, `config_x` and `state_x` once each at M3, then the independent counter review |
| FRZ-REG-06 | PASS | - | The node that failed this row at `9d91c812` is gate-marked and in the successful runtime shard of C1; its helper uses a spawn context at M3 (`sqlite_tool_life_l3_r8_cross_process_proof.py`). The dependency boundary test file (DF-006, DF-015, DF-057) is gate-marked and in the same shard; `30f433a3d2` and `cc007acb7c` changed those races, `cc007acb7c` after the last recurrence named in DF-057 (at `0f115ea7`), but whether every named race is removed was not established. I found no two-outcome node recorded at M3. Limit: the L3-R8 cause is recorded as not established (DF-110, DF-207) and DF-128 stays unclassified; the verdict rests on the absence of an observed difference, not on a proof of determinism | none |
| FRZ-REG-07 | NOT DETERMINABLE | E | L1 to L3 come from a clean checkout with a recorded lock hash but cover only this package's files. No clean-checkout delta run at M3 exists: 522 `test_*.py` files were added or changed since `026479a835` | one clean-checkout delta run at M3 with environment manifest and every red classified |
| FRZ-REG-08 | PASS (A) | - | L1: P4 determinism and environment classification; L2 P4 nodes. Live sub-row (B) is EXCLUDED under X-1 (OD-AF-27) | none |
| FRZ-REG-09 | PASS | - | OD-AF-64 point 7: OD-AF-41 ruling 1 applies, so the set is the Population E rollup; it passes (L1, L2, C1) | none |
| FRZ-REG-10 | PASS | - | L1: `test_qual_x_p5_freeze_qualification_suite_assembly.py` | none |

## 3. Counters

| Family | PASS | PASS (A) | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
|---|---|---|---|---|---|---|
| OBS (7) | 7 | 0 | 0 | 0 | 0 | 0 |
| REG (10) | 7 | 1 | 0 | 0 | 0 | 2 |
| Total (17) | 14 | 1 | 0 | 0 | 0 | 2 |

The excluded live sub-row of REG-08 is not counted as a row.

## 4. Eight older PROVEN-ENV rows (proven before M3)

The register's M3 rule is labelled proposed. It matters for a row that is counted as an expected red at M3.

| Row | Carry-forward to M3 | Basis, or what is owed |
|---|---|---|
| KR-01 | holds | C1 installs the dependency group and the unit shards collect `tests/unit` without a collection error |
| KR-02 | holds | as KR-01, `psycopg` |
| KR-05 | holds | `gate-governance-wiring` succeeded in C1 |
| KR-21 | owed | optional provider extras are not part of C1; run the registered cases at M3 with those extras (the row registers skips, not reds) |
| KR-22 | holds | `git diff --stat b7b6dce70 ef79ae447d` over the launcher test and `scripts/enterprise_audit` is empty; `pyproject.toml` only registers a `cuda` marker, `uv.lock` unchanged. Modules the launcher calls outside that directory were not traced |
| KR-25 | owed | inputs changed (`intergrax/agent_distribution/sqlite_stores.py`, the adapter test); run both materialization files at M3 with a short `--basetemp` on Windows |
| KR-29 | owed | redis providers and registry modules changed since `b7b6dce70`; run `tests/unit/integrations/providers/key_value_cache/test_redis.py` at M3 with `--extra dev` |
| KR-30 | owed | the deploy gate file is marked `no_ci`, product inputs changed; run `test_capability_graph_deploy_gate.py` and `test_package_wiring.py` at M3 with `--extra vector-qdrant` |

## 5. Owed by the Operator

Nothing for these 17 rows.

## 6. Findings for the deferred register

- The `required_input` text of EQOA-A4-027 in `ECS-S5-27/build_campaign_b_closure.py` and its committed record cites `fastapi_router.py:23`, `:17`, `:17` and `tool_wiring.py:105` as `'lab'` tenant sites; at M3 those lines contain no `'lab'` tenant literal.

## 7. Limits

- A PASS states that the row's named proof runs hold at M3; rows were not re-audited beyond those inputs.
- C1 does not list node names; a gate-marked node is taken as passed because its shard succeeded.
- `igx_goal test-claim` and `test-record` were not run: the order gives no claim for this sub-agent.
