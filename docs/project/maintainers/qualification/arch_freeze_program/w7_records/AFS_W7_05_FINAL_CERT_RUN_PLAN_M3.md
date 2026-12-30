# AFS-W7-05 - run plan of the one final certification run at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

This record prepares the run. It does not report a run, a PASS or a row verdict. Nothing was dispatched.

## Authority

[OD-AF-109](../operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md) point 7: one collective CI run of the suites of the W7 rows without evidence at M3, the single full run at the end. The consent covers that one run only. A re-dispatch needs its own consent.

M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Mechanism

- Workflow profile `w7_final_m3` in `.github/workflows/unit-tests.yml`, `workflow_dispatch` only.
- The tested tree is `qualification_sha`. The file list `tests/qualification/_lists/w7_final_m3_files.txt` comes from the workflow ref and is removed from the runner before the tests start.
- Six shards in one dispatch, `fail-fast` off. Inside a shard each suite directory is one pytest process with its own JUnit XML, log and `--durations=50`; a red suite does not stop the next one. No `-x`, no `--maxfail`, no xdist.
- `ENT_AUDIT_X_SEMANTIC=1`, the PostgreSQL 16.6 service of `gate-tests-shard`, and only extras already declared and used by existing workflows.
- Artifacts `w7-final-m3-<shard>-<sha>`, retention 90 days.
- `-p no:cacheprovider` is not passed: with it pytest exits 4 (`Unknown config option: cache_dir`) in this repository (DF-291).

Job limit 360 minutes, test step limit 340 minutes. A shard that reaches the limit keeps the XML of the suites it had finished; the suite running at that moment has none.

## File list

340 files, every one present at M3 (`git ls-tree` of M3).

| Source | Files |
|---|---|
| Files cited by the PENDING W7 rows and not evidenced at M3 | 329 |
| Added for FRZ-PRD-04, 05, 10, 12 and not already among the 329 | 7 |
| `roadmap_replay_x` files added for W6-13 row 6 | 4 |

The node patterns of FRZ-PRD-04/05/10/12 in `rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md` were resolved to files this way: the 21 files that record names for its own run ("Run L"), plus `tests/qualification/pdc_x/xd/test_xd_05_host_background.py` (the second `test_xd05_*` file) and `tests/unit/architecture/test_nt_prd_red_first_probes.py` (`test_nt_prd_05`, `_05b`). `git grep` of the node names at M3 found no other file for the dim9, dim13, dim14, dim16, `pb_s10`, `r12`/`r13` ASGI, IG-F01, S2b, P2-N02, `pv1_h` and `sfc_07` patterns. "Hook guard durable nodes", "Kafka terminal nodes" and "LKW composition files" are not node names; they are taken from the Run L file list.

The four `roadmap_replay_x` files are `test_ec03_prod_delta_disposition.py`, `test_roadmap_replay_x_closure_counter_integrity.py`, `test_roadmap_replay_x_mechanical_exit_gates.py` and `test_roadmap_replay_x_row_head_freshness.py`. The reviewer refused W6-13 row 6 for lack of one completed result with JUnit XML. Locally the freshness file needs over 45 minutes, so it has its own shard.

## Shards and files per suite

| Shard | Files | Suites (files) |
|---|---|---|
| `ent-audit` | 96 | `ent_audit_x` 96 |
| `replay-freshness` | 1 | `roadmap_replay_x` 1 |
| `replay` | 3 | `roadmap_replay_x` 3 |
| `qual-prod` | 73 | `prod_q` 46, `compat_x` 22, `pdc_x` 5 |
| `qual-other` | 93 | `ebh_6` 15, `state_x` 13, `control_planes` 11, `inspect_01` 9, `qual_x` 8, `config_x` 7, `governance` 7, `ce_01` 3, `ebh_7` 3, `host_01` 3, `session_01` 3, `bg_01` 2, `ce_02` 2, `plug_03` 2, `enterprise_campaign` 1, `harness_02` 1, `memory_behavior` 1, `plug_04` 1, `sched_01` 1 |
| `rest` | 74 | `unit/runtime` 19, `unit/applications` 18, `unit/queueing` 9, `unit/core` 5, `integration/rag` 3, `unit/hosting` 3, `integration/agent_distribution` 2, `integration/runtime` 2, `unit/integrations` 2, `unit/rag` 2, `unit/tools` 2, `applications/local_workspace_application` 2, `integration/eval` 1, `unit/agent_distribution` 1, `unit/agents` 1, `unit/architecture` 1, `unit/eval` 1 |

## Expected reds

Four nodes are class OUT at M3 until CLOSED ([OD-AF-107](../operator_decisions/OD-AF-107-FOUR-NODES-OUT-UNTIL-CLOSED-M3-AF686CD4-2026-12-29.md)). Their files stay in the list, so the `qual-prod` shard and the run end red.

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux`

A red run conclusion is therefore not a verdict. The reviewer reads the JUnit XML node by node; every other red is outside OD-AF-107 and OD-AF-109.

## Expected skips

The list below is what is known before the run, not a complete list.

| Skip | Count | Reason |
|---|---|---|
| `ent_audit_x` `test_semantic_gate_execution.py` | 91 | `ENT_AUDIT_X_GATE_MATRIX` is not set |
| `ent_audit_x` `test_audit_launchers_cross_platform.py` | 2 | Windows BAT, runner is Linux |
| `ent_audit_x` `l3/` real 85 runs and qualification wave | several | `ENT_AUDIT_RUN_L3_FREEZE`, `ENT_AUDIT_RUN_L3_FULL`, `ENT_AUDIT_RUN_PREQUAL` are not set; OD-ENT-01 |
| `state_x` R3-R2 | not counted | Redis is not provided |
| Any node needing Redis or RabbitMQ | not counted | no CI provision; nothing was added |

## Dispatch

After the workflow change is on `development`, once:

```bash
gh workflow run unit-tests.yml --ref development -f profile=w7_final_m3 -f qualification_sha=af686cd497310f2133eae49caac86428a2a77546
```

`igx_gov ci-run` does not accept this profile (DF-290).

## Estimated duration

Not measured; no earlier run covers this set. Estimate: 2 to 4 hours of wall clock, set by the slowest shard (`replay-freshness`, over 45 minutes locally, or `replay`); upper bound 6 hours by the job limit.

## What the run does not settle

- Row verdicts: an independent reviewer rules each row from the JUnit XML.
- Tests that resolve `origin/development` see the branch as it is at run time, not as it was at M3.
- The skipped nodes above, and any node whose assertion needs a live Redis, RabbitMQ or Kafka broker.
- The W8 rows (FRZ-01, 02, 09, 10, 13), FRZ-PRD-12 procedure rows that claim no stored result, and rows that cite the four OUT nodes beyond what OD-AF-107 says.
- ENTRY, admission, CLOSED.

## Findings

Recorded in [ARCH_FREEZE_DEFERRED_FINDINGS.md](../ARCH_FREEZE_DEFERRED_FINDINGS.md): DF-290, DF-291.
