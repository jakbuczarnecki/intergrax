# AFS-W7-05 - results of the one final certification run at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Item: AFS-W7-05-P428. This record collects and reports facts. It rules no row and states no row verdict. The red overall conclusion of the run is not a verdict; row rulings belong to an independent reviewer who reads the JUnit XML node by node. Nothing was rerun.

## Run

| Field | Value |
|---|---|
| Run | GitHub Actions 52758776104, `jakbuczarnecki/intergrax`, `unit-tests.yml`, profile `w7_final_m3`, `workflow_dispatch` |
| Authority | [OD-AF-109](../operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md) point 7 and OD-AF-110 |
| Dispatch ref and head | `afs-w7-final-cert-profile`, `b0021e2d58961c157526b075bfadb3889dab6066` (PR 2407, not merged) |
| Tested tree | `qualification_sha=af686cd497310f2133eae49caac86428a2a77546` (M3) |
| Created / completed | 2026-12-30T13:21:54Z / 13:41:57Z |
| Conclusion | failure (`qual-prod` failure; `ent-audit`, `replay-freshness`, `replay`, `qual-other`, `rest` success) |

## Checkout and exit codes (job logs)

All six shard jobs logged `HEAD is now at af686cd497` for the tested tree and passed the step `Verify HEAD equals qualification SHA`. A second checkout of the workflow ref (`b0021e2`) supplied the file list only. The 42 suite exit lines in the logs and the `exit-codes.txt` artifacts give exit 1 for `compat_x`, `pdc_x` and `prod_q` (shard `qual-prod`) and exit 0 for the other 39 suite processes.

| Shard | Job id | Conclusion | Job start - end (UTC) | Duration |
|---|---|---|---|---|
| `replay-freshness` | 163293901249 | success | 13:21:59 - 13:25:10 | 3 m 11 s |
| `qual-prod` | 163293901775 | failure | 13:21:59 - 13:41:56 | 19 m 57 s |
| `rest` | 163293901778 | success | 13:21:59 - 13:25:35 | 3 m 36 s |
| `ent-audit` | 163293901851 | success | 13:21:59 - 13:32:54 | 10 m 55 s |
| `replay` | 163293901886 | success | 13:21:59 - 13:23:19 | 1 m 20 s |
| `qual-other` | 163293901935 | success | 13:21:59 - 13:39:41 | 17 m 42 s |

## Totals (JUnit XML)

Counts are per test case element; `time s` in this table is the sum of test case times.

| Shard | Files | tests | passed | failed | errors | skipped | time s |
|---|---|---|---|---|---|---|---|
| `ent-audit` | 96 | 214 | 116 | 0 | 0 | 98 | 594.3 |
| `replay-freshness` | 1 | 16 | 16 | 0 | 0 | 0 | 133.2 |
| `replay` | 3 | 381 | 381 | 0 | 0 | 0 | 13.0 |
| `qual-prod` | 73 | 901 | 896 | 5 | 0 | 0 | 1109.7 |
| `qual-other` | 93 | 1825 | 1810 | 0 | 0 | 15 | 868.0 |
| `rest` | 74 | 775 | 763 | 0 | 0 | 12 | 64.8 |
| Total | 340 | 4112 | 3982 | 5 | 0 | 125 | 2783.1 |

Per-file figures and skip reasons: [digest](AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json).

## Per suite (JUnit `testsuite` attributes)

| Shard | Suite | exit | tests | passed | failed | errors | skipped | time s |
|---|---|---|---|---|---|---|---|---|
| `ent-audit` | `tests/qualification/ent_audit_x` | 0 | 214 | 116 | 0 | 0 | 98 | 595.8 |
| `replay-freshness` | `tests/qualification/roadmap_replay_x` | 0 | 16 | 16 | 0 | 0 | 0 | 134.0 |
| `replay` | `tests/qualification/roadmap_replay_x` | 0 | 381 | 381 | 0 | 0 | 0 | 13.8 |
| `qual-prod` | `tests/qualification/compat_x` | 1 | 333 | 332 | 1 | 0 | 0 | 978.5 |
| `qual-prod` | `tests/qualification/pdc_x` | 1 | 72 | 69 | 3 | 0 | 0 | 10.3 |
| `qual-prod` | `tests/qualification/prod_q` | 1 | 496 | 495 | 1 | 0 | 0 | 142.2 |
| `qual-other` | `tests/qualification/bg_01` | 0 | 22 | 22 | 0 | 0 | 0 | 5.3 |
| `qual-other` | `tests/qualification/ce_01` | 0 | 20 | 20 | 0 | 0 | 0 | 83.0 |
| `qual-other` | `tests/qualification/ce_02` | 0 | 21 | 21 | 0 | 0 | 0 | 9.5 |
| `qual-other` | `tests/qualification/config_x` | 0 | 181 | 181 | 0 | 0 | 0 | 134.9 |
| `qual-other` | `tests/qualification/control_planes` | 0 | 79 | 79 | 0 | 0 | 0 | 44.4 |
| `qual-other` | `tests/qualification/ebh_6` | 0 | 270 | 270 | 0 | 0 | 0 | 49.5 |
| `qual-other` | `tests/qualification/ebh_7` | 0 | 67 | 58 | 0 | 0 | 9 | 70.7 |
| `qual-other` | `tests/qualification/enterprise_campaign` | 0 | 77 | 77 | 0 | 0 | 0 | 1.2 |
| `qual-other` | `tests/qualification/governance` | 0 | 47 | 47 | 0 | 0 | 0 | 15.3 |
| `qual-other` | `tests/qualification/harness_02` | 0 | 18 | 18 | 0 | 0 | 0 | 1.9 |
| `qual-other` | `tests/qualification/host_01` | 0 | 20 | 20 | 0 | 0 | 0 | 6.9 |
| `qual-other` | `tests/qualification/inspect_01` | 0 | 97 | 97 | 0 | 0 | 0 | 1.1 |
| `qual-other` | `tests/qualification/memory_behavior` | 0 | 5 | 5 | 0 | 0 | 0 | 2.2 |
| `qual-other` | `tests/qualification/plug_03` | 0 | 18 | 18 | 0 | 0 | 0 | 24.5 |
| `qual-other` | `tests/qualification/plug_04` | 0 | 4 | 4 | 0 | 0 | 0 | 5.6 |
| `qual-other` | `tests/qualification/qual_x` | 0 | 98 | 98 | 0 | 0 | 0 | 280.7 |
| `qual-other` | `tests/qualification/sched_01` | 0 | 2 | 2 | 0 | 0 | 0 | 0.4 |
| `qual-other` | `tests/qualification/session_01` | 0 | 26 | 26 | 0 | 0 | 0 | 18.1 |
| `qual-other` | `tests/qualification/state_x` | 0 | 753 | 747 | 0 | 0 | 6 | 181.7 |
| `rest` | `applications/local_workspace_application` | 0 | 20 | 20 | 0 | 0 | 0 | 9.2 |
| `rest` | `tests/integration/agent_distribution` | 0 | 11 | 11 | 0 | 0 | 0 | 6.0 |
| `rest` | `tests/integration/eval` | 0 | 2 | 2 | 0 | 0 | 0 | 4.2 |
| `rest` | `tests/integration/rag` | 0 | 7 | 6 | 0 | 0 | 1 | 1.5 |
| `rest` | `tests/integration/runtime` | 0 | 14 | 3 | 0 | 0 | 11 | 0.7 |
| `rest` | `tests/unit/agent_distribution` | 0 | 14 | 14 | 0 | 0 | 0 | 0.3 |
| `rest` | `tests/unit/agents` | 0 | 4 | 4 | 0 | 0 | 0 | 0.1 |
| `rest` | `tests/unit/applications` | 0 | 132 | 132 | 0 | 0 | 0 | 33.9 |
| `rest` | `tests/unit/architecture` | 0 | 4 | 4 | 0 | 0 | 0 | 0.5 |
| `rest` | `tests/unit/core` | 0 | 105 | 105 | 0 | 0 | 0 | 4.5 |
| `rest` | `tests/unit/eval` | 0 | 3 | 3 | 0 | 0 | 0 | 3.2 |
| `rest` | `tests/unit/hosting` | 0 | 10 | 10 | 0 | 0 | 0 | 1.3 |
| `rest` | `tests/unit/integrations` | 0 | 26 | 26 | 0 | 0 | 0 | 1.6 |
| `rest` | `tests/unit/queueing` | 0 | 208 | 208 | 0 | 0 | 0 | 6.9 |
| `rest` | `tests/unit/rag` | 0 | 13 | 13 | 0 | 0 | 0 | 3.3 |
| `rest` | `tests/unit/runtime` | 0 | 177 | 177 | 0 | 0 | 0 | 13.6 |
| `rest` | `tests/unit/tools` | 0 | 25 | 25 | 0 | 0 | 0 | 7.3 |

## Failed nodes

Five failed test cases, no errors. Four are the OD-AF-107 nodes; one is not.

| Node | Message (short) | OD-AF-107 |
|---|---|---|
| `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check` | `46 PDC-touched product modules map to no check` | yes |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check` | `46 PDC-touched product modules map to no check` | yes |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped` | `46 PDC-touched product modules map to no check` | yes |
| `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` | `assert True is False`: the probe reports `applicable=True`, `fstype='ext4'` on the Linux runner | yes |
| `tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py::test_ec04_fixture_matches_ec03_exact_accepted_membership` | line 52: accepted `added_paths` differ from the EC-03 set plus the ECS-S2-01 later membership | **no** |

In the fifth node the accepted fixture side holds six paths that the expected side does not: `intergrax/applications/_shared/host_tenant_refusal.py`, `intergrax/tools/providers/rag/run_tenant.py` and `intergrax/tools/providers/{database,document,graph,records}/handlers.py`. It is outside OD-AF-107 and is recorded as DF-292. The cause was not analysed here.

## File coverage

- The six `files.txt` artifacts list 340 distinct files. All 340 have results in the XML; no listed file is without results and no result belongs to an unlisted file.
- One file has every test skipped: `tests/integration/rag/vectorstore/test_chroma_live_qualification.py`.

## Skip classes

| Class | Shard | Nodes |
|---|---|---|
| `ENT_AUDIT_X_GATE_MATRIX` not set (full manifest gate matrix) | `ent-audit` | 91 |
| Network namespace qualification needs root or `CAP_NET_ADMIN` | `rest` | 11 |
| Redis unavailable (`localhost:6379` refused), R3-R2 | `qual-other` | 5 |
| Long L3 or pre-qualification runs not enabled (`ENT_AUDIT_RUN_L3_FREEZE` 2, `ENT_AUDIT_RUN_L3_FULL` 1, `ENT_AUDIT_RUN_PREQUAL` 1) | `ent-audit` | 4 |
| `proof requires tmp_path` (2 of them: run in dedicated fixture test) | `qual-other` | 6 |
| async/governed_execution proofs run in the `tenant_platform_e2e` module | `qual-other` | 2 |
| Windows BAT launchers | `ent-audit` | 2 |
| Local artefact absent in a clean checkout (gitignored proof staging 1, baseline worktree 1) | `qual-other` | 2 |
| Production FREEZE requires OD-ENT-01 | `ent-audit` | 1 |
| `INTERGRAX_RUN_CHROMA_LIVE` not set | `rest` | 1 |
| Total | | 125 |

## The `roadmap_replay_x` files (W6-13 row 6 input)

All four files have a completed result with JUnit XML; both shard suite exit codes are 0.

| File (`tests/qualification/roadmap_replay_x/`) | Shard | collected | passed | failed | skipped | case time s |
|---|---|---|---|---|---|---|
| `test_ec03_prod_delta_disposition.py` | `replay` | 357 | 357 | 0 | 0 | 8.0 |
| `test_roadmap_replay_x_closure_counter_integrity.py` | `replay` | 8 | 8 | 0 | 0 | 4.4 |
| `test_roadmap_replay_x_mechanical_exit_gates.py` | `replay` | 16 | 16 | 0 | 0 | 0.6 |
| `test_roadmap_replay_x_row_head_freshness.py` | `replay-freshness` | 16 | 16 | 0 | 0 | 133.2 |
| Total | | 397 | 397 | 0 | 0 | 146.2 |

The freshness pytest session reported `16 passed in 133.37s`; seven of its nodes took 17 to 20 s each, the rest under 0.1 s.

## Why the run took 20 minutes (estimate: 2 to 4 hours)

- The run plan (on the PR 2407 branch) states that the duration was not measured and the figure was an estimate.
- The six shards ran in parallel, so the wall clock follows the longest job: `qual-prod`, 19 m 57 s, of which `compat_x` took 978.5 s.
- The sum of all test case times is 2783.1 s (about 46 minutes).
- The plan expected `replay-freshness` to be slow from a local figure of over 45 minutes; on the runner its tests took 133 s and the job 3 m 11 s. The run data does not show why the local and runner figures differ.
- 125 of 4112 cases (3 %) were skipped; 91 of them are the unset gate matrix and 4 are the long L3 and pre-qualification runs.
- The slowest single case took 66.9 s (`ent_audit_x/acceptance/test_ent_a_ent_a_evol_01.py`).

## Evidence and limits

- The raw JUnit XML (42 files, 804753 bytes) is above the commit limit of this item (about 300 KB) and is not committed. It is held in the six run artifacts `w7-final-m3-<shard>-af686cd497310f2133eae49caac86428a2a77546` (retention 90 days per the run plan). The digest records the size and SHA-256 of each XML file.
- Re-download: `gh run download 52758776104 -R jakbuczarnecki/intergrax`.
- Skipped nodes give no evidence for what they assert. Nodes that need a live Redis, RabbitMQ or Kafka broker are not proven by this run.
- Tests that resolve `origin/development` saw the branch as it was at run time.
- The run does not settle row verdicts, the W8 rows, ENTRY, admission or CLOSED.

## DF-292 repair: local result at a docs-only successor of M3 (2026-12-30, AFS-W7-05-P429)

The sections above are unchanged: M3 (`af686cd497310f2133eae49caac86428a2a77546`) stays red for the fifth node. This result is from a docs-only successor of M3, not from M3 itself. The ruling on it is left to an independent reviewer.

- Change: docs only. Six paths are appended to `later_membership` of [the ECS-S2-01 exact delta](../../enterprise_campaign/ECS-S2-01/COMPAT_EXACT_DELTA.json) (five under OD-AF-90, one under OD-AF-93); no product, test or fixture change. No hash or fingerprint pin of that file was found in `tests/`, `scripts/` or `governance/`.
- Tested commit: `2da23656032064f16f600be374e2001ca60cdb50` (local, before this section was added).
- Non-docs tree: `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` on that commit printed nothing (empty output), so its non-docs tree equals M3.
- Command: `uv run pytest tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py -q`, run once, locally on Windows, no xdist.
- Result: 12 passed, 0 failed, 0 skipped, 85.48 s.
