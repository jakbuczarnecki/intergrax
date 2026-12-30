# AFS-W6-13 predecessor suite runs at M3 (AFS-W6-13-P416, G9)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-13).

This is a run record by the evidence producer. It states no row verdict, changes no predecessor record and does not edit the closure table or the SHA ladder. A skipped, red or unfinished run below is not a PASS. An independent reviewer rules on the rows.

## Identity

- HEAD of every run except D2: `b720306faec576efe7364718e733586bd1ba93c3` (`development` at fetch time), tree `4057a61c565e386527215407278d07640b8f47a4`.
- M3: `af686cd497310f2133eae49caac86428a2a77546`, tree `ab4d80ba897605c28c0705997bbfeabf539a9310`. `git diff --stat af686cd4 HEAD -- . ':!docs'` is empty. The differences under `docs/` (24 files) are not empty; a test that reads documents reads the HEAD version.
- HEAD of run D2: `c38f8d011911c39147ee8cf83b84b0de9b93435d` (merge of `development` `101c63edca9ddd61a9be3e71baa0557df628ef4b` into this branch), tree `3f67ef9413ad8793a82fab921ecee448cc864054`. `git diff --stat af686cd4 HEAD -- . ':!docs'` is empty there too.
- Branch `afs-w6-13-evidence-g9`, worktree clean while the runs executed.

## Environment

- Local Windows, Python 3.12.11, uv 0.13.4, no Docker (daemon not running, not started), no xdist, one run at a time, 2026-12-29 (times UTC).
- Worktree root `D:/Projekty/intergrax/.claude/worktrees/agent-a8d0323e97f348176`; `LongPathsEnabled` is 0 on this machine.
- `INTERGRAX_POSTGRESQL_DSN` was not set and no DSN was supplied. A service listens on port 5432 of this machine; it was not used. No RabbitMQ or Redis listener.
- Every segment used one command prefix, `P`:

```
uv run --frozen --extra dev-ci --extra dev-unit-cert --extra dev --extra mcp --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra llm-anthropic --extra llm-mistral --extra llm-gemini --extra llm-cohere-native --extra parsing-web --group platform-proofs-vpi-dataset pytest
```

- Flags `F`: `-q -p no:randomly --tb=short -rfsE`. Each segment also had `--junitxml=.tmp/proof/w613-g9/seg-<x>.xml` and, except the single-node rerun and D2, `--basetemp=D:/Projekty/_wt/intergrax/_scratch/w613/<x>` (outside the checkout). D2 used `--basetemp=build/w613d2` (inside the checkout) and wrote `seg-d2.xml`.
- Wrapper: `IGX_PYTEST_ADMISSION_WAIT_S=1800 python scripts/hooks/igx_bounded.py run --name seg-<x> --limit <s> --dir .tmp/proof/w613-g9 -- <command>`.
- `igx_goal test-claim` / `test-record` were not used: the brief names no goal id.

## Segments

| Seg | Row | Paths (after `P`, before `F`) | Limit s | Start | End | Exit | Tests | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1 | `tests/unit/skills` | 1800 | 21:07:12 | 21:10:52 | 0 | 411 | 411 | 0 | 0 | 0 |
| B | 2 | `tests/unit/runtime/tools tests/unit/runtime/external_operations tests/unit/runtime/nexus/tools` | 1800 | 21:11:59 | 21:19:31 | 0 | 963 | 958 | 0 | 0 | 5 |
| C | 6 | three files of `tests/qualification/roadmap_replay_x`: `test_roadmap_replay_x_b6_r2_reconciliation.py`, `..._repin_window.py`, `..._scoped_path_net_zero.py` | 1800 | 21:20:50 | 21:22:27 | 0 | 26 | 26 | 0 | 0 | 0 |
| C2 | 6 | four more files of `tests/qualification/roadmap_replay_x` (see "Segment C2") | 1200 | 23:31:24Z (2026-12-29) | 23:51:25Z | 124 (timeout) | NOT COMPLETED (397 collected) | - | - | - | - |
| C3 | 6 | `test_roadmap_replay_x_row_head_freshness.py` alone (see "Segment C3") | 2700 | 23:57:08Z (2026-12-29) | 00:42:08Z (2026-12-30) | 124 (timeout) | NOT COMPLETED (16 collected) | - | - | - | - |
| C4 | 6 | two nodes of `test_roadmap_replay_x_row_head_freshness.py` (see "Segment C4") | 3600 | 00:45:20Z (2026-12-30) | 01:04:38Z | 0 | 2 | 2 | 0 | 0 | 0 |
| D | 7 | `tests/qualification/evol_x` | 1800 | 21:23:10 | 21:53:13 | 124 (timeout) | NOT COMPLETED | - | - | - | - |
| D2 | 7 | `tests/qualification/evol_x`, second run of segment D (2026-12-29) | 3000 | 22:33:08 | 23:00:24 | 0 | 292 | 292 | 0 | 0 | 0 |
| E | 9 | `tests/qualification/mcp_server_x` | 3000 | 21:53:59 | 22:00:40 | 0 | 183 | 183 | 0 | 0 | 0 |
| F | 10 | `tests/qualification/pdc_x` | 3000 | 22:01:27 | 22:12:41 | 1 | 1514 | 1510 | 4 | 0 | 0 |
| F-node | 10 | the single node below, default basetemp | 600 | 22:13:29 | 22:16:06 | 0 | 1 | 1 | 0 | 0 | 0 |
| G | 3 | `tests/qualification/dist_scale_x` | 2400 | 22:16:31 | 22:20:26 | 1 | 194 | 184 | 2 | 0 | 8 |

## JUnit files

Directory `AFS_W6_13_M3_SUITE_RUNS_G9_evidence/`, copied unchanged from `.tmp/proof/w613-g9/`. The first run of segment D has none.

| File | sha256 |
| --- | --- |
| `seg-a.xml` | `2466ee80921c7e4f2ef69ad3599d00994e2579468daa5775d186529c622a5f43` |
| `seg-b.xml` | `1bf9ace30670ede21997b64cbb9b7b5edcf36868c025f60276bb0b26aeab9df9` |
| `seg-c.xml` | `92a656d275bc84003681a5a4ddd69ef23ce7a12288b11c20a42d396c099ceacc` |
| `seg-c4.xml` | `43e7d9c3cbeb8e3e2059748ec86740c383b30e60e3765ece7d430fa49a2bbe63` |
| `seg-d2.xml` | `bb4739b431ab0ba4b808addd2bb3f7d6c4c53fa68004b63068de3496982829b0` |
| `seg-e.xml` | `382f1d5e6b33e2e3651a7adebf0fb2c7b8e8f8a738da99984efdef7dd1d3c4d2` |
| `seg-f.xml` | `fed18c98987d6805f061ccec97ee448e51739590b0f2e8adeee5522cba4734b6` |
| `seg-f-node.xml` | `18a22ffe5c2439dea4f8f5c4ff200afdb81ddcc3515206d3b83f24c7d7a57d0b` |
| `seg-g.xml` | `82132abbf3c30a8c053bc57b67865df99a2cbf8237b1df8f14f7eb8e7246e4f6` |

The hashes are of the files as written by the run. Line-ending conversion by Git can change the bytes of a checked-out copy.

## Segment B skips (5)

| Count | Reason |
| --- | --- |
| 4 | `Redis not available on localhost:6379` (`test_idempotency_ledger_schema_gate_compat_x_r2_r1_r1.py`, lines 259 and 274) |
| 1 | `EXECUTION ENGINE DEPENDENCY: tool_loop requires active execution budget binding (UE-8B)` (`test_declarative_hitl_tool_loop_grant_resolution.py:174`) |

## Segment C

All 26 nodes passed; no node reported missing history or network. The rest of `roadmap_replay_x` was not run here.

## Segment C2

Asked for by the coordinator after review: one bounded run of four more files of `roadmap_replay_x`. Result: NOT COMPLETED. The wrapper ended it at the 1200 s limit set for this run (exit 124, 1200.8 s). It is not a PASS, and it was not rerun.

Identity: branch `afs-w6-13-replay-addendum-g9`, HEAD `f17eaffc80bf66611419e31ca51b5e02d3d8b421`, tree `1ec4648da9c0789610f2d8686825d184e3cbfd48`. `git diff --name-only af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':!docs'` printed nothing.

Command: `P` + the four files below + `F --basetemp=build/w613c2` (inside the checkout) `--junitxml=.tmp/proof/w613-g9/seg-c2.xml`. Wrapper: `IGX_PYTEST_ADMISSION_WAIT_S=900`, `--name seg-c2 --limit 1200`.

No JUnit XML and no pytest summary exist, because the process was ended. The log holds 392 passing marks and no failure, error or skip mark. The per-file split below is derived, not reported by the run: a later `pytest --collect-only` of the same four files (397 tests; no test executed) gives the order, and the first 392 positions are matched to the 392 marks.

| File | Collected | Passing marks | No outcome |
| --- | --- | --- | --- |
| `test_ec03_prod_delta_disposition.py` | 357 | 357 | 0 |
| `test_roadmap_replay_x_closure_counter_integrity.py` | 8 | 8 | 0 |
| `test_roadmap_replay_x_mechanical_exit_gates.py` | 16 | 16 | 0 |
| `test_roadmap_replay_x_row_head_freshness.py` | 16 | 11 | 5 |

Nodes with no outcome, all in `test_roadmap_replay_x_row_head_freshness.py`:

- `test_real_ledger_without_the_rp6_rows_is_red_for_exactly_their_paths`
- `test_real_ledger_with_a_stale_rp6_head_is_red`
- `test_real_ledger_without_the_rp7_rows_is_red_for_exactly_their_paths`
- `test_real_ledger_with_a_stale_rp7_head_is_red`
- `test_real_ledger_without_the_settled_debt03_later_rows_is_stale_for_exactly_their_paths`

## Segment C3

Asked for by the coordinator after C2: one more run, of `test_roadmap_replay_x_row_head_freshness.py` alone (16 nodes), so that this file would have one complete result. Result: NOT COMPLETED. The wrapper ended it at the 2700 s limit set for this run (exit 124, 2700.7 s). It is not a PASS, and it was not retried.

Identity: same branch, HEAD `65ef431ad4c4eac7bfa0ae3bdf6c01be8802c438` (the C2 record commit, documentation only), tree `36da65ce44d0fc8491cd86db8b68d6e1f9abdb3a`; the non-docs diff against M3 is empty.

Command: `P` + that file + `F --basetemp=build/w613c3 --junitxml=.tmp/proof/w613-g9/seg-c3.xml`. Wrapper: `IGX_PYTEST_ADMISSION_WAIT_S=900`, `--name seg-c3 --limit 2700`.

No JUnit XML and no pytest summary exist, because the process was ended. The log holds 14 passing marks and no failure, error or skip mark. By collection order, these two nodes have no outcome:

- `test_real_ledger_with_a_stale_rp7_head_is_red`
- `test_real_ledger_without_the_settled_debt03_later_rows_is_stale_for_exactly_their_paths`

The file therefore has no complete result. The other three files of C2 (`test_ec03_prod_delta_disposition.py` 357, `test_roadmap_replay_x_closure_counter_integrity.py` 8, `test_roadmap_replay_x_mechanical_exit_gates.py` 16) have passing marks only from the incomplete C2 run, without a JUnit XML.

## Segment C4

Asked for by the coordinator after C3: one run of exactly the two nodes that had no outcome. Result: completed, 2 passed, 0 failed, 0 errors, 0 skipped (pytest time 1044.65 s, wrapper 1158.4 s), exit 0.

Identity: same branch, HEAD `083042f10dcee1871d29d0e815b499fb59d032cd` (documentation only on top of C2's head), tree `0b86db2355b25f8e46c8774e3f9ec46940fc4806`; the non-docs diff against M3 is empty.

Command: `P` + the two node ids + `-v -p no:randomly --tb=short -rfsE --durations=0 --basetemp=build/w613c4 --junitxml=.tmp/proof/w613-g9/seg-c4.xml` (`-v` instead of `-q`, so that the log would name a running node). Wrapper: `IGX_PYTEST_ADMISSION_WAIT_S=900`, `--name seg-c4 --limit 3600`.

| Node (in `test_roadmap_replay_x_row_head_freshness.py`) | Outcome | Call duration s |
| --- | --- | --- |
| `test_real_ledger_with_a_stale_rp7_head_is_red` | PASSED | 498.60 |
| `test_real_ledger_without_the_settled_debt03_later_rows_is_stale_for_exactly_their_paths` | PASSED | 543.99 |

This is not one complete run of the file: the other 14 nodes have passing marks only from the incomplete C3 run, without a JUnit XML.

## Segment D: first run not completed, second run complete

First run (D): the wrapper ended it at its 1800 s limit, which the producer chose; the brief allowed up to 3000 s. No JUnit and no summary exist. The log showed 271 passing marks and no failure mark at the time of the kill; that run is not a result.

Second run (D2), asked for by the coordinator after review, once, with a 3000 s limit: 292 passed, 0 failed, 0 errors, 0 skipped (pytest time 1608.90 s, wrapper 1635.7 s), exit 0.

## Segment F reds (4)

| Node | Message head |
| --- | --- |
| `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check` | `AssertionError: 46 PDC-touched product modules map to no check` |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check` | same |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped` | same |
| `tests/qualification/pdc_x/d2_repair/test_d2r_test_tree_syntax_gate.py::test_f_d2_09_the_gate_detects_an_indentation_error` | `ValueError: '...\_scratch\w613\f\...\test_broken.py' is not in the subpath of '...\agent-a8d0323e97f348176'` |

- The first three are the three impact-map nodes named by OD-AF-107 (class OUT until CLOSED). They are red here; OD-AF-107 states no PASS.
- The fourth is the producer's invocation error: `--basetemp` pointed outside the checkout. The node was run again alone with the default basetemp and passed (F-node). The first run of it stays recorded as red (DF-280).

## Segment G: what ran and what could not

The whole directory was selected. No Docker was used and no PostgreSQL or RabbitMQ was supplied.

Red (2), both consolidated batch nodes whose child run needs services:

| Node | Message head in the child run |
| --- | --- |
| `test_dist_scale_x_p4_qualification_batch.py::test_dist_scale_x_p4_consolidated_batch_passes` | child: 10 failed, each `QUALIFICATION BLOCKED: PostgreSQL handshake failed for DIST-SCALE-X P4` |
| `test_dist_scale_x_p6_qualification_batch.py::test_dist_scale_x_p6_consolidated_batch_passes` | `selection target failed: ...wl_07_soak_mixed_load.py (exit=1)`; child: `QUALIFICATION BLOCKED: WL-7 requires PostgreSQL (MB-1/MB-4 queue and WL-5); RabbitMQ broker (WL-6); no reduced workload is run` |

The 10 child nodes of the P4 batch, none qualified: `p4_physical_faults.py::test_p4_f_storage_pg_pause_surfaces_write_error`, `p4_physical_faults.py::test_p4_f_event_injected_append_outage_fail_closed`, `p4_physical_crash.py::test_p4_g_crash_boundary_durable_state[G-01]` to `[G-06]`, `p4_physical_restart.py::test_p4_h_sigkill_then_recovery_continuation`, `wl_05_persistence_heavy.py::test_wl05_persistence_heavy_baseline`. The child of the P6 batch is `wl_07_soak_mixed_load.py::test_p6_wl07_mixed_soak_stability`; any P6 selection target after it is NOT RUN.

Skipped (8):

| Count | Nodes | Reason |
| --- | --- | --- |
| 6 | `test_dist_scale_x_p2_l3_l4_qualification.py`: `test_p2_wl01_l4_document_store_scaling_envelope`, `test_p2_wl01_rabbit_m_two_os_worker_processes`, `test_p2_b02_broker_kv_pending_without_worker_negative`, `test_p2_wl02_hot_tenant_tenant_isolation_slice`, `test_p2_dim_c_backpressure_bounded_overload_step`, `test_p2_negative_idempotency_prevents_duplicate_tasks` | `PostgreSQL not reachable for DIST-SCALE-X P2 qual` |
| 1 | `test_dist_scale_x_p5_qualification_batch.py::test_dist_scale_x_p5_consolidated_batch_passes` | `NOT RUN, not a pass`: `p5_network_unavailable.py` (passed=0, skipped=2), `p5_j_evidence_contract.py` (passed=1, skipped=5), `p5_resource_exhaustion.py` (passed=0, skipped=1) |
| 1 | `test_dist_scale_x_review_defects.py::test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run` | `NOT RUN, not a pass: no cited commit is in the local Git history or every entry is stale` |

## Existing evidence for row 8 (not a run of this record)

Nightly run [52499075405](https://github.com/jakbuczarnecki/intergrax/actions/runs/52499075405) (`Enterprise audit nightly (ENT-AUDIT-X)`, event `schedule`), checked with `gh run view`: head `af686cd497310f2133eae49caac86428a2a77546`, conclusion `success`, job `ent-audit-nightly` (162416034425). In its log: `uv run pytest tests/qualification/ent_audit_x -q` reports 433 passed, 189 skipped; the FULL audit reports `Status: PASS`, checks executed/skipped/planned 91/0/91, checks failed 0, Git SHA `af686cd4`. The 189 skips are not PASS. The HIST-85 record (waiver R-W6-08) is outside this run.

## New findings

DF-280, in `ARCH_FREEZE_DEFERRED_FINDINGS.md`.
