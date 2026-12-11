# ECS-S5-34: independent review of DIST-SCALE-X

**Verdict: NOT ACCEPTED** (in the terms of the auditor checklist section 8: **AUDIT FAIL**).

This review changes no product code, test, requirement or qualification status. It grants neither parent `CLOSED` nor `INDEPENDENTLY ACCEPTED`.

## Identity and scope

| Field | Value |
| --- | --- |
| Reviewer | AI review session, Claude Sonnet 5.5 (`claude-sonnet-5-5`), session id `23120213-316b-4f44-9620-7ec85f6e6f38` (host session `local_0df92334-d76e-436d-9ff1-d0464bb644df`) |
| Date | 2026-12-11 |
| Reviewed revision | `889c64e6e51f48f4c2c48d5eea7b5c506b8df691` |
| Specification | `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Procedure | `DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md`, `DIST_SCALE_X_L9_AUDITOR_CHECKLIST.md`; context `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` |
| Stated limitation | WL-7 soak was 1 h. The **4 h (14400 s) soak is NOT PROVEN**. This review does not claim otherwise. |

Short paths below: `Q/` = `docs/project/maintainers/qualification/`, `T/` = `tests/qualification/dist_scale_x/`.

## Limits of independence

- The reviewer did not implement or run the DIST-SCALE-X program. It was started by a coordinating session of the same Operator, on the same machine, with the same tooling family that implementation sessions use. It is an AI review, not an external human auditor.
- The evidence bundle `.tmp/proof/dist-scale-x/` was read from the main checkout on that machine (read-only). It is not on GitHub and is not tamper-evident. A reviewer with GitHub access only cannot reproduce the manifest findings (F1, F6).
- No physical rerun: no Docker, qualification PostgreSQL (port 5434) and RabbitMQ (port 5672) were down. P0-P3 physical results were not re-audited beyond SHA, file and manifest checks.

## Findings

### Blocking

**F1. Cited evidence fails the program's own manifest validator.** `load_and_validate_manifest_file` (`T/evidence_manifest.py:289`, checks at `:265-276`) was run on all local manifests. It rejects 11 of 11 P6 manifests, 8 of 8 P4 manifests and 1 P1 manifest.

- Soak `wl07-soak-c8e86ebef60e` (exit matrix row 11) and `wl07-soak-41ad330f8ef2`: record `environment_definition` does not match the manifest. Cause: `p6_record` returns `p5_record` (`T/_p6_support.py:56-57`), which hardcodes the P5 environment (`T/_p5_support.py:64`), while the manifest declares P6 (`T/_p6_support.py:48`).
- P6 chaos N-01, N-02, N-03, N-05: environment and topology mismatch. The topology cause is `; chaos_seed=...` appended to the manifest only (`T/_p6_support.py:42`).
- All `wl05-p4-*` manifests, including those at `f0c49fd3c`: `topology_description` mismatch.

Checklist section 8: contradiction between matrix and manifest gives AUDIT FAIL. The parent evidence rows "11 PASS (SCOPED)" (`Q/DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md:29`) and "13 zero invariant violations PASS (manifests)" (`:31`) rest on manifests that do not validate. No reviewed harness path computes `correctness_violations` for the soak, so row 13 is not demonstrated for it.

**F2. The WL-7 harness does not run the locked WL-7 workload.** `T/wl_07_soak_mixed_load.py:58-80` is one sequential loop that calls only `execute_p4_persistence_op` for one tenant (`:65`) with a 50 ms sleep (`:80`).

- The locked profile (`Q/DIST_SCALE_X_P6_ENVELOPE_RECORD.md`, WL-7 profile; `Q/DIST_SCALE_X_WORKLOAD_WL1_WL7_SPECS.md:150-168`) requires 2 workers, 3 tenants, a WL-1/3/4/5/6 mix with 5% fault in WL-6, full MB-1..MB-5 backends and governance negatives. None of the mix, multiple workers, multiple tenants, RabbitMQ, HTTP or hot key is exercised. `WL7_WORKERS` is only printed into the topology string (`:87-90`).
- `fault_description="mixed WL-1/3/4/5/6 weights — PG write slice"` (`:111`) is not true of the code.
- Queue depth is never sampled (`max_queue_depth` is null), although the topology states `queue_sample_s=60`.
- The 1 h amendment changes the duration only. It does not authorize this reduction.

Matrix row 11 reads "mixed load 3600 s" (`Q/DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md:29`, `Q/DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:83`). What the code and manifest support is: 3600 s of single-tenant, single-thread PostgreSQL checkpoint writes with 0 reported errors. This is independent of the 4 h limitation.

**F3. The soak monitoring signals are not credible.**

- RSS: `_rss_bytes` returns -1.0 when `psutil` is unavailable (`T/wl_07_soak_mixed_load.py:34-40`) and the slope then stays 0.0 (`:84`). `psutil` is not declared in `pyproject.toml` and is absent from the default environment here. The manifest value `rss_slope_per_sample=0.0` therefore most likely means "not measured" (inference).
- p95: one latency sample every 900 s (`:76`, `T/_p6_support.py:29`) gives 4 samples in 3600 s; the reported p95 = 493.65 ms (`:86`) is the third of four.
- `write_count=9386` includes about 10% operations that write nothing: every tenth operation is a read that returns `read_skip` without a task id (`T/p4_persistence_op.py:72`, `:88`).
- The manifest is written with disposition PASS (`T/_p5_support.py:70`) before `assert errors == 0` (`:91` write, `:115` assert), so a failing run would leave a PASS manifest.

**F4. A file cited as evidence is missing at the audit SHA.** At the handoff `AUDIT_BASELINE_SHA` `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327` (`Q/DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md:6`), `DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md` does not exist, although the handoff cites it (`:12`, `:25`). The parent evidence names a different `AUDIT_BASELINE_SHA`, `6f4193fa9a06204b32fab76a9774511ef0a6ad72` (`Q/DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md:8`), at which the amendment, deferral, reconciliation and handoff records are all absent. Checklist section 8: missing file at the cited SHA gives AUDIT FAIL.

**F5. Matrix rows 7 and 8 cite a run without an evidence manifest.** `p4-a-20261027-094853` (`Q/DIST_SCALE_X_F_EVIDENCE.md:8`, `Q/DIST_SCALE_X_G_EVIDENCE.md:8,23`, `Q/DIST_SCALE_X_H_EVIDENCE.md:8`, `Q/DIST_SCALE_X_P4_PHYSICAL_PROVENANCE.md:25-27`) and `p4-a-20261027-091225` (`:32`) contain only `run.log`. There is no F02 manifest for the G/H crash evidence.

### Non-blocking

| Id | Defect | Location |
| --- | --- | --- |
| F6 | The evidence bundle exists only locally; GitHub verification at the audit SHA, as the handoff requires, cannot check manifests | `Q/DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md:19` |
| F7 | PG pause test writes the manifest before the recovery assertion; `duration_seconds=30.0` is hardcoded; the cited local manifest `p5-i-pg-4505025d49b1` shows 0 successful and 5 failed writes of 30 intended (thread join at 60 s) | `T/p5_network_unavailable.py:63,69,77,89,97` |
| F8 | RabbitMQ outage test runs no workload during the outage; "bounded errors and recovery" under load is not shown | `T/p5_network_unavailable.py:100-120` |
| F9 | Dimension J reuse test asserts only a SHA length and a non-empty anchor; the gap test exercises a qualification helper, not product code | `T/p5_j_evidence_contract.py:29,34-41` |
| F10 | Resource exhaustion is one in-process double acquire with a limit of 1 | `T/p5_resource_exhaustion.py:48` |
| F11 | Batch tests assert only exit code 0, so fully skipped targets count as passed (P5 batch: 1 passed while 3 of its targets skip). P5/P6 batches are marked `gate`; P6 fails without PostgreSQL | `T/test_dist_scale_x_p5_qualification_batch.py:29`, `T/test_dist_scale_x_p6_qualification_batch.py:13,29` |
| F12 | Chaos matrix delegates to existing tests and hardcodes `duration_seconds=1.0` | `T/p6_chaos_matrix.py` |
| F13 | Stale statements: capacity envelope says 120 s harness and 4 h pending, no 1 h point; failure envelope ties exit 11 to a 14400 s run; checklist rows 11/16 still say BLOCKED while the parent says PASS (SCOPED) | `Q/DIST_SCALE_X_CAPACITY_ENVELOPE.md:26`, `Q/DIST_SCALE_X_FAILURE_ENVELOPE.md:32`, `Q/DIST_SCALE_X_L9_AUDITOR_CHECKLIST.md:54,59` |
| F14 | Pins that are not exact SHAs | `Q/DIST_SCALE_X_P6_PHYSICAL_PROVENANCE.md:13`, `Q/DIST_SCALE_X_CAPACITY_ENVELOPE.md:7` |
| F15 | Manifest path `wl02-p3-3c61beaf2929` (code SHA `5bc896e27`) is given under a section whose table lists `wl02-p3-1a787bdee1a0` | `Q/DIST_SCALE_X_K_EVIDENCE.md:21,23` |

## Currency of the evidence

All checked pins are ancestors of the reviewed revision (`git merge-base --is-ancestor`): `1786a7fc`, `6f4193fa`, `ddb18890`, `9ac74ca3`, `9a062322`, `df485a96`, `ee5a8371`, `e6020efc3`, `8656fb7d8`, `f0c49fd3`, `5c0e5bf7`.

Ancestry is not equivalence. `git diff --shortstat 9a062322 889c64e6e -- intergrax` shows 978 files, +91007/-36793, including 36 files under persistence, long-running, execution budget, events, document store and background paths. `git diff 9ac74ca3 889c64e6e -- tests/qualification/dist_scale_x` shows 7 files. **No physical workload was repeated at the reviewed revision.** The evidence is bound to its own execution SHAs, not to `889c64e6e`.

## Commands and results (at `889c64e6e`)

Foreground, targeted files, `uv run pytest <files> -q`:

| Files | Result |
| --- | --- |
| `T/test_dist_scale_x_l1_catalog_integrity.py`, `T/test_dist_scale_x_l2_evidence_contract_gates.py` | 28 passed |
| `T/test_dist_scale_x_p1_qualification_batch.py`, `T/test_p4_wl5_gate_phase_seq.py` | 2 passed |
| `T/p5_j_evidence_contract.py`, `T/p5_resource_exhaustion.py`, `T/p5_network_unavailable.py` (`-rs`) | 6 passed, 3 skipped (PostgreSQL not reachable) |
| `T/test_dist_scale_x_p5_qualification_batch.py` | 1 passed (see F11) |
| `T/test_dist_scale_x_p6_qualification_batch.py` (`-rs`) | 1 failed: WL-7 target `QUALIFICATION BLOCKED: PostgreSQL handshake failed`; 4 chaos targets skipped. Environment, not counted as a product defect |
| `tests/unit/contracts/test_dependency_concurrency_admission_contract.py`, `tests/unit/runtime/resilience/test_local_dependency_concurrency_admission.py`, `tests/unit/applications/shared/test_strict_host_dependency_concurrency_admission.py`, `tests/unit/runtime/events/test_document_backed_runtime_event_store_distributed.py`, `tests/unit/runtime/long_running/test_postgresql_task_checkpoint_store_contract.py` (`-rs`) | 50 passed, 7 skipped (PostgreSQL qualification infrastructure unavailable) |

Other checks: catalog integrity digest at the reviewed revision is `118155c03887d12d04184526018bf8020f7a124ceb513b39ec2c025e0c826268`, equal to the manifests; all other cited run ids exist locally.

**NOT RUN:** every physical PostgreSQL, RabbitMQ and Docker workload (P2-P6 physical paths, crash, network and chaos), the 1 h soak, the 4 h soak.

## What would change the verdict

1. Manifests that pass the validator (F1) and a PASS manifest only after the assertions (F3, F7).
2. A WL-7 run that implements the locked profile with measured RSS, enough latency samples and queue depth, or an Operator decision that narrows the WL-7 requirement and a matrix row 11 worded to match (F2, F3).
3. One exact audit baseline that contains every cited record (F4) and manifests for matrix rows 7 and 8 (F5), available to a reviewer.
4. Execution at, or a justified equivalence to, the joint qualification revision of ECS-S6-01.

The 4 h soak stays **NOT PROVEN** in every case until it is run.

## Effect on ECS-S5-34

This file supplies the independent, exact-revision review of DIST-SCALE-X that blocker B4 in `EVIDENCE_CURRENCY_RECORD.md` asked for. The outcome is negative, so it is not independent acceptance evidence. Dispositions of `EQOA-A2-001` and `EQOA-A2-002` belong to the Operator and the campaign; this review does not set them.
