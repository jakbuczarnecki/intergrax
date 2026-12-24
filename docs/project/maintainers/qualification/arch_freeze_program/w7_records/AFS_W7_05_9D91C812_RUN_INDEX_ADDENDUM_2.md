# AFS-W7-05: run index addendum 2, runs for named tests at the M3 candidate 9d91c8120c

- Date: 2026-12-24. Item: AFS-W7-05-P87.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Tree under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate). `HEAD` equal to it and `git status --porcelain` empty before and after each run.
- Base record: `AFS_W7_05_9D91C812_RUN_INDEX.md` (branch head `2767e73047`).

This addendum lists evidence only. It rates no row, sets no row status and decides no requirement. Row ids say which audit asked for the file.

## 1. Environment

- Windows 11 (`Windows-11-10.0.26300-SP0`), Python 3.12.11, uv 0.13.4, pytest 8.4.2; 9.9 GB free RAM before the runs.
- Sync before the runs (exit 0, `p87_sync.log.txt`): `uv sync --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset`. This is the workflow extras set (`unit-tests.yml` lines 481-483), a superset of the P70 lane set. `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, unchanged.
- No xdist; four runs one after another. No `-m` expression: the files carry `unit`, `integration` and `gate` markers, none carries `no_ci`, and nothing was deselected.

## 2. First attempt: no test ran

All four commands first ended with exit 4 at the test environment preflight: the parent of `--basetemp` (`.../_scratch/p87`) did not exist and is outside the repository. No test was collected. The directory was created and each command repeated once, unchanged. Logs of the refused attempt: `p87_*_attempt1.log.txt`.

## 3. Runs

| run | area | exit | collected | passed | failed | errors | skipped | deselected | JUnit | log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `unit_debug` | 0 | 6 | 6 | 0 | 0 | 0 | 0 | `p87_a_unit_debug.xml` | `p87_a_unit_debug.log.txt` |
| B | `unit_runtime` | 0 | 260 | 260 | 0 | 0 | 0 | 0 | `p87_b_unit_runtime.xml` | `p87_b_unit_runtime.log.txt` |
| C | `integration_runtime` | 0 | 5 | 5 | 0 | 0 | 0 | 0 | `p87_c_integration_runtime.xml` | `p87_c_integration_runtime.log.txt` |
| D | `unit_architecture` | 0 | 29 | 29 | 0 | 0 | 0 | 0 | `p87_d_unit_architecture.xml` | `p87_d_unit_architecture.log.txt` |

Commands (tree `9d91c8120c83b6de36e1d7f164f78e351ee97002`, environment of section 1):

Run A:

```text
uv run --no-sync python -m pytest tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p87_a --junitxml=.tmp/p70/p87/p87_a_unit_debug.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p87/unit_debug
```

Run B:

```text
uv run --no-sync python -m pytest tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py tests/unit/runtime/human/test_afs_w7_05_human_answer_surfaces.py tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py tests/unit/runtime/workspace/test_afs_w7_10_shadow_manager_key.py tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py tests/unit/runtime/sandbox/test_afs_w7_10_session_manager_key.py tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p87_b --junitxml=.tmp/p70/p87/p87_b_unit_runtime.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p87/unit_runtime
```

Run C:

```text
uv run --no-sync python -m pytest tests/integration/runtime/long_running/test_long_running_scheduler_j4.py tests/integration/runtime/test_declarative_policy_hitl_nexus_e2e.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p87_c --junitxml=.tmp/p70/p87/p87_c_integration_runtime.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p87/integration_runtime
```

Run D:

```text
uv run --no-sync python -m pytest tests/unit/architecture/test_rw_gates_production_only_bypass.py tests/unit/architecture/test_afs_w3_23_serving_classification.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p87_d --junitxml=.tmp/p70/p87/p87_d_unit_architecture.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p87/unit_architecture
```

## 4. Per file

All 16 files are present at the SHA.

| row | run | file | collected | passed | failed | skipped | deselected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FRZ-STA-04 | A | `tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py` | 6 | 6 | 0 | 0 | 0 |
| FRZ-HRN-01 | B | `tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py` | 2 | 2 | 0 | 0 | 0 |
| FRZ-HRN-01 | B | `tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py` | 78 | 78 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py` | 72 | 72 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_human_answer_surfaces.py` | 36 | 36 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py` | 49 | 49 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/workspace/test_afs_w7_10_shadow_manager_key.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py` | 5 | 5 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/sandbox/test_afs_w7_10_session_manager_key.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-SEC-06 | B | `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-SEC-06 | B | `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-HRN-01 | C | `tests/integration/runtime/long_running/test_long_running_scheduler_j4.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-HRN-01 | C | `tests/integration/runtime/test_declarative_policy_hitl_nexus_e2e.py` | 2 | 2 | 0 | 0 | 0 |
| FRZ-SEC-04 | D | `tests/unit/architecture/test_rw_gates_production_only_bypass.py` | 9 | 9 | 0 | 0 | 0 |
| FRZ-SEC-09 | D | `tests/unit/architecture/test_afs_w3_23_serving_classification.py` | 20 | 20 | 0 | 0 | 0 |

## 5. Named nodes

| row | node | outcome |
| --- | --- | --- |
| FRZ-SEC-04 | `test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` | passed |
| FRZ-SEC-09 | `test_no_strict_production_host_composes_an_artifact_store_without_retention` | passed |

## 6. Probe for FRZ-AUD-07: probe, not a repository test

- Script `p87_probe_apply_drift.py` (run from `.tmp/p70/p87/` so that the tree stayed clean; committed byte-identical as `p87_probe_apply_drift.py.txt`), output `p87_probe_apply_drift.log.txt`.
- Command: `PYTHONPATH=. uv run --no-sync python .tmp/p70/p87/p87_probe_apply_drift.py` on tree `9d91c8120c83b6de36e1d7f164f78e351ee97002`; exit 0.
- It calls the real `intergrax.platform.enterprise_audit.baseline.apply_drift` (lines 310-357). The baseline is built by `findings_to_baseline_rows` from one finding; the input is that finding unchanged and one finding absent from the baseline.
- Output: `PROBE-KNOWN: UNCHANGED`, `PROBE-ADDED: NEW`, as expected.

## 7. What this addendum does not show

- No row rating and no statement that any of these tests is sufficient for its row.
- One local Windows run per file; no Linux run, no CI run, no repeated run for stability.
- The probe covers only the NEW and UNCHANGED branches with the default check schema. It does not cover REGRESSED, RESOLVED, the case without a baseline, or any caller of `apply_drift`.
- The FRZ-SEC-05 root replay and the G-24 single-process run are not part of this item.

## 8. Files

In `AFS_W7_05_9D91C812_evidence/`; committed logs and JUnit have the worktree and home paths and the `hostname` attribute removed. Digests of committed copies are in `SHA256SUMS.txt`; originals are preserved in `D:/Projekty/intergrax/.tmp/proof/w7-rows/P87/`.

| original file | sha256 of the original |
| --- | --- |
| p87_a_unit_debug.log | `ad289a36927e33b5d8c16dc62f67f8bb3f959801fbe5f194ef20cff50d60355f` |
| p87_a_unit_debug.xml | `4d465a3178fb94ceea510bf86c4376584397177288deff521a696b9c1f7f1321` |
| p87_a_unit_debug_attempt1.log | `5f44063950b88bf27e4650f0b960fcf87f5ea8612fb7b6ff5abe99ea2b2e67e0` |
| p87_b_unit_runtime.log | `9e5694d1da24ecbb2c8ced4a6ed733cd92991cdc2f80dc4444e2f9ee8c525409` |
| p87_b_unit_runtime.xml | `38b05ba1895740c9cd87a9d9f37bdd2ecd61c60218174b72393bf1797b02bd46` |
| p87_b_unit_runtime_attempt1.log | `5f44063950b88bf27e4650f0b960fcf87f5ea8612fb7b6ff5abe99ea2b2e67e0` |
| p87_c_integration_runtime.log | `7fa12c1fe03748b39ea1faf58aa7e8091b089fc63680b19c18264627c1f304c2` |
| p87_c_integration_runtime.xml | `5e6e8c0e4826986681c2fc2ef00188420bc9ac38fcc7a3cbbd942db19ff3e96f` |
| p87_c_integration_runtime_attempt1.log | `33aa1f51837e3890b8f3cb3a4061b64b389818c3b78496fde3226747d9ef8d6e` |
| p87_d_unit_architecture.log | `d8ccd66eec60a6a7ae429935b815b17129cb89ed9f10500612890865f5cec066` |
| p87_d_unit_architecture.xml | `c35281b42679a339ea6ff3ce56e2df8fbd01cfc3c643a8fb606b21c1a78a2590` |
| p87_d_unit_architecture_attempt1.log | `5f44063950b88bf27e4650f0b960fcf87f5ea8612fb7b6ff5abe99ea2b2e67e0` |
| p87_probe_apply_drift.log | `96812024cc7665ea358df91d9fca48159c9c81cafdf08dfba534c8298afd2fcc` |
| p87_probe_apply_drift.py | `af33332e206aaa4aa88837a9a3b15eb99d2dd3e4c07d8601f795b48c6119d073` |
| p87_sync.log | `4f6fc44bc6452c7eedd31da886ed29e402ff249e8aa11e88709d6ecec9fdf5c4` |
