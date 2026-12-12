# ECS-S5-19 (WB05) - EXE record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-19, WB05).

## Identification

| Item | Value |
|---|---|
| DES commit (preregistration, pushed before the run) | `40e3ec1fb2ca3f469cc61402a2768ce87b5f4fb7` |
| `PREREGISTRATION.md` sha256 | `d40fd1159a8c4dae10c8ec7f854b463ea0281186d8c319862880b1ada1290fcd` (`sha256sum -c PREREGISTRATION.sha256`: OK immediately before the probes) |
| `origin/development` at run time | `f66ec6449a1836cddb7ae511358fc432e1653b55` |
| Run revision (HEAD of the run worktree: merge of `origin/development` into the DES commit) | `8151506f650e3488a08d9a7ffbac46564ed23b4e` |
| Product delta between `origin/development` and the run revision | none outside this record directory (the merge brought in `ECS-S1-03`, `ECS-S5-40` records and `tests/qualification/enterprise_campaign/s1_03`) |
| Host | Windows 11, Python 3.12.11, pytest 8.4.2, no `-n`, one pytest process |
| Run date | 2026-12-10 |

The DES commit predates the run: it was pushed to `origin` (branch `worktree-agent-ac4db4da447a5eaa9`) before any probe ran.

## Runs

| Id | Command | Exit | Result |
|---|---|---|---|
| S-A2009 | `git grep -n "integrations\._shared" -- agents applications` | 0 | 85 lines; 0 outside a `tests` path (`run/S-A2009.out`) |
| S-A3011 | `git grep -n "hasattr" -- intergrax/rag` | 1 | no output |
| S-A7021 | `git grep -nE "^\s*(from\|import)\s+(agents\|applications)(\.\|\s\|$)" -- intergrax` | 1 | no output |
| S-A4007 | `git grep -n "import_module" -- intergrax/applications/_shared` | 0 | 7 lines (inventory) |
| P-T attempt 1 | preregistered pytest command | 4 | invalid: no test ran (see Deviation) |
| P-T attempt 2 | preregistered pytest command without `-p no:cacheprovider` | 0 | 92 passed in 217.47 s |

Per-file counts of attempt 2 (all PASSED, none failed, errored or skipped): `test_bnd03_tier0_upward_edges_gate` 7, `test_bnd03b_product_manifest_registry_gate` 2, `test_rw_bnd05_provider_switch_gate` 8, `test_ebh_3_dependency_ownership_gate` 15, `test_g01_import_loader_prefix_check` 8, `test_context_tier0_import_boundary` 1, `test_ebh_5_rpl_g_regression_gates` 5, `test_a4007_caller_import_refusal` 13, `test_a4007_certification_import_refusal` 3, `test_a4007_load_agent_class_refusal` 5, `test_a4007_import_policy_derivation` 5, `test_agent_certification_gate` 7, `test_a4007_migration_gate_allowlist` 3, `test_ecs_s0_03_a4007_import_guard` 5.

## Deviation from the preregistration (recorded, not edited into it)

The preregistered pytest command contains `-p no:cacheprovider`. In this repository `pyproject.toml` sets `cache_dir`, so the flag makes pytest stop with `ERROR: Unknown config option: cache_dir` and exit 4 after collecting 92 items, with no test run (`run/attempt1_invalid/P-T.out`). The runner also passed the `-v --tb=short` flags twice in that attempt (a runner defect: the flags were parsed out of the preregistered block together with the paths). Attempt 1 is not evidence for any finding. Attempt 2 uses the same 14 test files, the same order and `-v --tb=short`, and drops only `-p no:cacheprovider`. The oracles are unchanged and do not depend on the dropped flag.

## Files

`run/runner.py.txt` (the script that ran the probes), `run/static.json`, `run/S-*.out`, `run/attempt1_invalid/P-T.out`, `run/attempt2/P-T.out`, `run/attempt2/pytest.json`. Digests: `EVD_MANIFEST.json`.
