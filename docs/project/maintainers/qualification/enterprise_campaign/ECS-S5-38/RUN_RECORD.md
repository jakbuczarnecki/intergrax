# ECS-S5-38 run record (V-RUN: commands, exit codes, digests)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-38. Companion to `CLASSIFICATION.md`.

Revision: `ad1e0d8722fc0c0c035181b1a036f4de0a97f272` (`origin/development`), clean worktree, Windows, `UV_LINK_MODE=copy`. Logs are kept outside Git (`.tmp/proof/ecs-s5-38/`); sha256 below is the first 16 hex characters of the digest of the saved log. Each run: `uv run <ENV> python -m pytest <files> -q --tb=line`, one process at a time, no `-n`. No goal was open for this session, so `igx_goal test-claim` and `test-record` were not used.

`A` = `--extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --group platform-proofs-vpi-dataset` (the `gate-tests` sync set). `B` = `A` plus `--extra dev-ci-rag --extra rag-langchain-loaders --extra parsing-office`.

## 1. Local pytest runs

| Run | Env | Files | Exit | Result | Log bytes | sha256 (16) |
|---|---|---|---|---|---|---|
| kr01_02_devci | `--extra dev-ci` only | `test_identifier_projection.py`, `test_postgresql_bounded_fetch.py` | 4 | 2 collection errors (`pyarrow`, `psycopg` missing) | 3670 | c773fdbfc06d93f6 |
| kr01 | A | 19 VPI files | 0 | 321 passed | 438 | 4da4b2341ef52818 |
| kr02 | A | 5 files (`test_postgresql_*` x4, `test_postgresql_bounded_fetch.py`) | 0 | 108 passed | 183 | a875b3fbb7d6ed32 |
| kr03 | A | `tests/unit/agents/test_reference_harness_strict.py` | 0 | 9 passed | 100 | 92f42e9b900185e0 |
| kr04_full | A | `test_acp_token_budget_enforcement.py`, `test_acp_token_budget_reactions.py`, `test_acp_token_usage_metering.py` | 0 | 13 passed | 101 | 0dc8d5ac2859ccb6 |
| kr07 | A | `tests/unit/tools/test_document_store_surface_wiring.py` | 0 | 2 passed | 100 | 64c916252ad19435 |
| kr08_iiac | A | `test_iiac_activation_gate.py`, `test_iiac_negative_guards.py` | 0 | 54 passed, 1 skipped (535.8 s) | 306 | b690bad6def31adb |
| kr10 | A | 2 `roadmap_replay_x` files | 1 | 5 failed, 19 passed | 30474 | 1e53077389465209 |
| kr11 | A | `test_trace_x_p6_closed_world_gates.py` | 0 | 17 passed | 102 | 943f3bdb6314269a |
| kr13 | A | `tests/unit/platform_proofs/scenarios/ai_incident_investigation` | 0 | 285 passed, 9 skipped | 2447 | b1c70906ce71c424 |
| kr14 | A | `test_scenario_runtime_baseline.py` | 0 | 26 passed | 102 | e45684bb5331c7c6 |
| kr15 | A | `tests/qualification/compat_x` | 4 | not run: repository guard refused a whole-layer pytest run (Operator mode or CI) | 458 | 80cf8079d34120b3 |
| kr16 | B | 2 `tests/integration/rag/document_loaders` files | 0 | 7 passed, 1 skipped | 383 | e09d58b779693c6d |
| kr17 | A | `test_document_store_vendor_category_cutover.py` | 0 | 14 passed | 101 | 924c75c7ee519842 |
| kr18 | A | `test_ebh_2d_d_application_contract_surface_recertification.py` | 0 | 11 passed | 101 | 2bddd9e525e2af24 |
| kr19 | A | `test_dep1_dependency_foundation.py`, `test_p6r_observability_import.py` | 0 | 13 passed (109 s) | 113 | 9425bc448d32b5df |
| kr20 | A | `test_trace_x_p4_r5_closed_world.py`, `test_trace_x_p4_r6_closed_world.py` | 0 | 23 passed (215 s) | 113 | 2d9cefeb04f35095 |
| kr22 | A | `test_audit_launchers_cross_platform.py` | 0 | 17 passed, 1 skipped | 316 | ee77136185a8f5c8 |
| kr23 | A | 3 `test_mcp_*` files | 0 | 32 passed, 13 warnings (311 s) | 912 | 20dc61a41e7ec8a6 |
| kr24 | A | `test_scaffold_defaults_mcp_to_opt_in[product]` | 0 | 1 passed | 100 | dc575793b42d9c2e |
| kr25_default | A | 2 `test_agent_distribution_materialization*.py` files | 1 | 27 failed, 30 passed (`FileNotFoundError`, worktree path length) | 16833 | 6f4dec3f54ee1f58 |
| kr25_shortbase | A | same, `--basetemp=C:/igxkr` | 0 | 57 passed | 101 | a6d6776bcafc72a3 |
| kr26 | A | `tests/qualification/ent_audit_x/unit/test_b5_publication_verifier.py` | 0 | 15 passed | 101 | a5617dc28027b7e6 |
| kr27 | A | 2 `pdc_x` proxy files | 0 | 9 passed | 101 | e6ac9fd45fa01a95 |
| kr28 | A | 2 `tests/acceptance/llm_routing` files | 0 | 3 passed | 101 | b6663c0af151aa36 |

Two earlier invocations with `-p no:cacheprovider` failed instantly with `Unknown config option: cache_dir` (exit 4, no test ran); they were discarded and everything was re-run without that flag. Commands per run (file lists in full) are in `.tmp/proof/ecs-s5-38/commands.txt`.

## 2. Non-pytest checks

| Check | Env | Exit | Result | sha256 (16) |
|---|---|---|---|---|
| `python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` (KR-09) | A | 1 | prints `STALE` | 69869d5af939fc2b |
| import probe of `pyarrow psycopg duckdb anthropic langchain_core fastmcp celery pymongo` (KR-21) | A | 0 | all `OK`; with plain `uv run` all `MISSING` | 16bcda738d878a61 |
| `python scripts/maintenance/check_harness_no_getattr.py` (O-1), venv python | A | 1 | 4 `getattr(subprocess, ...)` violations in `scripts/` | 5b9ac1e4ec1ae528 |

## 3. CI logs (GitHub Actions, `gh run view --job <id> --log`, read-only)

| Run / job | Revision | Job | Conclusion | Line used | Bytes | sha256 (16) |
|---|---|---|---|---|---|---|
| 48397354105 / 148637313959 | `e3d7389e8` (not on `development`) | gate-governance-wiring | failure, exit 1 | `[FAIL] harness_no_getattr`; 0 hits for the cursor secret | 85506 | fedc4e2fb1b7297b |
| 48397354105 / 148637313977 | same | diag-final-external-proof | failure, exit 1 | `1 warning, 1 error in 42.35s`, collector not reachable | 54294 | 6c00c10642e62219 |
| 48397354105 / 148637313988 | same | gate-governance-tier | failure, exit 1 | step "Tier boundary and registry audits", getattr violations | 73725 | 59fd0493ee83cc19 |
| 48397354105 / 148637314456 | same | durable-diagnostics-external-proof | failure, exit 1 | `2 failed, 1 passed in 45.09s`, `indexed_subject_refs` TypeError | 78980 | 6c679c56afdf589c |
| 48619540137 / 149413711219 | `d29c8335c` (push on `development`) | governance-fast | failure, exit 1 | `3 failed, 3857 passed, 2 skipped` | 241749 | 9359ea599859bf52 |
| 48622600198 / 149424657401 | `e9fd451ad` (push on `development`) | governance-fast | failure, exit 1 | `1 failed, 3859 passed, 2 skipped in 413.32s` | 242240 | 3d30cd3e71da677c |

## 4. Not obtained

- Rows 05, 06, 07 (job), 12, 15: no local run (Docker, MongoDB replica set, PostgreSQL, secret, or the broad-run guard). Rows 06 and 07 rest on a CI dispatch at a revision outside `development`; no later full-profile dispatch exists.
- Row 08: the 13 fresh-clone nodes were not run locally (Windows path limit); CI at `e9fd451ad` is the evidence.
- Rows 09, 13, 20: node ids are not enumerated in the register at this revision (09 entirely; 13 and 20 partly), so only the file-level runs above exist.
- PR #1516's own measurements are quoted in `CLASSIFICATION.md` and not verified.
