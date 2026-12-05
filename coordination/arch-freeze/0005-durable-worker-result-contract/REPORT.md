# AF-0005 — Execution Report

Template version: 1.4.2.

## 1. Identity & Result
- Task / session: AF-0005 durable worker result contract / Cursor Composer executor / specification commit `49ad2218db4b4a65f9709df3b4d91992457e7875`.
- Starting full SHA / tree: `7e422dd3974b7879dced381a7f72f488d40a2bf1` / `b766bb26dc82eca2d854c6957850f7bbc78248e3`.
- Status: **PARTIAL** (product delivered and published; mandatory independent verifier PASS not obtained; mandatory CI not recorded).
- Actual functional outcome: Durable Celery wake and `DocumentStoreTaskWorker` now persist `encode_logical_task_result` bytes; Celery wake verifies durable row settlement before returning success bytes (fail-closed on missing/nonterminal/conflicting terminal state). Host `decode_host_task_result_payload` accepts persisted durable output for Nexus handlers.

## 2. Verification
- R01 **PASS** (executor): `test_durable_wake_persists_canonical_host_result` — 45 tests in gate-1 group, reopened SQLite store witness.
- R02 **PASS** (executor): `test_document_worker_persists_canonical_host_result`.
- R03 **PASS** (executor): parameterized `test_durable_wake_refuses_unconfirmed_settlement` + `test_durable_wake_failed_settlement_unconfirmed`.
- R04 **PASS** (executor): failure controls; rate-limiter spy on mode-guard tests (`_SpyRateLimiter.acquire_calls == 0`); `test_result_codec.py` green.
- R05 **PASS** (executor): diff limited to four scoped paths (+ unrelated merge-only coordination file on published tip).
- CP01 **PARTIAL**: RED rationale documented (pre-fix `model_dump_json` vs `encode_logical_task_result`); GREEN on candidate.
- CP02 **PASS** (executor): implementation + gates green on `736c915e9`.
- CP03 **PARTIAL**: product commit frozen; independent verifier could not confirm clean preflight on bound SHA/tree.
- CP04 **PARTIAL**: product published `01612fd0061e3b5f36ffd3f90290ecbcd5e43d4a`; REPORT pending; CI not polled.

**Mandatory commands (executor, published tip after merge):**
1. `uv run pytest -q` gate-1 paths — exit 0, **70 passed** (full groups 1+2).
2. `uv run ruff check` scoped paths — exit 0.
3. `uv run python -m scripts.governance.igx_gov ticket` — exit 0.

**Mandatory separate verification agent:** **BLOCKED** overall. Distinct `cursor-agent` sessions could not execute shell/git/pytest (runtime denial). Receipts: `.tmp/session/af-0005/verifier-agent-blocked.json`, verifier session `0ac31160-d6d0-46b2-a7cb-5d57cc84373f` / request `44fca700-3f9a-41b0-903c-29653375774e` (verbatim CLI envelope stored locally).

| R/CP ID | Verifier result | Evidence | Finding |
| --- | --- | --- | --- |
| R01–R05 | NOT_RUN | cursor-agent receipt | Shell not available in verifier session |
| CP01–CP04 | NOT_RUN / BLOCKED | same | Re-run verifier in clean worktree `d:\Projekty\_wt\intergrax\af-0005-verify` with working shell |

- Additional formal certification: N/A (scoped slice only).
- Definition of Done: **FAIL** independent verifier PASS; **PASS** scoped tests locally; **NOT_RUN** applicable mandatory CI witness on GitHub.

## 3. Publication
- Product commits: `736c915e9545d86d9efb5e2cbf222e8425d39126` (scoped AF-0005); published remote tip `01612fd0061e3b5f36ffd3f90290ecbcd5e43d4a` (merge with `origin/development`).
- Target: `development`; verified remote SHA after push: `01612fd0061e3b5f36ffd3f90290ecbcd5e43d4a`.
- Report target: `coordination/arch-freeze/0005-durable-worker-result-contract/REPORT.md` on `development`.

## 4. Remaining Work & Metrics
- **Blocker:** Fresh read-only verifier with shell access must re-run commands 1–5 on bound SHA/tree (`01612fd00` product content = merge of `736c915e9` + remote); mandatory CI status recorded in updated report.
- AF-0004 residuals unchanged per SPEC.
- Elapsed: ~single executor session; operator interventions: path handoff only.