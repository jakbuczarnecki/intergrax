# AFS-W6-05 independent verdict: STATE-X and TRACE-X requalification

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (Stage W6, AFS-W6-05)

| Field | Value |
| --- | --- |
| Item | AFS-W6-05 (legacy refs PT-Q06, T-IGX-052-G) |
| Auditor session | `local_11da1461-1388-444e-977b-5f04f703d652` |
| Audit pin (origin/development) | `5cc82183b07753e8a8d082584b96e639dfe11034` |
| Executor measurement HEAD | `18f8c0f3993c1473d2ff387123200807d3988619` |
| Executor record | `docs/project/maintainers/qualification/AFS_W6_05_STATE_TRACE_REQUAL_RECORD.md` (PR #2163, head `ab7bad5193`, merged as `2c23273857`), sha256 `7dea7ddb2358fe2d2591e5859405442f52d3e8c2d6036b036f7aebc56789b9ed` |
| **STATE-X** | **PASS** (747 passed, 0 failed; 6 skipped, environment only, listed as NOT RUN) |
| **TRACE-X** | **PASS** (743 passed, 0 failed, 0 skipped) |

## 1. Independence

This session did not plan, implement, execute or sign AFS-W6-05 and is not the executor of `AFS_W6_05_STATE_TRACE_REQUAL_RECORD.md`. It only read the record, re-ran the tests and wrote this verdict.

## 2. No product delta

`git diff --stat 18f8c0f3993c..5cc82183b077 -- intergrax agents applications tests/qualification/state_x tests/qualification/trace_x pyproject.toml uv.lock` is empty. The executor's numbers and this rerun therefore measure the same product and test code.

## 3. Preregistration (written before any run)

Session file sha256 `eacdddc5a19a88723a6087b725c969fbf416bf563789114f7e48dd19e3957a56`:

- STATE-X, 13 files: 747 passed, 6 skipped (redis importorskip only), 0 failed, exit 0.
- TRACE-X, 43 files, sorted, halves 1-22 and 23-43: 514 + 229 = 743 passed, 0 failed, 0 skipped, exit 0.
- Decision rule per family: PASS iff exit 0, 0 failed, 0 errors, passed count at least the expected count, and skips only the redis importorskip; otherwise FAIL. An unexplained lower passed count is FAIL.

## 4. Runs

Environment: `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (rc 0). No xdist, explicit files, unique `--basetemp` per run, the three runs in parallel, each bounded by `timeout 1500`.

| Run | Command | Result | Log sha256 (log not committed) |
| --- | --- | --- | --- |
| STATE-X | `uv run python -m pytest -q --basetemp .tmp/pt/audit-w6-05/s tests/qualification/state_x/test_*.py` | 747 passed, 6 skipped, 1 warning, 644.76 s, rc 0 | `7019f78381923ab75522bfb30e06e05649655e14fb3f43d66ad2df1041157d35` |
| TRACE-X half 1 | `uv run python -m pytest -q --basetemp .tmp/pt/audit-w6-05/t1 <files 1-22 of sorted tests/qualification/trace_x/test_*.py>` (last file `test_trace_x_p5_r1_qualification_gates.py`) | 514 passed, 1304.88 s, rc 0 | `71020dca134fb77c8e1f194108b86e9caf96279373fbf8ed4db461c8f135f2d6` |
| TRACE-X half 2 | same with files 23-43 (first file `test_trace_x_p5_r2_closed_world_adversarial_bundle.py`) | 229 passed, 165.82 s, rc 0 | `672fd3b667b5a5da53d9d2b8e08448a158f573abccabcf8dd61bb3e310f26354` |

Counts match the executor exactly: STATE-X 747 passed / 6 skipped, TRACE-X 514 + 229 = 743 passed.

## 5. Skip analysis and deviation from the preregistration

The 6 STATE-X skips are not all the redis importorskip the executor record names:

- 5 skips at `tests/qualification/state_x/_r3_r2_support.py:300`: "Redis unavailable for R3-R2 qualification: Timeout connecting to server". The `redis` package is installed here (extras), so the importorskip at line 286 passes and the helper skips on the failed `ping()` to `localhost:6379`. Same cause class as preregistered: no Redis server.
- 1 skip at `tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py:168` (`test_r1r1_q29_baseline_reproduction_performed`): "baseline worktree not present; operator may add at 4ed4c01d3ce5417fc902ace213d3a4f53c9064bc". This is not a redis skip, so the preregistered skip clause is not met to the letter.

Ruling: STATE-X PASS on the 747 executed tests, with the 6 skipped tests recorded as NOT RUN (section 6). Reason: both skip causes are environment-only (a Redis server, which the Operator freeze rules out here, and an Operator-provided baseline worktree); the skip count equals the executor's; no test failed or errored. The preregistered clause was wrong about the attribution, not about the count. The deviation is recorded here instead of being folded into the result.

## 6. NOT RUN

- R3-R2 Redis tests (5): need a Redis server on `localhost:6379`. Command: `uv run python -m pytest -q --basetemp .tmp/pt/<run> tests/qualification/state_x/test_*.py` with Redis reachable. Not run: no Docker or new infrastructure under the Operator freeze.
- `test_r1r1_q29_baseline_reproduction_performed` (1): needs a baseline worktree of `4ed4c01d3ce5417fc902ace213d3a4f53c9064bc` at `.tmp/state-x-r1r1-baseline`, which the test says the Operator may add. Command: `uv run python -m pytest -q tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py::test_r1r1_q29_baseline_reproduction_performed` after that worktree exists.

## 7. Verdicts

- **STATE-X: PASS** at `5cc82183b0` (equal to `18f8c0f3993c` for product and test code). Scope: 747 executed tests; the 6 NOT RUN tests stay unproven in this environment.
- **TRACE-X: PASS** at the same pin, 743 of 743 passed, no skips.

## 8. DF candidates (acceptance first; not fixed here)

- DFC-W6-05-1: the executor record attributes all 6 STATE-X skips to the `redis` importorskip at `_r3_r2_support.py:286`; one of them is the baseline-worktree skip in `test_state_x_final_r1_r1_soundness.py:168`. The record's skip statement should be corrected.
- DFC-W6-05-2: STATE-X's R3-R2 Redis path and the R1-R1 baseline reproduction (q29) have no run in the Operator-freeze environment; a qualification that needs them must name where they run.
