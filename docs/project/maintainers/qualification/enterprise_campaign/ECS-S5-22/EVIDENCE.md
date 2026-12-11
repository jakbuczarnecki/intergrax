# ECS-S5-22 (WB08): EVD manifest

Stage: EVD (producer). Machine manifest: `evidence/manifest.json`. Preregistration: `PREREGISTRATION.md`, hash file `PREREGISTRATION.sha256` (committed and pushed in `304ed8bb2` before the run).

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `304ed8bb2d6249375f4818154d8a60c694e5df06` (branch `worktree-agent-afab6f7bf27daa67a`, merged with origin/development immediately before the DES commit) |
| origin/development at run time | `33233cce4966b0cc3253c9a223339a72c51981ed` |
| Tree vs origin/development | product tree diff empty (manifest key `diff`) |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK |

## Commands, exit codes, digests

| # | Command (full text in `PREREGISTRATION.md`) | Exit | Output file | Output sha256 |
|---|---|---|---|---|
| 1 | `PT22` pytest, 4 files, one invocation, no xdist | 0 (44 passed, 10.72 s) | `evidence/cmd1.log` | `52c401ba365e864ea59b363c346a713b43a0d1f909f55d0633fca66f3c276b69` |
| 2 | `ST22` static import-graph probe | 0 | `evidence/cmd2.log` | `327c5cb8661dd4b33fdc20dc6e0e7dcbfd1a73f9524f896a814675e186261c6a` |

Artifacts: `evidence/junit.xml` sha256 `3e9e655101f609b83eec0171dc049cf56c71301ada8d7a6cf3dac5ae1d70de66`; `evidence/static_results.json` sha256 `327c5cb8661dd4b33fdc20dc6e0e7dcbfd1a73f9524f896a814675e186261c6a`.

## Per-file pytest results (junit)

| File | Passed | Failed | Skipped |
|---|---|---|---|
| tests/integration/context/test_mem_xint6_cross_layer_e2e_certification.py | 20 | 0 | 0 |
| tests/qualification/pdc_x/d2/test_d2_context_fidelity.py | 14 | 0 | 0 |
| tests/qualification/pdc_x/d2/test_d2_compaction_roundtrip.py | 4 | 0 | 0 |
| tests/qualification/pdc_x/xd/test_xd_02_agent_context.py | 6 | 0 | 0 |

## Static reachability

Roots 670 modules; scope 197 modules; reachable 173; unreachable 24. Per prefix (modules / unreachable): `intergrax.memory` 124 / 18, `intergrax.context` 61 / 2, `intergrax.runtime.context` 3 / 3, `intergrax.runtime.context_lifecycle` 9 / 1. Probe label `PARTIAL_UNREACHABLE` equals the preregistered oracle verdict `PARTIAL_REACHABILITY`. The 24 module names are in `evidence/static_results.json` and in `DISPOSITION_RECORD.md`.
