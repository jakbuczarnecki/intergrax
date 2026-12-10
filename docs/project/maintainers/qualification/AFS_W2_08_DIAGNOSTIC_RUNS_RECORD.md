# AFS-W2-08 diagnostic runs record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-08).

- **Execution SHA:** `5eb10df00618bea26e2d68900f7263032d2aca4b` (`origin/development`), clean worktree.
- **Nature:** diagnostic, non-certifying (C-RUN). Venv: fresh `uv` default sync; runs marked `--extra mcp` add the `mcp` extra to the local venv only.
- **Logs (cited, not committed):** `.tmp/proof/afs-w2-08/<run>/`.
- **Known-red register:** `arch_freeze_program/known_red_register.v1.json`.

## Results

| Run | Command (exact) | Exit | Counts | Classification |
| --- | --- | ---: | --- | --- |
| PT-V02 (default venv) | `uv run pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py::test_f3_streamable_http_parent_cancel_during_catalog_child` | 4 | 1 collection error (`ModuleNotFoundError: fastmcp`) | ENV, KR-21 |
| PT-V02 (diagnostic result) | `uv run --extra mcp pytest <same two targets>` | 0 | 38 passed | PASS |
| PT-V03 | `uv run pytest tests/qualification/harness_01` | not run | - | broad (whole area); Operator heavy mode |
| PT-V04 | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | F10 `--check` exit 1 `STALE`; pytest set 3 failed, 187 passed; traceability exit 0 | F10 STALE = KR-09 (evidence-pin staleness); 3 failed (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`) = KR-10 (roadmap_replay_x; same 3 as the 3150a5202 replay) |
| PT-V05 | none tracked | not run | - | BLOCKED on AR-13 (heavy semantic-wrapper run, not granted); small ENT-AUDIT/IIAC checks are covered by B1 R13 (37 passed) |
| PT-V06 | none | not run | - | no ticket-approval validator suite at HEAD (`tests/unit/governance/test_ticket_approval_validator.py` and any 115-ticket replay command are absent) |
| PT-B01 / PT-B02 | cases of `scripts/qualification/campaign_b_w2_manifest.v1.json`, run individually at HEAD (`uv run python ...`; overlay probes copied from `scripts/qualification/campaign_b_w2_alpha/` to `.tmp/campaign-b-overlay/`) | see below | see below | see below |

### PT-B01 (b1 cases)

| Case | Exit | Result | Classification |
| --- | ---: | --- | --- |
| R00 | 0 | traceability OK | PASS |
| R01a | 0 | CHECK3 green | PASS |
| R01b | 0 | registry bypass OK | PASS |
| R02 | 0 | 242 passed | PASS |
| R03 | 0 | strict_pass true | PASS |
| R04 | 0 | 13 skipped (`langchain_core` missing) | ENV, KR-21 (skips, not a measured pass) |
| R05 | 0 | 10 files, 0 match | PASS |
| R06 | 2 | 4 collection errors (`fastmcp`) | ENV, KR-21 |
| R06 with `--extra mcp` | 0 | 92 passed | PASS |
| R07 | 0 | 4 passed | PASS |
| R08 | not run | `tests/qualification/tenant_x` | heavy mode |
| R09 | 0 | 64 passed | PASS |
| R10 | 2 | 1 collection error (`fastmcp`) | ENV, KR-21 |
| R10 with `--extra mcp` | 0 | 48 passed | PASS |
| R11 | 0 | 48 passed | PASS |
| R12 | 0 | 1 passed | PASS |
| R13 | 0 | 37 passed | PASS |
| R14 | 0 | 37 passed | PASS |
| R15 | not run | `tests/qualification/dup_x` plus one roadmap_replay_x node | heavy mode (whole area) |
| R16 | not run | `tests/qualification/trace_x` | heavy mode |
| R17 | 1 | `STALE` | KR-09 |

### PT-B02 (b2 cases)

| Case | Exit | Result | Classification |
| --- | ---: | --- | --- |
| R20 | 0 | CHECK3 green | PASS |
| R21 | 0 | traceability OK | PASS |
| R22 | 0 | 8 passed | PASS |
| R23 | 0 | docs domain pairs OK | PASS |
| R24 | 0 | 6 passed, 4 skipped | PASS (skips: extras absent, KR-21) |
| R25 | 0 | exit0=12, nonzero=0 | PASS |
| S01 | 0 | 1 passed | PASS |
| S02 | 0 | 9 passed | PASS |
| S03 | not run | `tests/qualification/harness_01 --maxfail=3` | heavy mode |

## Failure classification

- Unclassified failures: 0. F10 `STALE` (V04, R17) = KR-09. The 3 roadmap_replay_x reds (V04) = KR-10. All `fastmcp`/`langchain_core` collection errors and skips = KR-21 (ENV), resolved by `--extra mcp` where rerun.
- No new KR row.

## Needing Operator heavy mode (`IGX_OPERATOR_HEAVY_TESTS=1`, not set by this record)

| Run | Exact command | Why broad |
| --- | --- | --- |
| PT-V03 | `uv run pytest tests/qualification/harness_01` | whole qualification area (14 files) |
| PT-B01 R08 | `python -m pytest tests/qualification/tenant_x -q --tb=line` | whole area directory |
| PT-B01 R15 | `python -m pytest tests/qualification/dup_x tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed -q --tb=line` | whole `dup_x` area |
| PT-B01 R16 | `python -m pytest tests/qualification/trace_x -q --tb=line` | whole area directory |
| PT-B02 S03 | `python -m pytest tests/qualification/harness_01 -q --maxfail=3 --tb=line` | whole area directory |

Until these five run, PT-B01 and PT-B02 are not complete at HEAD; the AFS-G2-01 predecessor condition stays on the settled diagnostic record (`CAMPAIGN_B_DIAGNOSTIC_ACCEPTANCE_RECORD.md`).
