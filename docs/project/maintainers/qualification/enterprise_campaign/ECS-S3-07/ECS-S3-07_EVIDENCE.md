# ECS-S3-07 Formal requalifications (REQUALIFY) - evidence record

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-07, Appendix A.5; C-RUN, C-AUD).
- Revision under test: `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d` (development at start). No product change. Role: requalifier. The independent verdict (V-AUD) is NOT given here; it is arranged by the orchestrator. Nothing below is a self-certification.
- Run mode: targeted test files, one run per package, no xdist. No broad profile was run.

## Runs (command, exit code)

| Finding | Owner | Gate | Command | Exit | Result |
|---|---|---|---|---|---|
| EQOA-A0-008 | PDC-X (EBH-7 re-pin) | EBH-7 F10 normative matrix gates | `uv run pytest tests/qualification/ebh_7/test_ebh_7_b6_f10_c1_c4_closure_gates.py tests/qualification/ebh_7/test_ebh_7_b6_f10_certification_adversarial.py tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py tests/qualification/ebh_7/test_ebh_7_w8_ecap_l3_gates.py -q` | 1 | 2 failed, 42 passed -> DEFECT |
| EQOA-A2-035 | PDC-X | MCP-SERVER-X qualification (all 12 test files of `tests/qualification/mcp_server_x`) | `uv run --extra mcp pytest <the 12 files> -q` | 0 | 183 passed. A first attempt without the declared `mcp` extra: exit 2, 8 collection errors (`No module named fastmcp/mcp`); environment only, not a finding. |
| EQOA-A3-013 | TENANT-X / ARCH-FREEZE | TENANT-X current-head gates (final, p0, r1..r4) | `uv run pytest tests/qualification/tenant_x/test_tenant_x_{final,p0,r1,r2,r3,r4}_current_head.py -q` (six explicit paths) | 1 | 1 failed, 17 passed -> DEFECT |
| EQOA-A5-011 | TENANT-X stage owner | same run as A3-013 (shared gate, not repeated) | see above | 1 | same failure -> DEFECT |
| EQOA-A3-030 | ARCH-FREEZE (ENT-AUDIT-X) | ENT-A-FRZ-01 semantic gate | `ENT_AUDIT_X_SEMANTIC=1 uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_frz_01.py -q` (a first run without the variable: exit 0 but 1 skipped, not evidence) | 0 | 1 passed (partial, see blocker) |

## Dispositions

- **EQOA-A2-035: requalification run PASS** (exit 0, 183 passed) on this revision; awaiting independent verdict (V-AUD). The ledger-row inconsistency named in the finding (roadmap L2161 vs L497/L2162) is a documentation matter outside this gate.
- **EQOA-A0-008: DEFECT D-S3-07-A.** `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated` fail. F10 reports BLOCKED (C1-FAMILY-ID-IDENTITY: executed tree differs from `TEST_EXECUTION_SHA`; the changed-path list includes `.agents/*` and `.claude/agents/*` adapter files) and `docs/project/maintainers/qualification/EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` is stale versus the computed matrix. The finding's staleness condition is confirmed. Closure chain: (1) owner PDC-X/EBH-7 re-pins `EBH7_TEST_EXECUTION_SHA` in `tests/qualification/ebh_7/_constants.py` and re-renders with `scripts/qualification/render_ebh7_f10_normative_matrix.py`; (2) replay and exact-SHA gate run; (3) independent acceptance (V-AUD); (4) matrix row status update. Not fixed here (files outside the write set).
- **EQOA-A3-013 and EQOA-A5-011: DEFECT D-S3-07-B.** `test_tx_p0_r3_head_q02_class_field_carrier_count_stable` fails: `class_field_carrier_total == 875` against the pinned `TENANT_X_REPLAY_HEAD_CARRIER_TOTAL == 849` (`tests/qualification/tenant_x/test_tenant_x_p0_current_head.py:97`). 26 class-field carriers were added since the pin and are not reconciled. Closure chain: (1) TENANT-X owner classifies the delta (`_replay_x_carrier_reconciliation.py`, `assert_replay_carrier_delta_classified`) and re-pins; (2) T-B7-TEN-REVAL revalidation; (3) re-run of the six current-head files; (4) independent acceptance (V-AUD). The other 17 current-head tests pass.
- **EQOA-A3-030: EXACT BLOCKER (partial run only).** The ENT-A-FRZ-01 semantic gate passed (exit 0). The owner's full formal gate for ENT-AUDIT-X/EVOL-X under ARCH-FREEZE (FULL/FREEZE audit across `tests/qualification/ent_audit_x` (154 files) and `evol_x` (45 files), plus the exact-SHA closure pin) is a broad profile beyond fast and was NOT run. Operator-mode (`IGX_OPERATOR_HEAVY_TESTS=1`) or CI is required. The single passing semantic gate does not requalify the finding.

## Acceptance accounting (5 findings)

- Run with exit code, awaiting V-AUD: EQOA-A2-035.
- Defect records with closure chain: EQOA-A0-008, EQOA-A3-013, EQOA-A5-011.
- Exact blocker (Operator-mode): EQOA-A3-030.

## Notes

- `igx_goal test-claim` was issued (epoch 1). `test-record` needs a junit file; the runs were made without `--junit`, so no record was written. The orchestrator may record from this evidence or request a junit rerun.
- The matrix row (`EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`) is not edited (outside the write set).
