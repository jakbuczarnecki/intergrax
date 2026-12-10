# ECS-S3-07 V-AUD independent verification

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-07; evidence V-RUN, V-AUD).
- Verifier identity: independent verifier (`igx-implementer` sub-agent, role V-AUD). It did not write the producer record `ECS-S3-07_EVIDENCE.md` (PR #1466 @ `3dd3cf50b`, producer revision `a29a917f6`).
- Revision under test: `9a2355ef9f62987423c1152aac9ad27caee5abf3` (origin/development at verification time). No product change, no edit of the producer record, registers or statuses.
- Mode: targeted files only, one run per package, no xdist, no broad profile.

## Commands and exit codes

| Finding | Command (run once) | Exit | Counts |
|---|---|---|---|
| EQOA-A0-008 | `uv run pytest tests/qualification/ebh_7/test_ebh_7_b6_f10_c1_c4_closure_gates.py tests/qualification/ebh_7/test_ebh_7_b6_f10_certification_adversarial.py tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py tests/qualification/ebh_7/test_ebh_7_w8_ecap_l3_gates.py -q` | 1 | 2 failed, 42 passed (316.8 s). Failed: `test_b6_f10_normative_certification_computed`, `test_b6_f10_matrix_markdown_matches_generated` |
| EQOA-A2-035 | `uv run --extra mcp pytest <the 12 test_*.py of tests/qualification/mcp_server_x> -q` | 0 | 183 passed, 81 warnings (303.6 s); 12 files |
| EQOA-A3-013, EQOA-A5-011 | `uv run pytest tests/qualification/tenant_x/test_tenant_x_{final,p0,r1,r2,r3,r4}_current_head.py -q` (six explicit paths) | 1 | 1 failed, 17 passed (118.3 s). Failed: `test_tx_p0_r3_head_q02_class_field_carrier_count_stable` (`875 == 849` fails, `test_tenant_x_p0_current_head.py:97`) |
| EQOA-A3-030 (partial) | `ENT_AUDIT_X_SEMANTIC=1 uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_frz_01.py -q` | 0 | 1 passed |

## Verdict table

| Finding | Producer disposition | Verdict | Basis |
|---|---|---|---|
| EQOA-A0-008 | Defect D-S3-07-A | CONFIRMED | Same 2 failures reproduced at a newer revision; defect and closure chain (re-pin `EBH7_TEST_EXECUTION_SHA`, re-render F10 matrix, replay, V-AUD, matrix row update) stay valid. |
| EQOA-A2-035 | Requalification PASS | CONFIRMED | Run reproduced at a newer revision: exit 0, 183 passed, identical to producer. The ledger-row inconsistency noted by the producer is documentation, outside this gate. |
| EQOA-A3-013 | Defect D-S3-07-B | CONFIRMED | Same single failure (875 vs pinned 849), 17 others pass; closure chain valid. |
| EQOA-A5-011 | Defect D-S3-07-B (shared gate) | CONFIRMED_SCOPED | Shares the TENANT-X current-head gate with A3-013; confirmed only to the extent that the shared gate is the A5-011 gate. No A5-specific gate was run. |
| EQOA-A3-030 | Exact blocker | CONFIRMED_SCOPED | Blocker exact (below); the single semantic gate passes (reproduced) but does not requalify the finding. |

## EQOA-A3-030 blocker verification

- Gate definition: owner's full formal gate = ENT-AUDIT-X/EVOL-X FULL/FREEZE audit over `tests/qualification/ent_audit_x` and `tests/qualification/evol_x`, plus the exact-SHA closure pin.
- File counts (verified in tree): `ent_audit_x` 154 `test_*.py` files (162 `.py` incl. helpers), `evol_x` 45 `test_*.py` files (65 `.py`). Producer numbers match.
- Why the single semantic gate does not requalify: `test_ent_a_ent_a_frz_01.py` is one file, skipped unless `ENT_AUDIT_X_SEMANTIC=1` (lines 12-13); one pass covers one semantic matrix, not the 199-file FULL/FREEZE audit nor the exact-SHA pin. Without the variable it exits 0 with 1 skipped (no evidence), as the producer stated.
- CI coverage found:
  - `.github/workflows/enterprise-audit-nightly.yml` (cron `0 3 * * *`, `workflow_dispatch` modes FULL/FREEZE) runs `uv run pytest tests/qualification/ent_audit_x -q`, then `scripts/enterprise_audit/run_enterprise_audit.py --mode $MODE`. It does not run `evol_x` and does not set `ENT_AUDIT_X_SEMANTIC`. Its FREEZE bootstrap/evidence bundle is stated as Operator-only, not scheduled.
  - `.github/workflows/enterprise-audit.yml` (PR path-filtered; FULL/FREEZE only by `workflow_dispatch`) runs `ent_audit_x/unit|integration|l3` only and says FULL/FREEZE is certified on nightly or a manual wave.
  - `gh run list`: nightly runs on `development` failed 2026-12-06..09 (e.g. run 48340382682 @ `2239ca26f`: 415 passed, 189 skipped, then the audit script exited 1 with `Checks failed (executed): 0`); the run of 2026-12-10 @ `98892d9f8` was still in progress. No run is at the revision under test, none is green, and none covers `evol_x`.
- Conclusion: no CI job runs this profile at a usable, green revision. The blocker is exact and stands.

## Overall verdict

CONFIRMED_SCOPED. 5/5 findings are accounted for: 1 requalification run PASS (A2-035), 3 defect records with valid closure chains (A0-008, A3-013, A5-011), 1 exact blocker (A3-030). No finding is requalified except A2-035; A3-030 stays blocked on the Operator or CI profile below.

## Residual blocker for EQOA-A3-030

The Operator (or CI) must, at one pinned revision of development, run in Operator mode (`IGX_OPERATOR_HEAVY_TESTS=1`):

1. `uv run pytest tests/qualification/ent_audit_x tests/qualification/evol_x -q` with `ENT_AUDIT_X_SEMANTIC=1` (154 + 45 files);
2. `uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode FULL` and `--mode FREEZE` (workflow `enterprise-audit-nightly.yml` via `workflow_dispatch`, mode FULL then FREEZE), plus the exact-SHA closure pin;
3. then independent acceptance of that run. The nightly audit step is currently red, so its failure (`Checks failed (executed): 0`) must be resolved by the gate owner first.
