# EC-01, EC-20, EC-24 evidence receipt (mandate M-003)

Fix revision: `8e618fdb02a3edbb8ee2406857fe7572495889d0` (on `development` `b670d3c2f`). Final rebased fix commit: `16eab18786f293636ef104475eba8d1c03a0b9c9` (on `development` `f7cd7d0f8`); all EC paths below rerun there: exit 1, 220 passed, 1 failed (the Nexus gate, see EC-01). Local runs: Windows, `uv run pytest <paths> -q --tb=short`, natural process exit.

## EC-20: accepted

| Command (paths) | Exit | Result |
|---|---|---|
| the four roadmap node ids, on `20702f534` | 0 | 4 passed |
| the four node ids plus `test_runtime_context_governance.py` and `test_gov_x2_r3_post_run_tenant_contract.py`, on the fix revision | 0 | 13 passed |

The two `test_reference_harness_strict.py` cases were verified only. ARCH-FREEZE record: KR-03 in `arch_freeze_program/KNOWN_RED_REGISTER.md`, repaired by T-IGX-192-A (PR #1031).

## EC-01: accepted with the hosting API fix of this PR

- Closed: on `16eab1878` the Nexus gate was 7 of 8 (`artifact_retention.py` imported `runtime.nexus`, M-002 PR #1206); fixed by ARCH-FREEZE PR #1216.
- Rerun on `development` `ebc8038ca`, exit 0, 41 passed: Nexus gate 8 of 8, plugin ABI gate, D4 strict GCA launcher, registry projection enforcement; mechanisms absent and one projection constructor. A first attempt hit the 595 s limit (exit 124).
- This PR's branch (on `development` `46e0d3762`): `tests/qualification/pdc_x/d4`, `d4_repair` and the Nexus gate: exit 0, 77 passed.
- The four rejected mechanisms: 0 hits in `*.py` (grep, excluding `.venv`).
- `MaterializedRegistryProjection` has one constructor call, inside `build_registry_projection`.
- On the fix revision, exit 0, 110 passed: `test_ebh_4_r1_nexus_encapsulation_gate.py` (8 of 8 at that revision; also run alone on `20702f534`), `test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py`, `test_prod_q_r1_r7_d4_strict_production_gca_launcher.py`, `tests/qualification/pdc_x/d4`, `tests/qualification/pdc_x/d4_repair`, `test_agent_registry_projection_enforcement.py`.
- Defect found on `20702f534` (exit 1, 4 failed): `run_hosted_application` gained two optional arguments (T-IGX-051-E) without a version decision. Fixed by recording hosting public API `1.1.0`.

## EC-24: not accepted

governance-fast (`tests/unit/governance/`), CI on Linux with `-n auto`:

| CI job | Revision | Result |
|---|---|---|
| 147418679919 | `20702f534` | failure: 10 failed, 3233 passed, 2 skipped |
| 147433507717 | `b670d3c2f` | failure: same 10 tests, 3233 passed, 2 skipped |

| Failures | Cause | State |
|---|---|---|
| 9 in `test_sdd_delivery.py` | test fixture lacked `contract_schema` after T-IGX-390-A replaced a defaulted `getattr` | fix in PR #1215 (ticket path, not merged); file run on the fix content: exit 0, 69 passed |
| 1 in `test_evol_x_real_repo_fresh_clone.py` | post-closure delta entry PCD-02 is stale: `evol_vl3_execution_manifest.v1.json` changed after `audited_implementation_sha` (PR #1117) | open; needs the EVOL-X audit publication, not a test change |

The full suite was not completed locally.

- A4-007: closed by negative tests. `test_a4007_caller_import_refusal.py`, `test_a4007_migration_gate_allowlist.py`, `test_g01_import_loader_prefix_check.py`: exit 0, 24 passed.
- `validate_policy_registry.py`: OK.
- Open: findings and registers are not reconciled. Counted only: Campaign A findings 240 (239 OPEN, 1 MERGED); debt register 1073 rows.
