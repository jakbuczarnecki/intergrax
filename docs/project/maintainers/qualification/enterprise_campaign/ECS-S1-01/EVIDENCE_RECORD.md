# ECS-S1-01 evidence record: single registry projection owner

Class: G-EVD (V-GATE, V-RUN). Revision: `a3ca484201a870039925a07d756c21c3fc34400a` (`development` base; this record's commit adds only the gate, its tests and this file). Host: Windows, local runs.

## Results

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `uv run python scripts/qualification/enterprise_campaign/s1_01/registry_projection_absence_gate.py` | 0 | verdict PASS, 8098 product files scanned, 0 symbol hits, 1 constructor site (`build_registry_projection`, `intergrax/applications/_shared/registry_projection.py:526`), 1 owner definition |
| 2 | `uv run pytest tests/qualification/enterprise_campaign/s1_01 tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py tests/unit/architecture/test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py tests/qualification/pdc_x/d4 tests/qualification/pdc_x/d4_repair tests/unit/runtime/architecture/test_agent_registry_projection_enforcement.py -q --tb=short` | 0 | 118 passed |
| 3 | `uv run pytest tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py -q` | 0 | 8 passed (Nexus gate 8/8) |

A first pytest attempt with `-p no:cacheprovider` exited 4 (config error `cache_dir`, no tests ran); it was discarded and rerun without the flag (row 2).

## Acceptance mapping

- Four rejected symbols absent from `intergrax/`, `agents/`, `applications/`: gate row 1 (also 0 hits in `git grep` over all tracked `*.py`).
- Seeded reintroduction exits non-zero: `test_seeded_rejected_symbol_fails` (one case per symbol), `test_second_projection_producer_fails`, `test_empty_tree_fails_closed` (all in row 2).
- `build_registry_projection` is the only producer: one `MaterializedRegistryProjection(` call in the product tree, inside it. The only other call is a test, `tests/unit/applications/test_registry_projection_ap10.py:793`, outside the product tree.
- Nexus gate 8/8: row 3. Plugin ABI gate, D4 strict GCA launcher, D4 and D4-repair suites, projection enforcement: row 2.
- GCA smoke with `production_mode=False` is invalid (spec 1.8, R01): a definitional rule, not a runtime check. The product host derives `production_mode` solely from `env.execution_mode == strict` (`applications/governed_contractor_application/host/factory.py:169`); the D4 strict launcher tests pass (row 2). No GCA candidate with a non-strict posture is accepted as an authenticated strict run by this record.

## Notes

- No product defect found; no product file changed.
- The gate output is JSON on stdout; exit 1 on any violation or empty scan.
- `igx_goal test-record` was rejected (`stale lease: owner 080f74d3... epoch 1`), so the run is not recorded in the goal; the orchestrator should record it.
- Source receipt: `docs/project/maintainers/qualification/EC01_EC20_EC24_EVIDENCE_RECEIPT.md`, now revalidated on the revision above.
