# AFS-W3G-09 PT-G01 non-product gate set record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3G-09). Legacy refs: T-IGX-046-H, PT-G01, T-B2-BND03-RECONCILE (gate part).

Inventory result: all six gates already exist on `development` with seeded red tests (landed under T-IGX-046-H, T-IGX-211-A, EQOA-A4-004 and the closed-world work). No gate was missing, so no gate code was added; this record is the deliverable.

Base SHA: `2c3c6b23f243a95c180cb3f9114204281008a795`.

Green-run command (one run, one shell): `uv run pytest -q <the test files named in the table plus `test_seam_ledger_gate.py`, `test_ebh_3_dependency_ownership_gate.py` and `test_g01_import_loader_prefix_check.py` (ten files in all)>` gave `147 passed in 176.96s` at the base SHA.

| Gate | Gate file | Negative (seeded red) test id | Green evidence | SHA |
|---|---|---|---|---|
| Seam ledger and closed-world gate | `scripts/maintenance/seam_ledger_lib.py`, `scripts/maintenance/check_seam_ledger.py`, `scripts/maintenance/check_closed_world_tier_gate.py` | `tests/unit/architecture/test_g01_seam_ledger_closed_world.py::test_seeded_undeclared_import_is_reported` (also `::test_seeded_unreadable_module_fails_closed`, `::test_seeded_row_with_undeclared_seam_type_is_reported`); `tests/unit/architecture/test_closed_world_tier_gate.py::test_tier_gate_fails_on_fixture_violations` | passed in the 147-test run (with `test_seam_ledger_gate.py`) | 2c3c6b23f |
| EBH-3 scan extension | `tests/unit/architecture/test_g01_ebh3_scan_roots.py` (extends `test_ebh_3_dependency_ownership_gate.py`) | `test_g01_ebh3_scan_roots.py::test_seeded_private_import_is_reported`, `::test_seeded_unparseable_file_is_reported` | passed in the same run | 2c3c6b23f |
| Construction gate | `tests/unit/architecture/test_rw_gates_construction_ownership.py` | `::test_seeded_rogue_runtime_context_is_reported`, `::test_seeded_rogue_nexus_loop_is_reported`, `::test_seeded_relative_re_export_is_reported`, `::test_stale_entry_extra_call_and_empty_reason_fail` | passed in the same run | 2c3c6b23f |
| Profile parity test | `tests/unit/architecture/test_g01_profile_parity.py` | `::test_seeded_mirrored_pair_without_projection_is_reported`, `::test_seeded_parity_break_is_reported` | passed in the same run | 2c3c6b23f |
| Direct-serving gate | `tests/unit/architecture/test_g01_direct_serving_count.py` | `::test_seeded_direct_serving_entrypoint_is_reported`, `::test_seeded_stale_record_is_reported` | passed in the same run | 2c3c6b23f |
| AST check | `scripts/maintenance/check_agent_registry_bypass.py` | `tests/unit/maintenance/test_check_agent_registry_bypass_ast.py::test_ast_denies_non_contract_integrations_and_tools`, `::test_syntax_error_is_a_finding` | passed in the same run | 2c3c6b23f |

Also covered in the run: `test_g01_import_loader_prefix_check.py` (importlib prefix check, S11), same ticket.

## Red evidence

- Seam ledger, EBH-3, profile parity, direct-serving, importlib prefix: red runs are in `governance/tickets/T-IGX-046-H.md` (Verification evidence). The AST check red cases are in its first slice (PR #837).
- Construction gate (delivered by T-IGX-211-A) and closed-world tier gate (not in T-IGX-046-H): red taken here by temporarily disabling the check, then reverting (tree clean before commit).
  - RED: scan neutered (`scan_construction_sites` returned `[]`) and tier import edges emptied (`import_edges = []` in `build_tier_enforcement_report`); `uv run pytest -q test_closed_world_tier_gate.py::test_tier_gate_fails_on_fixture_violations test_rw_gates_construction_ownership.py::test_seeded_relative_re_export_is_reported test_rw_gates_construction_ownership.py::test_seeded_rogue_nexus_loop_is_reported` gave 14 failed.
  - GREEN: same command after the revert gave 14 passed.

## Notes

- The green run is at base 2c3c6b23f. Acceptance needs a re-run at the G2 candidate, which AFS-G2-01 does.
- T-IGX-211-A (construction gate) has `Review: PASS @ cc722aa24eb419fded2fdb6d150076342586c032` (`governance/tickets/T-IGX-211-A.md` line 48); its "review pending" prose line is stale.
- No protected path touched.

## Real-tree script runs at the branch base (2c3c6b23f)

Commands run from the repo root with `uv run python <script>`; logs under `.tmp/session/w3g-09/` (not committed).

| Script | Exit | Excerpt | Log | Status |
|---|---|---|---|---|
| `scripts/maintenance/check_agent_registry_bypass.py` | 0 | `check_agent_registry_bypass: OK` | `.tmp/session/w3g-09/ast.log` | green |
| `scripts/maintenance/check_seam_ledger.py` | 0 | `check_seam_ledger: OK` | `.tmp/session/w3g-09/seam.log` | green |
| `scripts/maintenance/check_closed_world_tier_gate.py` | 1 | `closed-world tier gate: FAIL` / `CW-11: findings=228` | `.tmp/session/w3g-09/cw_tier.log` | NOT green |

The closed-world tier gate script is not green on the real tree: CW-11 reports 228 tier-boundary findings. Its fixture tests pass (including the baseline wrapper test), but the live-tree run fails. This is a finding for AFS-G2-01 and the closed-world work (AFS-W2-04 register), not repaired here. Note a first seam-ledger run with the system `python` failed on a missing `tiktoken`; the `uv run` environment is the valid one.

CI wiring: `check_agent_registry_bypass.py` runs in `.github/workflows/boundary-gates.yml:51` and `.github/workflows/unit-tests.yml:477`. A search of `.github/workflows` and `scripts/ci` found no CI call to `check_seam_ledger.py` or `check_closed_world_tier_gate.py`; they are covered through their unit tests only.
