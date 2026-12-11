# ECS-S2-03 Per-path production delta and replay gates - measurement record (not accepted)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-03; requirement R11)
- Measured revision: `a93c9bf74` (`development`). This record changes no gate, pin or product source.
- Dependencies: ECS-S1-13 accepted; ECS-S2-01 acceptance met (see `../ECS-S2-01/EVIDENCE.md`).

## Gate run

Files named on the command line, one run: `test_roadmap_replay_x_mechanical_exit_gates.py`,
`test_ec03_prod_delta_disposition.py`, `test_roadmap_replay_x_b6_r2_reconciliation.py`,
`test_roadmap_replay_x_closure_counter_integrity.py`, `test_roadmap_replay_x_scoped_path_net_zero.py` (with the two
COMPAT-X files). Exit code 1; 101 passed, 6 failed:

| Failed test | Observed |
|---|---|
| `test_replay_x_prod_delta_empty_since_dup_x` | unscoped production delta since the DUP-X pin lists 529 more paths under `intergrax/` |
| `test_replay_x_closure_counters_computed` (historical invalidation gate) | `historical_evidence_invalidated_by_later_changes` is 9, expected 0 |
| `test_replay_x_b6_r2_reconciliation_zero` (historical invalidation gate) | non-zero reconciliation violations (counter 0 != 9 and a second counter 0 != 1) |
| `test_r2_reconciliation_clean_at_head` | same violations |
| `test_r2_ecap_counter_matches_mechanical_counters` | same violations |
| `test_b6_03_scoped_disposition_valid_at_head` | six `scoped_path_not_in_prod_diff:` rows (e.g. `intergrax/cli/doctor_diff_app.py`) |

## Acceptance

| Criterion | State |
|---|---|
| 26/26 paths have owner provenance and passing witnesses | Not met (six scoped rows no longer in the production diff; per-path table not produced) |
| Both historical invalidation gates and all mechanical gates exit 0 | Not met (see table) |
| Each negative control fails | Not run |
| Five LKW residuals carry owner-accepted justifications | Not met (no justification record) |

Status: open, gates red at the baseline (gap class G-DEF).
