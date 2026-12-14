# ECS-S2-01-RP6 re-pin 6: REPLAY-X rows, COMPAT-X pins - record (2026-12-13)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S2-01, ECS-S2-03).
- Fixed base: `20d1d3815909e8fdf940003f31c231f9c7b2f31f`. Later `development` (PRs 1917-1922) is not chased; ECS-S2-01-RP7 covers it.
- Previous re-pin: `REPIN_5.md` (pin `01ba0eda4`). Older records are not edited.
- Produced by the implementer. It is not an independent verification. The goal tool had no goal id in this session, so `igx_goal test-claim` and `test-record` were not usable; runs are recorded in section 6 instead.

## 1. Result

| Gate | Before (base, old pins/rows) | After |
| --- | --- | --- |
| COMPAT-X raw / remainder candidates | 7609 measured against 7597 pinned | 7609 / 7608 pinned |
| surfaces / legacy / exclusions | 2101 / 2004 / 5508 against 2093 / 1996 / 5504 | pinned at the measured values |
| `compat.shim` candidates | 522 against 519 | 522 pinned (guard `previous + 24`) |
| unclassified / `defect.persisted_without_version` | 0 / 6 | 0 / 6 |
| fingerprint | `f7985729...` | `53c78bf2868c2e951efd4dcf907005e11f6454f7610e7573fe2ab15605bb915c` |
| REPLAY-X changed product paths | 245: 41 stale row heads, 104 without a row | 245: 0 stale, 0 unrowed, 145 RP6 rows |
| `KNOWN_PENDING_RP4_*` | 13 / 23 entries (several owned by other campaigns) | 0 / 0 at the base; 9 / 18 at the second head after later development (section 9, owner RP7) |

## 2. COMPAT-X candidate table (id by id against the pin)

13 candidate ids added, 1 removed, 6 candidate groups added to `_KNOWN_GROUPS`, 22 exclusion ids re-keyed by source text (same call, line moved) and 4 new exclusion ids.

| Class | Count | Cause |
| --- | --- | --- |
| `compat.shim` (word "adapter" heuristic) | 3 | #1837 import `canonical_execution_adapter` in `lab_experience_composition.py`; #1842 docstring in `execution_usage_records.py`; #1858 comment in `bundleless_policy_decisions.py` |
| `migration.mechanism` | 4 | #1912 (P9): legacy bare operation ids stay blocking |
| `version.constant` | 1 | `PRICE_TABLE_SCHEMA_VERSION = 1` in `price_table.py` (#1842) |
| `wire.persistence` | 5 | internal payload JSON in `adaptive_wiring` and `profile_mutation_store` (#1877, #1885) |
| removed | 1 | `profile_mutation_store` `model_dump_json:3` (renumbered) |

Re-keyed ids were compared by source text; the two RP5 exclusion pins in `test_compat_x_rp4_pin_negatives.py` moved the same way (`promotion_authority.py` 48 -> 96, `experience_port_adapter.py` 81 -> 94; the same statement was read at both lines).

## 3. Reserved decision: exact shim delta (left red)

`COMPAT_EXACT_DELTA.json` and `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` are untouched. The reviewed delta is 12 added and 2 removed; the measurement is higher. Unexpected shim members, for mechanical application after the Operator decides:

| Member | Causing change | Classification | Proposed attribution |
| --- | --- | --- | --- |
| `agent_design_search/canonical_execution_adapter`, `experience_port_adapter`, `experience_strategy`, `lab_experience_composition`, `owner_accounting_adapter`, `search_controller`, `w2_search` | AHS-XP-03/AHS-XP-06 era (#1793, #1837, #1885) | word "adapter" in names or text: translation-only heuristic | ordinary product code, not a shim |
| `runtime/task/root_execution_port.py` | #1858/#1912 era | same heuristic | not a shim |
| `execution_usage_records.py` | #1842 (docstring) | same heuristic | not a shim |
| `bundleless_policy_decisions.py` | #1858 (comment) | same heuristic | not a shim |

The exact count of 20 against 12 was not re-derived here; the assertion lists the paths above (plus the verifier's set).

## 4. REPLAY-X rows

Module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp6_prod_delta.py`, head `20d1d3815909`, 145 rows in 35 groups by causing commit, wired in `_prod_delta_disposition.py`. No open PR touched `roadmap_replay_x` or `compat_x`, so every path was rowed, including paths of other campaigns (final re-pin before ECS-S6-01). Largest groups: #1895 (15), #1861 (10), #1824 (10), #1868 (8), #1852, #1810, #1912, #1891 (7 each). The full list is the module itself (grouped by commit hash and subject).

Witness limits: the witness of each row is a named test file; this record did not execute it as a per-row proof and the rows do not claim `witness=PASS`. Test paths use themselves. Paths with no test changed by the causing PR say `NO WITNESS TEST` in the row (`scenario_runtime_baseline.py`, `admission_wiring.py`, `posture_contract.py`).

Gate changes in scope (additive, strict):
- `ECS_S2_01_RP6_QUALIFICATION_HEAD` joins the allowed heads. The LKW path `test_local_workspace_policy_wiring.py` keeps its EC03-era row at the LKW head and may carry exactly one additive row at the RP6 head (`ECS_S2_01_RP6_ADDITIVE_LKW_PATHS`, pinned list). Any other head stays `wrong_qualification_head`.
- The EC03 era filters in `test_ec03_prod_delta_disposition.py` skip the RP5 and RP6 additive heads.

Pending remainder at the base: none. After taking in later development: section 9.

## 5. Negatives

- RP6: dropping the RP6 rows returns exactly their paths (41 stale + 104 unrowed); a stale RP6 head on one path is reported as stale.
- RP4/RP5 negatives kept; the RP5 one also drops the RP6 re-rows of RP5 paths.
- GATE_VERDICT check 4: a settled EC03 residual path carrying an additional row is judged on that row (RP5 head accepted; RP6, stale EC03, LKW and unauthorized heads rejected), 5 heads times the settled paths.
- LKW path: era row plus RP6 row passes; wrong head, RP5 head fail; a missing era row fails the era-row check.

## 6. Runs (real exit codes, `igx_bounded` logs in `.tmp/session/tasks/`)

| Name | Files | Exit | Result |
| --- | --- | --- | --- |
| rp6-c1 | ast_static_version_resolution, deprecation_r5_p0_gates, deprecation_r5_shim_reconciliation_pure, event_evolution_ecs_s2_01_f1_skill_lifecycle_site | 1 | 1 failed, 51 passed (794 s). The command was mistakenly piped through `head -5`; exit is igx_bounded's |
| rp6-c2 | event_evolution_f35, r3_p0, r3_r1, extension_schema_gate | 0 | 108 passed |
| rp6-c3 | inventory_gates, pdc_x_p7_repin_delta, persisted_r2_final, persisted_r2_p0 | 1 | 4 failed, 101 passed |
| rp6-c4 | persisted_r2_r1, r1_r1, r2_r2, r2_r2_r1 | 1 | 3 failed, 17 passed |
| rp6-c5 | persisted_r2_r2_r1_r1, plugin_provider_r4, registry_state_determinism, rp4_pin_negatives | 1 | 2 failed, 50 passed (482 s); both fixed, see below |
| rp6-c5b (plain pytest) | rp4_pin_negatives after the re-key fix | 0 | 8 passed |
| rp6-c6r | versioning_r1, r1_r3_identity, r1_r5_semantic_identity, ec04 exact delta; row_head_freshness, mechanical_exit_gates, b6_r2_reconciliation, ec03_prod_delta_disposition, scoped_path_net_zero, repin_window; trace_x p4_anchored_registry_site, p4_r5, p4_r6 | 1 | 7 failed, 232 passed (371 s) |
| rp6-c7 | ec03_prod_delta_disposition, mechanical_exit_gates, b6_r2_reconciliation, row_head_freshness (after the LKW fix) | 0 | 126 passed |

Six of the seven c6r reds were my LKW row at the RP6 head (the gate accepted only the LKW head); fixed, c7 green. The 24 COMPAT-X files were each run once at the final pins; `rp4_pin_negatives` was rerun after its fix.
| rp6-c8 | row_head_freshness, ec03_prod_delta_disposition, pdc_x_p7_repin_delta, rp4_pin_negatives (first later-development head 19bebb820) | 1 | 6 failed, 129 passed (302 s): 5 moved pin (section 9), 1 own negative (fixed: exact comparison against the pending set plus the victim) |
| rp6-c9 | same four files (second later-development head, with #1926 and #1927) | 1 | 5 failed, 130 passed (274 s): only the moved invoker pins of section 9 |

## 7. Remaining red tests (not fixed here)

| Test | Class | Reason |
| --- | --- | --- |
| `test_ec04_compat_exact_delta_negative_controls::test_ecs_s2_01_gate_passes_on_the_unseeded_tree` | reserved decision | unexpected added shim paths (section 3) |
| `test_compat_x_deprecation_r5_p0_gates::test_r5_p0_closed_world_gate_passes_on_current_head` | reserved decision | assertion text: `shim reconciliation: unexpected added shim paths` (same members) |
| `persisted_r2_p0`: `closed_world_inventory_gate`, `mechanical_discovery_closed_world_counts`, `adversarial_l_redis_classified_passes` | product/classifier | 19 unclassified `sqlite.dml` candidates in `intergrax/memory/stores/sqlite_experience_consent_registry.py` and `sqlite_trusted_experience_store.py` (AHS-XP-03: #1793, #1837, #1891); the persisted registry needs classification, which is classifier work out of scope |
| `persisted_r2_final::test_cx_r2_final_gate_passes_on_current_head` | follows the above | report shows `r2_p0_gate=False`, `idempotency_r1_r1_gate=False` |
| `persisted_r2_r1::inventory_gate`, `persisted_r2_r1_r1::idempotency_schema_gate`, `r2_r1_continuity` | follows the above (by code reading, not isolated) | `persisted_r2_r1_inventory_gate_passes` requires `r2_p0_inventory_gate` |

## 8. Findings

- `ActivationOperation`, `ProfileActivePointer`, `ProfileVersionRecord` in `profile_mutation_store.py` are persisted payload models without a schema version; the persisted count stays 6 (classifier is Operator-reserved).
- Four hint files are not tracked in the fixture.
- #1861 (P1) changed `business_outcome_webhook_verifier`, which supersedes the TypeError note of RP4.
- `test_hosted_sync_runtime_drain.py` and `test_injected_sync_runtime_ownership.py` also carry rows.
- The persisted-store classification of the new memory stores is the open product/classifier item above.

## 9. After taking in later development (PRs 1915, 1920-1922, 1925-1927)

`development` moved twice after the base (two merge commits, no rebase). Rows and pins stay at `20d1d3815909`. The pending sets of `test_roadmap_replay_x_row_head_freshness.py` are exactly the gate output at the second head: 9 stale row heads and 18 unrowed paths, owner ECS-S2-01-RP7, causing PR in the comment of each entry (#1915, #1920, #1921, #1922, #1925, #1926, #1927). They were derived by running the gate functions. No path rowed by RP6 reappears unless it changed after the base.

COMPAT-X pins moved by development, not re-pinned (owner ECS-S2-01-RP7), both in `runtime/nexus/tools/invoker.py` (changed by #1920 and #1927):
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump_json:2375:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump:1248:2`

Red tests caused only by these pins (rp6-c9): `test_compat_x_pdc_x_p7_repin_delta.py::test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`; `test_compat_x_rp4_pin_negatives.py::test_the_pinned_exclusions_are_satisfied_by_the_inventory` and the three `test_every_rp5_exclusion_is_pinned_and_an_inventory_without_it_does_not_satisfy_the_pin` cases (promotion_authority, experience_port_adapter, business_agent_deployment). The other COMPAT-X files were not rerun at the later heads; their counters there are not measured by this record.
