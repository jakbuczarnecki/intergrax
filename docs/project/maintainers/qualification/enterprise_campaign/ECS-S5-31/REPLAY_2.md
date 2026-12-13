# ECS-S5-31-RR: replay 2 (ROADMAP-REPLAY-X, PDC-X units) and bindings correction

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-31, goal item ECS-S5-31-RR).
- Revision of the replay: `3b6cfd043e6c9dada58194223d0c5883e45b07fe` (HEAD of branch `ecs-s5-31-rr` at the start, equals `origin/development`
  fetched at the start; clean tree at the start; the later edits are under `ECS-S5-31/` only and no replayed file reads them).
- Environment: original Windows, `uv run`, no xdist, about 11 GB free RAM. Produced by the implementer; not an independent verification.
- No goal exists in this session, so the run was not claimed or recorded through `igx_goal`; this file is its record.

## Command and result

```text
uv run python scripts/hooks/igx_bounded.py run --name s531rr --limit 1800 -- uv run pytest
  tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_b6_r2_reconciliation.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_closure_counter_integrity.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_repin_window.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py
  tests/unit/governance/test_pdc_x_inventory.py
  tests/unit/governance/test_pdc_x_requirements.py
  tests/unit/governance/test_pdc_x_wbs.py
  -v -rs
```

Exit code **1**: 114 collected, **109 passed, 5 failed**, 0 errors, 0 skipped; pytest 60.16 s, wrapper 72.2 s. The first call had to build
the worktree `.venv` (13 s); there was one run, no repeat.

| File | Tests | Result |
|---|---|---|
| `test_ec03_prod_delta_disposition.py` | 35 | passed |
| `test_roadmap_replay_x_b6_r2_reconciliation.py` | 8 | 6 passed, **2 failed** |
| `test_roadmap_replay_x_closure_counter_integrity.py` | 8 | passed |
| `test_roadmap_replay_x_mechanical_exit_gates.py` | 16 | 13 passed, **3 failed** |
| `test_roadmap_replay_x_repin_window.py` | 10 | passed |
| `test_roadmap_replay_x_scoped_path_net_zero.py` | 8 | passed |
| `test_pdc_x_inventory.py` | 11 | passed |
| `test_pdc_x_requirements.py` | 12 | passed |
| `test_pdc_x_wbs.py` | 6 | passed |

Failed tests:

1. `test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_prod_delta_empty_since_dup_x`: unscoped production paths since the
   repin base `4cc2afcb9`.
2. `...::test_replay_x_closure_counters_computed`: `historical_evidence_invalidated_by_later_changes` is 2, expected 0.
3. `...::test_replay_x_b6_r2_reconciliation_zero`: `ecap_counter_vs_mechanical:historical_evidence_invalidated_by_later_changes:0!=2`
   and `ecap_counter_vs_mechanical:vendor_neutrality_replay_failures:0!=1`.
4. `test_roadmap_replay_x_b6_r2_reconciliation.py::test_r2_reconciliation_clean_at_head`: same two violations.
5. `...::test_r2_ecap_counter_matches_mechanical_counters`: same two violations.

These are the same five tests that `ECS-S2-01/REPIN_5.md` section 7 reports red at `564af5d48` (+ RP5 commits `213e1e0b0`). **The
replay gate is still red.** No rows were added, no test was changed, no ledger or pin was touched.

## Exact path set (gate's own measure) and owners

The exit-gate test stops at the first root with an unscoped path (`intergrax`). The full set was recomputed by a probe script
(`.tmp/session/s531rr/probe.py`, not committed; same `git diff --name-only 4cc2afcb9..HEAD -- <root>` minus
`REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS`; one run, exit 0): **35 paths**, 28 under `intergrax`, 0 under `agents`, 7 under `applications`.
The owner is the task named in the subject of the path's last-change commit (`git log -1`); it is the task that has to add the row.

| Last-change commit | Owner | Paths |
|---|---|---|
| `835dadafe` (#1831) | AFS-W2-08-P56 | `intergrax/applications/_shared/agent_runtime_governance_wiring.py`, `intergrax/contracts/agent_runtime_governance.py`, `intergrax/runtime/agent_governance/capability_resolver.py`, `intergrax/runtime/registry/agent_registry_read_view.py` |
| `fcc47d376` (#1810) | AFS-W2-03-P12 (REPIN_5 names AFS-W2-08-P53 as the ARCH-FREEZE owner of the #1810 paths) | `intergrax/applications/_shared/profile_resolution/{activation_store,persistence,wiring}.py`, `intergrax/integrations/contracts/document_store_process_durability.py`, `intergrax/integrations/providers/document_store/{cassandra,mongodb}/adapter.py`, `applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py` |
| `e41cc9058` (#1824) | AFS-W2-08-P50 | `intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py`, `intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py`, `intergrax/runtime/execution/{certified_internal_harness_governance_identity,compensation_side_effect,qualified_capability_execution_composition}.py` |
| `564af5d48` (#1830) | AFS-W2-08-P57 | `intergrax/contracts/execution_reconstruction_policy_provenance.py`, `intergrax/runtime/observability/reconstruction/{bundleless_policy_decisions,policy_provenance_projection}.py` |
| `8ce6083d8` (#1813) | AFS-W2-09-R2 | `intergrax/distributed/providers/redis_idempotency_store.py` |
| `5bcf3eadd` (#1825) | AFS-W2-08-P49 | `applications/legal_application/tests/legal_ac3_projection.py`, `applications/local_workspace_application/tests/host/{test_lkw_background_canonical_execution,test_lkw_ingest_report_retention,test_local_workspace_tool_wiring,test_strict_host_boot,test_strict_host_protections}.py` |
| `67b261562` (#1842) | AHS-XP-02 | `intergrax/llm_adapters/base/usage_log.py`, `intergrax/runtime/execution/budget/{execution_usage_records,owner_accounting_factory,price_table,sqlite_accounting_store}.py` |
| `577e62b78` (#1837) | AHS-XP-03 | `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py` |
| `3b6cfd043` (#1835) | AHS-XP-01 | `intergrax/runtime/execution/root_execution_production_composition.py` |
| `a473a6c87` (#1796) | AHS-XP-07 | `intergrax/runtime/governance/contracts/stage_approval.py`, `intergrax/runtime/governance/sqlite_stage_approval_store.py` |

The full list is in `REQUALIFICATION_BINDINGS.json` (`unscoped_production_paths_at_head`). The 10 paths that part 1 listed (nexus and
local workspace hosting) are no longer unscoped at this revision. This probe lists paths without a row in the scoped set; it does not
list the stale row heads that REPIN_5 section 7 also names, and it does not list `memory/*` and `relational_store` paths that REPIN_5
names as stale-head items (those are a different gate, `test_roadmap_replay_x_row_head_freshness.py`, which is not in this item's file list).

## `all_counters()` at `3b6cfd043`

From `tests/qualification/roadmap_replay_x/_closure_counters.py` (probe script, one run, exit 0):

| Counter | Value | Denominator |
|---|---|---|
| reopened_historical_stages | 0 | mandatory_parent_ledger_rows=26 |
| unresolved_replay_blockers | 0 | register_rows=0 (vacuous: B6) |
| roadmap_drift | 0 | section 3 table, 3.0.x, section 5 active stage strings |
| historical_evidence_invalidated_by_later_changes | **2** | prod paths since DUP-X acceptance minus replay L2 scoped dispositions |
| unclassified_replay_findings | 0 | section 5 ledger rows=244 plus inventories |
| vendor_neutrality_replay_failures | **1** | 7 VBN artifacts plus `ebh_6/_findings_register.py` at HEAD |

Two counters are not 0. Which paths or artifacts make up the 2 and the 1 was not traced here (no gate code was read or changed).

## Bindings test

`uv run pytest tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py -v -rs`, once after the edits
to `REQUALIFICATION_BINDINGS.json` and `.md` (uncommitted tree at `3b6cfd043`): exit 0, 3 passed in 0.86 s. The test file was not changed.
It checks 17 rows with the classification classes, the owner or exact blocker per FULL row and that quotes and AFS ids resolve. I did not
run the test before my edits, so I make no claim about its state at `3b6cfd043`.

## What this shows and does not show

Shows: at `3b6cfd043` the 6 ROADMAP-REPLAY-X gate files give exit 1 with 5 failures (35 unscoped production paths, 2 counters not 0);
the 3 PDC-X unit files (inventory, requirements, WBS) pass (29 tests). Does not show: a PDC-X requalification (those are three
unit files of the PDC-X inventory, not `tests/qualification/pdc_x`, which was not run), a ROADMAP-REPLAY-X requalification, PT-Q05 or
PT-Q13 (not run, not rerun), anything about the other 15 FULL surfaces, or independence. No PASS is claimed for any surface.

## Acceptance per clause (ECS-S5-31 goal)

| Clause | Status |
|---|---|
| Every TARGETED_REPLAY surface has a replay with exit code on an identified revision | Not applicable in the corrected classification (0 TARGETED_REPLAY). The three surfaces that part 1 treated so are FULL: DUP-X has its part-1 first-step replay (`REPLAY_1.md`, exit 0 at `cee8531e6`, 32 passed), ROADMAP-REPLAY-X and PDC-X units were run here (exit 1, 109 passed, 5 failed, `3b6cfd043`). **Met** as stated for the replays that exist; **not met** as a pass for ROADMAP-REPLAY-X (red) |
| Every FULL_REQUAL_REQUIRED surface names its owner task or an exact blocker | **Met in the record** for 17 of 17 (binding table and consolidated blocker table; 10 bound to AFS tasks (ROADMAP-REPLAY-X with an exact blocker besides), 4 rows-bound with surface blockers (CONFIG-X, GOV-X, CTRL-X, COMPAT-X), EBH-5/6/7 partly bound, SKILL-X and PDC-X exact blockers; checked by the bindings test, 3 passed). The owner of a blocker is a role (ARCH-FREEZE program owner, Operator), not a named person; no owner task was invented |
| V2-4: owner or exact blocker for SKILL-X, CONFIG-X, GOV-X, CTRL-X, EBH-5, EBH-6, PDC-X and one consolidated table | **Met** (`REQUALIFICATION_BINDINGS.md`, consolidated blocker table; JSON blocker objects) |
| Stale texts refreshed (SKILL-X, TOOL-LIFE-X, DIST-SCALE-X, COMPAT-X) | **Met**; DIST-SCALE-X cited from open PR 1844, not as merged |
| A2-030 c replay at HEAD, red state recorded with path set, owning commit and owner | **Met as a record**; the replay itself is **red** (not met as a pass) |
| Carried blockers B1-B6 and A2-030 a-d updated | **Met** (table in `REQUALIFICATION_BINDINGS.md`; B1 changed, B3 counters given; B2, B4, B5, B6 open; a, b, d unchanged blockers, c red) |

Open and not repaired by this item (forbidden scope): rows for the 35 paths, the two counters, B6, PT-PB, the surface-verdict tasks
and the Operator-mode runs (`tests/qualification/pdc_x`, `tests/qualification/ebh_7`).
