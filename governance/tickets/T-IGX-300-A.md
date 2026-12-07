# T-IGX-300-A: Close the AHE-W6 promotion gaps left by PR 1114

Mandate: governance/mandates/M-004.yaml
Implementer session: local_2254d3af-9556-41f6-ab62-225df4c8769c

## Scope

Gaps reported with T-IGX-291-A (PR 1114): candidate deployment state in the ADAS archive, durable
approvals and promotion state, workspace dimension on the active pointer, automatic rollback
trigger, registration modes A and E, typed Governance and Evaluation/Execution evidence ports.
No production activation and no other owner's authority. `search_controller.py` is not changed.

## Lifecycle state

in_progress

## Write set

- `intergrax/runtime/adaptive/profile_pointer_store.py`
- `intergrax/runtime/adaptive/profile_mutation_store.py`
- `intergrax/runtime/adaptive/agent_design_search/archive.py`
- `intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_registration.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_rollback_monitor.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w6_gap_closure.py`
- `governance/tickets/T-IGX-300-A.md`

## Design

- Deployment state (shadow, canary, promoted, retired) is a separate append-only archive log.
  Candidate snapshots, sealed bundles and request identity are unchanged.
- ADAS promotion writes a workspace override of the active pointer in a new table. The tenant
  pointer and its stored payload are unchanged, and no shared version is retired.
- Order of one operation: pointer or version effect, registration, deployment state, journal
  commit. Each write is idempotent per operation, so replay reconciles a crash.
- Approvals are immutable durable records with permanent revocation, written only by a Governance
  adapter. The default authority still denies.
- The rollback monitor has no default thresholds, treats unmeasured values as no breach, and rolls
  back only through the bridge authorization boundary.

## Residuals (need an owner)

- Host profile resolution does not read workspace overrides and nothing calls `route_canary`.
- The ADAS registration is not connected to the canonical agent registry.
- Production Governance, Evaluation and Execution adapters and the health source are not wired;
  no host schedules the rollback monitor.
- A rolled-back workspace stays pinned to its baseline version, so a later tenant-wide apply does
  not reach it.
- No operator release of a stuck pending operation.
- Existing on `development`, outside this ticket: the STATE-X closed-world gate reports
  `agent_design_search/sqlite_experience_store.py` as an unclassified durable mechanism.
- EBH-5 SQLite accountability (`test_ebh_5_proof_integrity_gates.py`,
  `test_ebh_5_l2_integrity_gates.py`) already fails for five files not in this change;
  `promotion_approvals.py` and `promotion_registration.py` add two entries. The annex registry is
  in `tests/qualification/ebh_5/`, outside the mandate paths.

## Verification

- `uv run pytest tests/unit/runtime/adaptive tests/integration/runtime/adaptive
  tests/acceptance/adaptive` with the adaptive application, debug router and two architecture
  tests: 911 passed; after merging `development`, unit and integration adaptive: 804 passed.
- EBH-5 gates above: 22 passed, 2 failed (listed under residuals).
- `uv run ruff check` and `ruff format` on the write set: clean.

## Review

Pending.
