# T-IGX-300-A: Close the AHE-W6 promotion gaps left by PR 1114

Mandate: governance/mandates/M-004.yaml
Implementer session: local_2254d3af-9556-41f6-ab62-225df4c8769c

## Scope

Gaps reported with T-IGX-291-A (PR 1114): candidate deployment state in the ADAS archive, durable
approvals and promotion state, workspace dimension on the active pointer, automatic rollback
trigger, registration modes A and E, typed Governance and Evaluation/Execution evidence ports.
No production activation and no other owner's authority. `search_controller.py` is not changed.

## Lifecycle state

quality_gate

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
- `tests/unit/runtime/adaptive/agent_design_search/test_w6_legacy_data.py`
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
- After a later activation is rolled back, the pointer names it as previous, so the earlier
  activation is refused by the lineage check; this needs pointer history.
- A tenant-wide rollback drafts a version that another workspace override still names as
  previous.
- Existing on `development`, outside this ticket: the STATE-X closed-world gate reports
  `agent_design_search/sqlite_experience_store.py` as an unclassified durable mechanism.

## Verification

- `uv run pytest tests/unit/runtime/adaptive tests/integration/runtime/adaptive
  tests/acceptance/adaptive` with the adaptive application, debug router and two architecture
  tests: 911 passed.
- `uv run ruff check` and `ruff format` on the write set: clean.
- Review fixes: `uv run pytest tests/unit/runtime/adaptive tests/integration/runtime/adaptive`:
  829 passed.

## Review

PR 1131 (head 4a823e0bc) was merged before its review ended. Verdict: FAIL, fixed in a follow-up PR.

- B1: stages run before deployment states existed are backfilled; a new shadow restarts the cycle.
- B2: an activation without a workspace override is rolled back tenant-wide, as it was applied.
- N1: a workspace rollback reactivates a retired version it returns to.
- N2: a superseded pending rollback is reconciled without overriding the later registration, and a
  registration rollback restores the candidate by version.
- N3: the bridge requires a registration store.

PR 1138 at 8c95e2648: FAIL. Fixed: a superseded rollback now needs proof that its effect was
applied, and a tenant rollback accepts an already active previous version.

Review of the fixes: pending.

Review: PASS @ 9181b73033a8fbc700f0fe474a3e579c5aa04cd5
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
