# Architecture Reopen Record - LONG_RUNNING

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0006. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: Persistence contracts and recovery ownership change.

Change: Checkpoint, schedule and uncertain-reconciliation contracts take a tenant; stores filter by it; scheduler and recurrence refuse foreign-tenant rows; PostgreSQL creates its schema before use.

Surfaces: Persistence contract semantics; recovery ownership; composition roots. Exactly these 9 held paths; `intergrax/runtime/execution` is not among them.

- `applications/lab_application/host/factory.py`
- `intergrax/applications/_shared/harness_host_auxiliary_wiring.py`
- `intergrax/runtime/long_running/persistence_contract.py`
- `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py`
- `intergrax/runtime/long_running/scheduled_resume.py`
- `intergrax/runtime/long_running/scheduler.py`
- `intergrax/runtime/long_running/store.py`
- `intergrax/runtime/long_running/uncertain_reconciler.py`
- `intergrax/runtime/long_running/wiring.py`

## Affected invariants

INV-5, INV-7, INV-8; REL-3, REL-4. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: A host bound to one tenant could list, claim, cancel or recover rows of another.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Separate store per tenant: rejected, deployment burden and not enforced by the contract. (b) Filter after reading: rejected, claims already taken. (c) Tenant in the contract and the query: chosen.

## Compatibility and migration

Contract signatures change, so third-party stores must be updated. PostgreSQL rows left in the `public` schema are only reported by a warning.

## Recertification scope

Gate families 6, 5, 13 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Both checkpoint stores, including the PostgreSQL one against a real server.

Existing check: AI sessions. SCH check: NOT CONFIRMED for the full intent at `4f4247d8df`. SCH2 check: CONFIRMED WITH FINDINGS at `807539b774`. FIXB check at `0af3d3b426`.

Open: `harness_host_auxiliary_wiring.py`, `postgresql_task_checkpoint_store.py`, `scheduler.py`, `uncertain_reconciler.py` changed after every checked revision. Handling of existing rows in the PostgreSQL `public` schema is only a warning.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.
