# Architecture Reopen Record - LONG_RUNNING

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0007. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0007 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0007 must be regenerated at the final candidate; they were not regenerated here.

## Trigger and scoped surface

Trigger: Persistence contracts and recovery ownership change; the debug surface that product hosts mount changes its status codes and response fields.

Change: Checkpoint, schedule and uncertain-reconciliation contracts take a tenant; stores filter by it; scheduler and recurrence refuse foreign-tenant rows; PostgreSQL creates its schema before use (also for the decision checkpoint store); checkpoint restore and resume conflicts are reported as 409 with a redacted snapshot error.

Surfaces: Persistence contract semantics; recovery ownership; composition roots. Exactly these 14 held paths; `intergrax/runtime/execution` is not among them.

- `applications/lab_application/host/factory.py`
- `intergrax/applications/_shared/harness_host_auxiliary_wiring.py`
- `intergrax/debug/models.py`
- `intergrax/debug/progress_service.py`
- `intergrax/debug/router.py`
- `intergrax/runtime/long_running/checkpoint_resume_validation.py`
- `intergrax/runtime/long_running/persistence_contract.py`
- `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py`
- `intergrax/runtime/long_running/scheduled_resume.py`
- `intergrax/runtime/long_running/scheduler.py`
- `intergrax/runtime/long_running/store.py`
- `intergrax/runtime/long_running/uncertain_reconciler.py`
- `intergrax/runtime/long_running/wiring.py`
- `intergrax/runtime/persistence/postgresql_opens.py`

## Affected invariants

INV-3, INV-5, INV-7, INV-8; REL-3, REL-4, REL-6. Assessment for INV-3 and REL-6: terminal records left in the `public` schema would not be read and a finished task could run again; the start refusal of ECS-S5-42-FIXW is meant to close this and must be checked after its merge. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: A host bound to one tenant could list, claim, cancel or recover rows of another.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Separate store per tenant: rejected, deployment burden and not enforced by the contract. (b) Filter after reading: rejected, claims already taken. (c) Tenant in the contract and the query: chosen.

## Compatibility and migration

Contract signatures gain a tenant parameter. Only a store used by a host bound to a tenant must accept it (`require_tenant_filter`); an unbound host works with an unchanged third-party store.

PostgreSQL creates its configured schema. Rows left in `public` are not read; opening the task checkpoint store refuses to start while they remain, unless explicitly acknowledged (ECS-S5-42-FIXW). A bound scheduler logs the count of due rows outside its tenant (ECS-S5-42-FIXW).

The debug surface returns 409 for three checkpoint errors that were server errors, and the task progress response gains two fields; that response model has no version field.

Installer texts: `MIGRATION_AND_ROLLBACK.md` A-6.6, A-6.7, A-6.10, C-M13.

## Recertification scope

Gate families 6, 5, 13, 10 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Both checkpoint stores, including the PostgreSQL one against a real server.

Existing check: AI sessions. SCH check: NOT CONFIRMED for the full intent at `4f4247d8df`. SCH2 check: CONFIRMED WITH FINDINGS at `807539b774`. FIXB check at `0af3d3b426`.

Open: `harness_host_auxiliary_wiring.py`, `postgresql_task_checkpoint_store.py`, `scheduler.py`, `uncertain_reconciler.py` changed after every checked revision. The handling of existing rows in the PostgreSQL `public` schema must be checked after ECS-S5-42-FIXW merges.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. A code revert is not enough for PostgreSQL: if rows were written to the configured schema while old rows stayed in `public`, stop all workers and merge them back first; tables moved with `SET SCHEMA` are found by `G2` (A-6.7). Rows a bound scheduler left `PENDING` become visible again and overdue ones fire at once.
