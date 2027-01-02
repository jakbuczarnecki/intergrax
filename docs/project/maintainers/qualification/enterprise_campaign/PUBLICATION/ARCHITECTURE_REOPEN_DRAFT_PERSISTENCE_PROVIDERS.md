# Architecture Reopen Record - PERSISTENCE_PROVIDERS

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0010. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0010 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0010 must be regenerated at the final candidate; they were not regenerated here.

## Trigger and scoped surface

Trigger: the DynamoDB stored item format and the expiry behaviour change, and it cannot be shown from the code that persistence contract semantics are unchanged: expired items are no longer returned, and `G2` misreads items written with tagged floats. The fail-safe rule gives Class C. One group has one class, so the PostgreSQL provider files carry it too, although audit A judged provider changes Class B in general.

Change: DynamoDB stores integral floats tagged, writes `expires_at` and `write_id`, skips expired items and pages by key; PostgreSQL pushes queries down to SQL, adds a row-key index for new tables, can reuse idle connections, takes keepalives and an optional statement timeout, and creates a schema under a lock.

Surfaces: Persistence provider implementation; persistence contract semantics (in doubt). Exactly these 7 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/integrations/_shared/document_store_query_support.py`
- `intergrax/integrations/_shared/p2/clients.py`
- `intergrax/integrations/_shared/p2/factories.py`
- `intergrax/integrations/providers/document_store/postgresql/bundle.py`
- `intergrax/integrations/providers/document_store/postgresql/client.py`
- `intergrax/integrations/providers/relational_store/postgresql/config.py`
- `intergrax/integrations/providers/relational_store/postgresql/session.py`

## Affected invariants

INV-5, INV-7; REL-4, REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: the providers lost float and integer distinctions, ignored time-to-live, read whole partitions to page and opened a connection for every operation.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Keep the old DynamoDB format: rejected, values do not round-trip. (b) Write a second format behind a switch: rejected, two behaviours for one contract. (c) Tagged format that the new code reads together with the old one: chosen.

## Compatibility and migration

The new code reads both DynamoDB forms; `G2` does not read the new one. All readers of a table are upgraded together. Existing PostgreSQL tables do not get the new index. A version marker for the stored item format was not found.

Installer texts: `MIGRATION_AND_ROLLBACK.md` A-6.8, A-6.9.

## Recertification scope

Gate families 6, 12 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: both providers against real servers at the publication revision, under the Operator's environment rules.

Existing check: AI sessions. FIXH (`59c9700b83`), FIXM (`b2ffb31304`), FIXO check of PGC (`e31f284a23`, reading only), audit A (`INDEPENDENT_AUDIT_A.md`, reading only).

Open: the conditional write contract compares key and data only; the reviewer must confirm that `write_id` and `expires_at` keep that meaning. Compatibility of existing DynamoDB tables was not tested by this package.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. Before a revert, rewrite DynamoDB items with tagged floats and delete expired items (A-6.9). The PostgreSQL index can stay.
