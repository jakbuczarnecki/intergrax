# Architecture Reopen Record - SKILL_REGISTRY

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0011. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0011 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0011 must be regenerated at the final candidate; they were not regenerated here.

## Trigger and scoped surface

Trigger: The plugin contract framework row is Class C for framework behaviour; whether this is only a hardening is ambiguous, so C.

Change: Registering a bundle that removes skills is refused and the registry is restored.

Surfaces: Plugin contract framework. Exactly these 1 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/skills/registry/factory.py`

## Affected invariants

INV-5, INV-6; REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: A bundle could silently remove skills registered by another owner.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Allow removal of listed skills: rejected; finding F5 of the earlier check is closed in `intergrax/skills/registry/factory.py`. (b) Refuse every removal: chosen.

## Compatibility and migration

Bundles that removed, replaced or added skills outside their manifest now fail to register. No data migration.

Installer texts: `MIGRATION_AND_ROLLBACK.md` C-M12.

## Recertification scope

Gate families 11 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Plugin architecture gates.

Existing check: AI sessions. FIXB check (`0af3d3b426`, finding F5 LOW) and FIXC check (`f0c15b6a1f`); the file is identical to a checked revision.

Open: Plugin gate run at the publication revision.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged.
