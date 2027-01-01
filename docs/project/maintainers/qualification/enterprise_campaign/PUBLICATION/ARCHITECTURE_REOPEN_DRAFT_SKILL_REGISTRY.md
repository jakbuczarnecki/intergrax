# Architecture Reopen Record - SKILL_REGISTRY

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0010. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: The plugin contract framework row is Class C for framework behaviour; whether this is only a hardening is ambiguous, so C.

Change: Registering a bundle that removes skills is refused and the registry is restored.

Surfaces: Plugin contract framework. Exactly these 1 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/skills/registry/factory.py`

## Affected invariants

INV-5, INV-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: A bundle could silently remove skills registered by another owner.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Allow removal of listed skills (finding F5): open. (b) Refuse every removal: chosen.

## Compatibility and migration

Bundles that removed skills now fail to register. No data migration.

## Recertification scope

Gate families 11 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Plugin architecture gates.

Existing check: AI sessions. FIXB check (`0af3d3b426`, finding F5 LOW) and FIXC check (`f0c15b6a1f`); the file is identical to a checked revision.

Open: Plugin gate run at the publication revision.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.
