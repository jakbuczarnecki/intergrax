# Architecture Reopen Record - TOOL_EFFECT

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0013. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `FREEZE_HOLD`. In that phase no exception record is valid: a needed held change is an escalation to the Operator and, if accepted, a new `G2`. This record can be used only after an Operator decision (phase change to `POST_FREEZE`, or a new `G2`). The inventory, the path list and the blob hashes of exception record draft HPX-0013 must be regenerated at the final candidate.

## Trigger and scoped surface

Trigger: Execution, retry and recovery ownership and effect certainty.

Change: The tool invoker releases an idempotency claim when nothing was submitted and reports effect certainty from an admission boundary; a redrive is treated as possibly effective; a retired claim is not swapped.

Surfaces: Retry ownership; recovery ownership; execution lifecycle; reliability contracts. Exactly these 1 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/runtime/nexus/tools/invoker.py`

## Affected invariants

INV-2, INV-3, INV-4; REL-1, REL-2, REL-3, REL-4, REL-6. Assessment for REL-4: persistence ownership does not change; the invoker settles claims through the existing idempotency coordinator. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Claims stayed held or effects were reported with the wrong certainty when nothing had been submitted.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Keep every failed claim held: rejected, blocks safe retry. (b) Release on any exception: rejected, can repeat an external effect. (c) Release only when the admission boundary shows nothing was submitted: chosen.

## Compatibility and migration

No stored format change identified. Outcome codes and certainty differ for some failures; consumers that match them must be checked. A call cancelled or past its deadline before submit releases its key (ECS-S5-42-FIXX).

Installer texts: `MIGRATION_AND_ROLLBACK.md` C-M6.

## Recertification scope

Gate families 4, 5, 10 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Both idempotency store implementations.

Existing check: AI sessions. `ECS-S5-42/INDEPENDENT_DELTA_D01_TSG.md` (joined head `0cc58f6d1c`): TSD-4 partly closed. `ECS-S5-42/INDEPENDENT_DELTA_TSH.md` (`a19fbfdce3`): D1, D2, TSD-4 VERIFIED. The invoker blob is identical to one checked revision.

Open: Frozen retry and recovery gate runs at the publication revision. The invoker reads `canonical_identity` with `getattr`; the audit should confirm this is not the dispatch the policy forbids.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. Drain running tool calls and resolve uncertain entries first.
