# Architecture Reopen Record - LEGAL_HOST

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0004. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: Identity and authorization behaviour of a serving surface changes and calls accepted before are refused.

Change: The authenticated caller's tenant and user override the request body; a missing tenant is 403 and a conflict 400; the model provider no longer defaults to a vendor.

Surfaces: Identity authority; production composition roots; provider neutrality. Exactly these 9 held paths; `intergrax/runtime/execution` is not among them.

- `applications/legal_application/.env.example`
- `applications/legal_application/docs/BUILD_AND_DEPLOY.md`
- `applications/legal_application/host/settings.py`
- `applications/legal_application/host/wiring.py`
- `applications/legal_application/serving/fastapi_router.py`
- `applications/legal_application/serving/runtime_bridge.py`
- `applications/legal_application/tests/host/test_legal_llm_selection.py`
- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`

## Affected invariants

INV-2, INV-5, INV-8. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: The request body could name a tenant and user other than the authenticated caller.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Keep the body and log mismatches: rejected. (b) Refuse the body fields entirely: rejected, breaks compatible clients. (c) Authenticated identity wins, conflicts refused: chosen.

## Compatibility and migration

Clients sending a conflicting identity get 400; callers without a tenant get 403. Deployments relying on the default model provider must set it.

## Recertification scope

Gate families 8, 13, 12 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Legal application serving and host tests.

Existing check: AI sessions. FIXB, FIXC, FIXD and FIXF checks; every product file is identical to a checked revision.

Open: Gate runs at the publication revision.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.
