# AHS-XP-03 / W7D-7: LAB publication consent record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, task AHS-XP-03.
Related record: `AHS_XP_03_TRUSTED_EXPERIENCE_RECORD.md` ("Pending": W7D-7 consent for LAB publication).

This file records the Operator's consent W7D-7. It changes no code and no status in any register. The Operator decided in chat on 2026-12-13 as Operator, Architect and owner of the Execution, Memory, AHI and Governance domains; the decision is recorded here as a labelled English rendering.

## Consent

- Granted: limited use and publication of qualified experiences, only in the isolated LAB environment.
- Not granted: production use. Production use of experience, and production activation, stay prohibited.

## Preserved (not weakened by the consent)

- Publisher authorization: the Memory port's publisher grants still apply to every publication. The consent does not replace them.
- Tenant and workspace isolation: retrieval stays scoped to the exact tenant and workspace.
- Revocability of the consent.
- Retention, legal hold and deletion as owned by Memory (no republication of an existing or deleted experience id).

## How the code expresses the consent

`intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py`:

- The consent is the frozen value `LabPublicationConsent(consent_ref, tenant_id, workspace_id)`. All three fields must be non-empty, otherwise construction fails.
- `compose_lab_experience(..., publication_consent=None)` is recall-only by default. Publication is enabled only when a `LabPublicationConsent` is passed explicitly, and it is refused with `ValueError` if the consent tenant differs from the identity tenant.
- Even with a consent, the Memory port applies its own publisher grants.
- Publication needs a grant issued by the Memory consent registry for a recorded consent, not the consent value alone: `LabPublicationConsent` is a reference that authorizes nothing by itself (details in `AHS_XP_03_TRUSTED_EXPERIENCE_RECORD.md`, "W7D-7 consent enforcement").
- LAB means `INTERGRAX_ADAS_LAB=1` together with `INTERGRAX_ENV=dev`; any other environment is refused.

## Binding: tenant and workspace

- A consent applies to exactly one tenant and one workspace, those named in `tenant_id` and `workspace_id` of the `LabPublicationConsent`, and is identified by its `consent_ref`.
- The tenant must equal the tenant of the `RequestIdentity` of the composed search. A consent for one tenant and workspace is no consent for another.
- The code checks the tenant against the identity and, at every publication, the consent workspace against the objective workspace. Superseded detail: see "W7D-7 consent enforcement" in `AHS_XP_03_TRUSTED_EXPERIENCE_RECORD.md` (recorded consent in a Memory registry, LAB marker, revocation re-checked at each publication).

## Revocation

- Revocation is withdrawal of the consent in the Memory consent registry (`revoke`). A revoked consent refuses further publication at once, also for a composition built earlier.
- Revocation applies to the consent identified by its `consent_ref`, for its tenant and workspace. It is never reinstated.
- Revocation does not itself delete experiences already published. Their retention, legal hold and deletion follow the Memory port.

## Effect on the pending item

The "Pending" item in `AHS_XP_03_TRUSTED_EXPERIENCE_RECORD.md` is answered by this record for LAB only. No caller in the repository supplies a `LabPublicationConsent` as a result of it: wiring a consent in a specific composition is a separate change. No qualification PASS is claimed.
