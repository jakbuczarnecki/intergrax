# AHS-XP-03 trusted experience record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, task AHS-XP-03.
Base delivery: 40b23574 (PR #1793). This record covers that delivery and its acceptance fixes.

## Delivered

- Memory-owned port `TrustedExperiencePort` (`intergrax/memory/contracts/trusted_experience.py`), reference service
  `InMemoryTrustedExperienceService` and durable `SQLiteTrustedExperienceService`. Memory owns publisher grants,
  scoped retrieval (exact tenant and workspace), trust, freshness, retention, legal hold and deletion.
- ADAS adapter `PortExperienceMemory` (`experience_port_adapter.py`): publication and recall only through the port;
  references only; the archive re-corroborates every recalled reference; fail closed on refusal or Memory failure.
- LAB composition root `lab_experience_composition.py`: `compose_lab_experience`, `compose_lab_search_controller`,
  `compose_lab_w2_search_controller`. A search built through it recalls through the Memory port only.

## Acceptance fixes

1. SEVERE republication. `INSERT OR REPLACE` / dict assignment let a republished `experience_id` overwrite a record
   under legal hold or resurrect a deleted one as TRUSTED. Memory defines no versioning, so publication of an
   existing id is now refused with `ExperiencePublicationConflict` (an `ExperienceMemoryError`; the adapter maps it to
   `ExperiencePublicationDenied`). Deleted ids are tombstoned (in-memory set; SQLite table
   `trusted_experience_tombstones`) so a deleted id is never republished, also after restart. The SQLite insert is a
   single statement that cannot replace a row; nothing is written on refusal, no authorization is recorded.
2. Production path. No composition root existed (controllers were built only in tests), so
   `lab_experience_composition.py` is the single place where the experience source is chosen: the Memory port.
   Publication is disabled unless an explicit `LabPublicationConsent` bound to the identity tenant is supplied;
   the port's publisher grants still apply. Recall-only is the default.
3. "No ADAS-owned store" check hardened: the test composes the search experience and asserts that the recaller of the
   strategy, of the W2 strategy and of the composition is exactly `PortExperienceMemory` over the given port and is not
   `AdasExperienceMemory`; a source scan also shows `AdasExperienceMemory(` is constructed in no production module.
4. Confidence. The sealed ADAS evidence carries no confidence value, so the hardcoded 0.8 became the documented,
   validated (0..1) configurable default `DEFAULT_LAB_EXPERIENCE_CONFIDENCE`, set per composition via `confidence=`.
5. This record.

## Tests

- `tests/unit/memory/test_trusted_experience_port.py`: held, deleted and plain-duplicate republication (in-memory),
  composed-source check.
- `tests/unit/memory/test_sqlite_trusted_experience_store.py`: held, deleted (across restart), plain duplicate (SQLite).
- `tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py`: a production-composed search
  recalls a counterexample through the Memory port and abstains; recall-only default publishes nothing; consent must be
  explicit and tenant-bound; confidence configurable and validated.
- Gates: `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py` (SQLite touchpoint registry).

## Memory owner acceptance at a SHA

Superseded by the section "Owner acceptance" below, which binds the acceptance to the merge commit of PR #1891.

The Memory owner accepts, at the merge SHA of this change: the port contract and the refusal semantics
(no versioning; an existing or deleted id is never republished), the tombstone table in the SQLite store, and the
state classification of the new store. Acceptance is the owner's act and is not claimed here.

## W7D-7 consent enforcement (LAB only)

The Operator consent (`AHS_XP_03_W7D7_LAB_CONSENT_RECORD.md`, PR #1873) covers limited use and publication in the
isolated LAB environment only. An independent review found the code did not enforce that limit. Now it does:

1. Workspace. The consent workspace is compared with the objective workspace at every publication
   (`ExperiencePublicationGrant.assert_active`); a mismatch refuses and nothing reaches Memory.
2. Controller. `AdasPublicationSettings` requires a `grant` that only a Memory consent registry issues (the grant
   constructor refuses any other caller); `AgentDesignSearchController` accepts only `AdasPublicationSettings`.
   Publication cannot be switched on without a recorded consent.
3. Recorded consent. A `LabPublicationConsent` is a reference only. `compose_lab_experience` needs a
   `consent_registry` (Memory-owned, no new vendor: `InMemoryExperienceConsentRegistry`,
   `SQLiteExperienceConsentRegistry`, owner factory `build_experience_consent_registry`) that holds the Operator's
   recorded consent for the exact tenant and workspace. An unrecorded reference is refused. `revoke` withdraws it:
   the issued grant is re-checked on every publication, so a revoked consent refuses at once, also for a composition
   built before the revocation; a revoked reference is never reinstated.
4. LAB only. `INTERGRAX_ENV=dev` is the platform default (scaffold, compose, `settings_loader`), so it is not an
   isolated LAB. LAB needs the dedicated marker `INTERGRAX_ADAS_LAB=1` together with `INTERGRAX_ENV=dev`; every
   other case (unset, `dev` alone, `stage`, `prod`, the marker with a non-`dev` environment) is production and
   fails closed. Recording a consent, issuing or re-checking a grant, publishing, and Memory's LAB-only filtering
   all use this marker. ADAS publishes `lab_only=True` records; Memory returns a LAB-only record only when its own
   marker says LAB (a consumer cannot claim LAB), so non-LAB consumers receive none.
5. Low. `granted_at` of a `PublicationAuthorization` comes from the Memory service clock, not from the publisher's
   `observed_at`. `SQLiteTrustedExperienceService` guards its shared connection with one lock. Retention expiry
   is judged on Memory's own clock as well as the consumer `reference_time`, so an earlier consumer time cannot
   revive an expired record.
6. Issuer bypass. `ExperiencePublicationGrant` and `AdasPublicationSettings` refuse subclasses
   (`__init_subclass__`), and the controller checks the exact type, not `isinstance`.

Still not covered: production use. No caller in the repository records a consent or supplies one.

## Tests (W7D-7 enforcement)

- `tests/unit/memory/test_experience_consent_registry.py`: marker fails closed, record, scope, revoke, no reinstatement,
  unforgeable grant, production refusal, SQLite persistence and factory, Memory clock, LAB-only filtering, concurrent
  use of the shared connection.
- `test_experience_port_integration.py`: workspace mismatch, revoked, unrecorded and non-LAB refusals; LAB-only
  records hidden and unpublishable in production.
- Marker (dev alone refused, prod with the marker refused, both allowed), subclass refusal and Memory-clock expiry are in
  `test_experience_consent_registry.py`.
- `test_search_controller_gaps.py`: publication cannot be enabled without a Memory-issued grant.

## Owner acceptance

The Operator, as Memory owner, accepted this change on condition of independent verification. The acceptance is bound
to the merge commit of PR #1891: `532dd7ae7314185304e7a3570145353b3f6c462f`.

The condition is met: the independent re-review of `d72ebadd` (the reviewed head of PR #1891) returned
PASS_WITH_FINDINGS and all its findings are closed. This is an acceptance, not a qualification PASS; none is claimed.

## Pending

No qualification PASS is claimed. Wiring a recorded consent into a specific composition is a separate change.
