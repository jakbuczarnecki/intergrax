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

The Memory owner accepts, at the merge SHA of this change: the port contract and the refusal semantics
(no versioning; an existing or deleted id is never republished), the tombstone table in the SQLite store, and the
state classification of the new store. Acceptance is the owner's act and is not claimed here.

## Pending

W7D-7 consent for LAB publication is still pending. Until it is granted no caller supplies a `LabPublicationConsent`;
LAB publication stays disabled and the composed search is recall-only. No qualification PASS is claimed.
