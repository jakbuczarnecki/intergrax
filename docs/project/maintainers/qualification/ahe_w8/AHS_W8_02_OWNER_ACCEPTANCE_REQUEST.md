# AHS-W8-02 owner acceptance request: Intergrax Intelligence

**Specification:** `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, task AHS-W8-02.
**Addressee:** Intergrax Intelligence program owner (contract class C-XP).
**Status:** open. No acceptance is recorded.

## 1. What the owner is asked to accept

1. That Intelligence consumes the adaptive harness only through `intergrax.runtime.adaptive.agent_design_search.public_contract`.
2. The contracts and versions in section 2.
3. That the evidence map is a list of references and gaps. It closes no II-W7 package (`closes_intelligence_packages = False`) and grants no execution or promotion authority.
4. That the consumer wiring in section 4 is Intelligence's change, made under Intelligence's own plan.

## 2. Contracts and versions

Version `adas.consumer.v1`: it changes only additively; a removed, renamed or re-typed field needs `adas.consumer.v2` with a reader that still accepts v1.

| Use | Contracts | Calls |
|---|---|---|
| Search | `AdasSearchRequest`, `AdasSearchResult` | `to_w2_objective`, `from_w2_result`, `from_search_run` |
| Experience retrieval | `AdasExperienceRequest`, `AdasExperienceResult` | `retrieve_experience`, `to_experience_query` |
| Promotion proposal | `AdasPromotionProposal` | `from_promotion_request`, `to_promotion_request` |
| II-W7 evidence map | `IntelligenceEvidenceMap`, `IntelligencePackageEvidence`, `W7EvidenceReference` | `map_intelligence_evidence` |

`AdasResourceRecommendation`, an input of the map, is exported by the public module and carries no contract version and no scope.

The search envelope and baseline configuration come from admission by the composition root, not from the consumer.

## 3. What each II-W7 row still waits for

No measured W7 evidence exists. Every row therefore carries the gap `w7_measured_evidence_under_approved_protocol`: a W7 dossier counts as measured only when its class is `measured` and its protocol is approved. The dossier comes from AHS-W7-06 and its acceptance from AHS-W7-07.

| Row | AHE contribution (AHE-A section 5.13) | Own evidence needed besides measured W7 |
|---|---|---|
| II-W7-01 | Verified adaptive outcome signals | A sealed, verified evidence bundle for each named candidate |
| II-W7-02 | Validated strategy patterns and composition evidence | A verified-improvement experience; composition evidence, which the map does not take yet (`composition_evidence_not_mapped`) |
| II-W7-03 | Scoped experience retention and retrieval | Retrieved experience that matches the archive |
| II-W7-04 | Configuration and resource optimization recommendations | An evidence-backed `AdasResourceRecommendation` |
| II-W7-05 | Governed and durable adaptation evidence | A committed promotion operation in the journal |
| II-W7-06 | Controlled experiments, qualification, promotion and rollback | A committed production activation and a rollback of it |

Limits the owner accepts or refuses with the map:

- The map's `limitations` field: recommendations carry no scope; recalled experience is checked against the archive, not proven to come from a memory retrieval; journal and memory durability are not verified; the W7 evidence class is the producer's claim; one dossier is cited on every row and does not say which measurement supports which package.
- Row II-W7-06 lists a supplied W7 dossier among its own references, so it reads `partial` with no promotion operation at all. It never reads `supplied` without measured evidence.
- Only the W1 search seals evidence bundles. Candidates of a W2 search (the one reached by `AdasSearchRequest`) cannot yet be published as experience or named in the map.
- The map takes the archive, the recall and the promotion journal, which are not public contract types. A consumer receives these handles from the composition root and cannot name their types.

## 4. Change needed on the Intelligence side

Nothing in Intelligence consumes ADAS today. Neither `intergrax/runtime/runtime_intelligence` nor `intergrax/contracts/runtime_intelligence` was edited for this request. The owner's change:

1. A consumer in an Intelligence-owned module that imports ADAS only from `public_contract`, under the IIS-W7-01..06 tasks. It creates no second evidence store, experience store or promotion authority.
2. If the consumer goes through Runtime Intelligence: `RuntimeIntelligenceFactsInput` and `RuntimeIntelligenceContext` carry `tenant_id` but no workspace, and every ADAS read is scoped by tenant and workspace. Add `workspace_id: str | None = None` to both, pass it through the context builder, and make no ADAS read when it is absent.
3. If ADAS references become facts of an advisory analysis: add one member for adaptive evidence to `RuntimeIntelligenceFactKind` and to `IntelligenceEvidenceSourceKind`. The reference string of the map (`evidence_bundle:...`, `experience:...`, `recommendation:...`, `promotion_operation:...`, `w7_dossier:...`) is the `fact_ref` / `source_ref`.
4. Feeding AHI proposal inputs (IIS-W7-01) stays advisory: no direct runtime change and no promotion permission.

Items 2 and 3 are additive. Whether Runtime Intelligence is the entry point at all is the owner's decision.

## 5. Evidence for review

- Integration test: `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_02_intelligence.py` (run at `8fb79b51f5` with no failure, run u4 in [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](../AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md); its W7 references are labelled test placeholders; its composition root is a lab one, not the production path).
- Import boundary: `tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py`.

## 6. Acceptance (to be filled by the owner)

| Field | Value |
|---|---|
| Decision (accept / refuse) | |
| Accepted commit SHA | |
| Owner | |
| Date | |
| Conditions or notes | |
