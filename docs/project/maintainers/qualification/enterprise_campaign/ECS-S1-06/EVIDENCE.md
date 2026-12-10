# ECS-S1-06 evidence: policy bundle and identity provenance

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-06. Requirement R06. Contracts C-PROD, I-3. Evidence class: V-PROD.

## Finding (I-9 Existing Code First)

The existing product code already satisfies every acceptance clause on the real strict path. No product file was changed, so no red-first fix applies and there is no red run. The task adds the missing proofs as tests; each passed on its first run against unchanged product code.

Existing owners used (no parallel mechanism):

- `intergrax/contracts/runtime_policy_bundle.py`: `ImmutableRuntimePolicyBundle` (frozen, id, version, digest), distinct from the live `intergrax/runtime/policy/policy_bundle.py` `RuntimePolicyBundle`.
- `intergrax/runtime/policy/runtime_policy_engine.py`: `_admit_policy_bundle`, and `evaluate_pre_llm`, which stamps the admitted bundle on every pre-LLM decision including `pre_llm_default_allow`.
- `intergrax/contracts/evaluated_policy_decision.py`, `intergrax/contracts/governed_execution_result.py`: decision-to-bundle and result-to-decision consistency checks.
- `intergrax/runtime/governance/production_governance_composition.py`: `compose_production_governance_service` bundle admission.
- `applications/governed_contractor_application/host/runtime_policy_bundle_source.py`: `load_runtime_policy_bundle_from_path`, which requires a digest that matches the content and accepts an optional pinned digest.

Existing tests that already covered part of the clauses (kept unchanged): `tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py` (pre-LLM stamp, unit level), `tests/qualification/prod_q/test_prod_q_ec05_strict_identity_agreement.py` (tenant, principal, run, bundle on the strict path).

## Interpretation

- "revision" is the policy bundle `version` (the bundle revision). The registry projection revision is not carried on the decision or the evidence event, so it is not part of the agreement set.
- "artifact" is the stored immutable bundle (`bundle_store`), the artifact the evidence refers to.
- "live policy" is the mutable `RuntimePolicyBundle` held by the running host (`harness.env_wiring.policy_bundle`, with its mutable `domain_fragments`).
- "synthetic bundle id" is an id not backed by the content digest. A bundle with a foreign id and the real digest, with no digest, or with a digest that differs from the pinned real one is rejected. A bundle whose id and digest are consistent with each other and which is not pinned cannot be told apart from a real one by any code; the strict source therefore supports the pinned digest, and the test shows the pin rejects it.

## Clause to test map

All tests: `tests/qualification/enterprise_campaign/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py`. The live tests share one real strict GCA composition (real registry projection, real ASGI lifespan, real SQLite host, run-record and trace stores, one real create request).

| Acceptance clause | Test |
|---|---|
| recorded decisions carry the real bundle id, revision and digest of an immutable bundle | `test_recorded_decision_and_evidence_carry_the_real_bundle_identity` (execution decision and persisted boundary event equal the bundle id, version and digest; digest recomputes; `assert_consistent_with_bundle`), `test_pre_llm_default_allow_decision_carries_the_real_bundle_identity` (the Nexus loop engine and the UAEP engine of the live strict host return `pre_llm_default_allow` stamped with the bundle identity) |
| a mutation of live policy after bundle creation does not change the bundle | `test_live_policy_mutation_after_bundle_creation_does_not_change_the_bundle` (mutates the live host `RuntimePolicyBundle`; the bundle and the stored artifact are byte-identical, the digest recomputes, frozen assignment raises, pre-LLM decisions and a second real create decision keep the original identity), `test_bundle_built_from_mutable_rule_sources_is_isolated_from_later_mutation` |
| tenant, principal, task, run, execution, attempt, artifact and revision identities agree across decision, run record and evidence | `test_identities_agree_across_decision_run_record_and_evidence` (execution result, persisted boundary event, `SQLiteRunRecordStore` record, trace events, provider invocation, proof and stored bundle artifact), `test_cross_tenant_or_run_lookups_resolve_nothing` (negative: foreign tenant and unknown run) |
| a synthetic bundle id is rejected | `test_decision_with_synthetic_bundle_id_is_rejected` (`decision_bundle_id_mismatch`, `evaluated_bundle_id_mismatch`, `policy_bundle_provenance_incomplete`), `test_synthetic_bundle_id_is_rejected_at_engine_admission_and_governance_composition` (`bundle_canonical_digest_mismatch`, `ProductionGovernanceCompositionError`, empty id), `test_synthetic_bundle_id_is_rejected_by_the_strict_bundle_source` (swapped id, missing digest, foreign self-consistent bundle against the pinned digest; the real bundle loads) |

## Red/green record

Not applicable: no product code changed and no clause failed. All 9 new tests passed on the first run against the unchanged product code. The tests are not vacuous: each negative case asserts a specific error message from the owner code, and the agreement test compares values read independently from the result store, the event store, the run-record database, the trace database and the bundle store.

## Commands and results

| Command | Exit code | Result |
|---|---|---|
| `uv run pytest tests/qualification/enterprise_campaign/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py -q` | 0 | 9 passed |
| `uv run pytest tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py -q` | 0 | 24 passed (existing owner test, regression check) |
| `uv run ruff check` and `uv run ruff format` on the new test directory | 0 | clean |

## Files

Product files changed: none.

Added: `tests/qualification/enterprise_campaign/s1_06/__init__.py`, `tests/qualification/enterprise_campaign/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py`, this file. No tier boundary was touched.
