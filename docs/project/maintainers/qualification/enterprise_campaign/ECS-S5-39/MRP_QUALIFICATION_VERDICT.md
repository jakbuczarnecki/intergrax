# ECS-S5-39-MRP - independent qualification verdict (PR #1668)

Verdict: **PASS** for the three delivered fixes. The fourth test stays red, open on Operator decision O-1.

Test file: `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py`, run with `uv run --extra llm-ollama pytest`, after merging `development` at `d0f2a205e` into the PR branch.

| Tree | Result |
|---|---|
| `development` copy of the test file | 4 failed, 49 passed |
| PR head merged with `development`, before repair | 2 failed, 51 passed |
| Same, after repair | 1 failed, 52 passed |

## Delivered

- `test_global_document_store_resolver_unchanged_after_session_close` and `test_unverified_vllm_provisioning_blocks_pass` failed with `RevisionTrustAdmissionNotComposedError`; composing the admitting test stub turns them green.
- `test_runner_uses_canonical_resolver`: the qualifier repaired it. `4799f9ad9` added `tenant_id` to the resolver call and the test fake did not accept it. The test now also asserts that the proof tenant is passed.
- No product code changes. No assertion removed, no skip or xfail, no acceptance criterion changed. The admission refusal stays in product code and has its own tests (`tests/unit/applications/test_reference_launcher_trust_admission_enforced.py`, not re-run here). These proof tests do not exercise real trust verdicts.

## Open: `test_orchestration_with_fake_providers`

The only indexing error raised in the run:

`Agent runtime governance denied tool 'rag.ingest_document' (agent='local_indexer', capability='retrieval'): capability_not_granted`

`agents/local_indexer/capabilities.py` declares only `local.workspace.index`. Faking the indexing path would drop what the test exercises, and remapping the tool category would widen authorization just as a grant does. The capability was not granted, so behaviour past this denial is unobserved: another failure behind it is not ruled out.

Also logged in that run, not investigated: terminal diagnostic post-processing fails with `ExecutionReconstructionIntegrityError` (missing `policy_bundle_id`).
