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

## Re-run 2026-12-13 (revision 835dadafe, item ECS-S5-39-MRP)

This is a re-run by the item's executor, not an independent verdict.

Command: `uv run --extra llm-ollama pytest applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py` (bounded background run). Result: 4 failed, 49 passed, exit code 1, 47.5 s. No live model server was started.

Failed: `test_orchestration_with_fake_providers`, `test_runner_uses_canonical_resolver`, `test_global_document_store_resolver_unchanged_after_session_close`, `test_unverified_vllm_provisioning_blocks_pass`. All four stop at the same place, before any indexing:

- `intergrax/applications/_shared/profile_resolution/durability_policy.py:35` raises `EffectiveProfileRevisionError` ("durable effective profile revision store required for production execution pinning").
- Path: `model_runtime_proof/runtime.py:227` (`build_local_workspace_harness_host_runtime`) -> `harness_host_runtime.py:395` (strict mode, `production_mode` true) -> `profile_resolution/wiring.py:91`.
- Input: `runtime.py:218` passes `document_store or create_reference_in_memory_document_store()`, a volatile store, which strict composition refuses (PR 1810 derives durability from the real backend). Other LKW tests avoid this with a file-backed store (`lkw_test_composition._use_durable_runtime_document_store`); the proof runner does not.
- Owner: the proof runtime composition (`applications/local_workspace_application/model_runtime_proof/runtime.py`), outside this item's write scope. Fixing it in the test file would mean monkeypatching the runner's store resolution; no change was made. Missing input: a decision on whether the proof runner should compose a durable store itself or the test should inject one.

State of O-1: not observable in this run. PR 1831 (835dadafe) added per-tool-id grants (`CapabilityGrant.allowed_tool_ids`), filled from the registered contract's `allowed_tools` only when the host registered the agent with a ToolProfile; undeclared tools and agents without a ToolProfile stay denied. Per its description, the design choice was made by the orchestrator under the Operator's general chat delegation of 2026-12-13, not by a separate Operator approval. Whether `local_indexer` is now allowed `rag.ingest_document` in this test was not confirmed, because the run fails before ingestion. `tests/unit/applications/test_agent_runtime_governance_tool_grants.py` (run once): 8 passed, exit code 0; it covers allow of a declared tool and denial of an undeclared one.

State of `ExecutionReconstructionIntegrityError` (missing `policy_bundle_id`): not reproduced and not cleared; it occurs after indexing, which is not reached.
