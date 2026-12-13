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

Run 1 command: `uv run --extra llm-ollama pytest applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py` (bounded background run). Result: 4 failed, 49 passed, exit code 1, 47.5 s. No live model server was started.

Failed: `test_orchestration_with_fake_providers`, `test_runner_uses_canonical_resolver`, `test_global_document_store_resolver_unchanged_after_session_close`, `test_unverified_vllm_provisioning_blocks_pass`. All four stop at the same place, before any indexing:

- `intergrax/applications/_shared/profile_resolution/durability_policy.py:35` raises `EffectiveProfileRevisionError` ("durable effective profile revision store required for production execution pinning").
- Path: `model_runtime_proof/runtime.py:227` (`build_local_workspace_harness_host_runtime`) -> `harness_host_runtime.py:395` (strict mode, `production_mode` true) -> `profile_resolution/wiring.py:91`.
- Input: `runtime.py:218` passes `document_store or create_reference_in_memory_document_store()`, a volatile store, which strict composition refuses (PR 1810 derives durability from the real backend). Other LKW tests avoid this with a file-backed store (`lkw_test_composition._use_durable_runtime_document_store`); the proof runner does not.
- Owner: the proof runtime composition (`applications/local_workspace_application/model_runtime_proof/runtime.py`), outside this item's write scope. Fixing it in the test file would mean monkeypatching the runner's store resolution; no change was made. Missing input: a decision on whether the proof runner should compose a durable store itself or the test should inject one.

State of O-1: not observable in this run. PR 1831 (835dadafe) added per-tool-id grants (`CapabilityGrant.allowed_tool_ids`), filled from the registered contract's `allowed_tools` only when the host registered the agent with a ToolProfile; undeclared tools and agents without a ToolProfile stay denied. Per its description, the design choice was made by the orchestrator under the Operator's general chat delegation of 2026-12-13, not by a separate Operator approval. Whether `local_indexer` is now allowed `rag.ingest_document` in this test was not confirmed, because the run fails before ingestion. `tests/unit/applications/test_agent_runtime_governance_tool_grants.py` (run once): 8 passed, exit code 0; it covers allow of a declared tool and denial of an undeclared one.

State of `ExecutionReconstructionIntegrityError` (missing `policy_bundle_id`): not reproduced and not cleared; it occurs after indexing, which is not reached.

### Correction round (same branch, widened write scope)

Decision applied (coordinator, routine technical): a strict host needs a durable store, so the proof runner no longer invents an in-memory one. `model_runtime_proof/runtime.py` and `runner.py` resolve the store through the product's `resolve_lkw_runtime_document_store` when the caller injects none; a run without a durable backend stays fail-closed with `EffectiveProfileRevisionError`, and strict mode is not switched off. The tests inject an explicit file-backed durable store, as PR 1825 did for the other LKW host tests (`durable_runtime_document_store_resolver` in `lkw_test_composition.py`, a small reuse hook). One negative test was added: `test_proof_composition_without_durable_store_fails_closed_and_restores_env` (real resolver, no MongoDB URI: raises `EffectiveProfileRevisionError`, environment restored). No assertion was weakened, no skip or xfail. The proof runtime also now builds the same declarative tool invoker as the product host (`host/factory.py:200-223`), carrying the host's side-effect authorization.

Runs of `test_model_runtime_proof.py` (same command, bounded background runs):

| Run | State | Result | Exit code |
|---|---|---|---|
| 1 | revision 835dadafe, before the change | 4 failed, 49 passed | 1 |
| 2 | durable store injected, negative test added | 2 failed, 52 passed (the negative test failed on the trust admission stub; fixed in the test) | 1 |
| 3 | negative test fixed, proof invoker wired | 1 failed, 53 passed | 1 |
| 4 | final tree (formatting only after run 3) | 1 failed, 53 passed | 1 |

The negative test passes in runs 3 and 4. The remaining red test is `test_orchestration_with_fake_providers`.

### State behind the first cause

- O-1: resolved for the capability check. The run no longer stops with `capability_not_granted`; `local_indexer` reaches the tool invoker for `rag.ingest_document`, which is the per-tool-id grant of PR 1831 working through the real governance path (not bypassed in the test).
- A different defect now stops indexing (operation status `failed`, `error_code=managed_file_indexing_failed`, fixture `index_fixture_failed:RuntimeError:indexing_operation_incomplete:failed`): `MeaningfulSideEffectAuthorizationRequiredError ... tool 'rag.ingest_document' (agent='local_indexer') reason=not_configured`.
  - Raised at `intergrax/runtime/policy/declarative_tool_authorization_gate.py:32`, called from `intergrax/runtime/nexus/tools/invoker.py:725` (`_require_current_attempt_authorization`, called from `_prepare_invocation`, `invoker.py:484`).
  - Cause: `resolve_declarative_policy_enforcer(state)` (`intergrax/runtime/policy/declarative_enforcer.py:171-177`) returns None because the run's `state.context.config.policy_bundle` is None (checked by a temporary probe, reverted). The strict run config in this proof path carries no policy bundle; the host admits a bundle at `intergrax/applications/_shared/harness_host_runtime.py:665` and `:813-818` (`admitted_policy_bundle`), but it does not reach the run config of the proof's task execution.
  - Owner: the strict host's task-execution composition (`harness_host_runtime.py` / `harness_host_task_execution_wiring.py`), under `intergrax/`, outside this item's scope. Missing input: a decision whether the run config of host task execution must carry the admitted policy bundle (and so the declarative policy runtime), or whether the invoker gate should use the host's meaningful side-effect authorization instead.
- `ExecutionReconstructionIntegrityError` (`policy decision provenance missing required field: policy_bundle_id`, raised at `intergrax/runtime/observability/reconstruction/policy_provenance_projection.py:123`): still occurs in the failing run. It is the same missing policy bundle seen from the diagnostic side, so it is probably the same root cause; this was not verified separately.

This is a re-run by the item's executor, not an independent verdict.
