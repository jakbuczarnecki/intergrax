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

## Item ECS-S5-39-MRP-F1 (policy bundle carried into the declarative catalog invoker)

This is an executor record, not an independent verdict. Revision base `5a9f3295c`.

### Change

`CatalogDeclarativeToolInvoker` (`intergrax/runtime/nexus/agents/catalog_declarative_invoker.py`) now has a `policy_bundle` field and `_runtime_state` passes it to `RuntimeConfig`, as `nexus_execution_bound_catalog_tool_invoker.py:155` already does. `build_declarative_invoker_from_tool_wiring` and `build_declarative_invoker_for_application_host` take `policy_bundle`; the four callers (LKW `host/factory.py`, `model_runtime_proof/runtime.py`, `harness_host_runtime.py`, `scenario_runtime_baseline.py`) pass `env_wiring.composition.policy_bundle`, the source `runtime_config_bridge.py:123-124` uses for the run config. No bundle still means `None` and `not_configured`. No rule, gate or engine was changed.

### Behaviour change that needs an Operator decision (not accepted here)

- `DeclarativePolicyEnforcer.evaluate_tool_invocation` returns ALLOW when no rule applies to the tool (`intergrax/runtime/policy/declarative_enforcer.py`, branch `if not applicable_rules`).
- `require_meaningful_side_effect_authorization` (`intergrax/runtime/policy/declarative_tool_authorization_gate.py:32-46`) only requires an enforcer in ENFORCE mode.
- So on a path that carries a bundle with an ENFORCE declarative runtime, a side-effecting declarative tool with no matching rule moves from refused (`not_configured`) to allowed. The sibling execution-bound invoker already behaves this way. Pinned by `test_invoker_policy_bundle_without_matching_rule_authorizes_side_effect_tool`, which states it is existing engine semantics.
- Which hosts are affected (read from code, not run): a bundle gets a declarative runtime only when the environment sets `policy_rules` (`policy_wiring.py:_compose_policy_bundle`). Only two profiles do: the LKW host (ENFORCE, `host/policy_profile.py`) and the lab profile (`lab_environment_profile.py:96`, default `policy_enforcement_mode` is `AUDIT_ONLY`, `sub_profiles.py:77`, so the gate refuses it with `non_enforcing_mode`: unchanged). Other hosts through `harness_host_runtime` and `scenario_runtime_baseline` have no declarative runtime: unchanged.
- LKW reach (registered from `host/tool_wiring.py`): side-effecting tools in the base profile are `workspace.write_file`, `workspace.delete_file`, `memory.write`, `cache.set`, `cache.delete`, `rag.purge_collection`; added by settings or roots: `filesystem.write_text` (read roots set), `rag.ingest_document` (`enable_rag_ingest`), any id in `extra_enabled_tool_ids`. The bundle's only rule is `lkw.product.rag.ingest_document.allow` (`policy/rules/product.yaml`). Every other tool in this list has no rule and therefore passes the gate on this path once the bundle is carried. Side-effect flags were read from `intergrax/tools/providers/{workspace,memory,cache,rag,filesystem}/bundle.py`; whether each tool is also stopped by governance grants or the HITL/tool-scope policy was not checked.
- Deciding the default (deny when no allow rule matches, or keep ALLOW) is reserved.

### Proof test: still red, a second place where the bundle is lost

`test_orchestration_with_fake_providers` still fails, with the same `MeaningfulSideEffectAuthorizationRequiredError ... reason=not_configured` (observed with a temporary probe, reverted). `CatalogDeclarativeToolInvoker._runtime_state` is never reached on this path (probe: no call). The agent's tool call runs through `acp_uaep_shim.attach_acp_catalog_exec_ctx` (`intergrax/runtime/nexus/agents/acp_uaep_shim.py:160`), which builds its own `RuntimeContext` via `build_agent_runtime_context` and overlays only the host tool invoker, registry and wiring context in `apply_host_tool_invoker_to_runtime_context` (`acp_uaep_shim.py:31-70`); `config.policy_bundle` stays `None`, so `resolve_declarative_policy_enforcer` returns `None` (traceback: `index_job.py:173` -> `uaep_tool_gateway.py:70` -> `catalog_dispatch.py:317` -> `invoker.py:727` -> gate line 32). The same `uaep_executor.py:357` calls the same function. Next cause and owner: `apply_host_tool_invoker_to_runtime_context` should also carry the host invoker's `policy_bundle` (the invoker now holds it; the `CatalogHostDeclarativeToolInvoker` protocol does not declare the field). This file is outside this item's write scope and was not changed.
- `ExecutionReconstructionIntegrityError` (`policy_bundle_id` missing, `policy_provenance_projection.py:123`) still occurs in the same run. It was not cleared by this change, so it is not shown to share the cause fixed here; whether it shares the cause above is untested.

### Runs (this item)

| Run | Scope | Result | Exit |
|---|---|---|---|
| mrpf1 | the 8 test files, no extras | 15 failed, 102 passed | 1 |
| mrpf1c | same files, `--extra llm-ollama --extra vector-qdrant` | 1 failed, 116 passed (before the pin test was added) | 1 |
| unit | the two unit files incl. new tests | 12 passed | 0 |
| base, no extras | `test_model_runtime_proof.py`, `test_strict_host_boot.py` at `5a9f3295c` | 13 failed, 50 passed | 1 |
| base, extras | same two files at `5a9f3295c` | 1 failed (`test_orchestration_with_fake_providers`), 62 passed | 1 |

The 15 failures of mrpf1: 2 were a defect in my new tests (`ToolContract` has no `model_copy`; fixed, now pass); the other 13 are exactly the 13 failures at the base without extras (identical ids, missing `ollama` and `qdrant_client` modules), and pass with the extras. The one remaining failure is red at the base too, with and without my change.
