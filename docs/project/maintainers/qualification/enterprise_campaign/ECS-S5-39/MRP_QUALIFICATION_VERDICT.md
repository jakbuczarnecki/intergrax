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

`CatalogDeclarativeToolInvoker` (`intergrax/runtime/nexus/agents/catalog_declarative_invoker.py`) has a `policy_bundle` field and `_runtime_state` passes it to `RuntimeConfig`, as `nexus_execution_bound_catalog_tool_invoker.py:155` does. The two builders in `intergrax/applications/_shared/declarative_tool_wiring.py` take `policy_bundle`. Fail-closed rule, in one place (`build_declarative_invoker_from_tool_wiring`): the bundle is carried only when a meaningful-side-effect authorization port is composed; otherwise the invoker's `policy_bundle` stays `None` and the old `not_configured` refusal remains. All four callers (LKW `host/factory.py`, `model_runtime_proof/runtime.py`, `harness_host_runtime.py:631`, `scenario_runtime_baseline.py:533`) go through `build_declarative_invoker_for_application_host`, which delegates to that builder and passes the port, so none can bypass the rule. They pass `env_wiring.composition.policy_bundle`, the source `runtime_config_bridge.py:123-124` uses.

`apply_host_tool_invoker_to_runtime_context` (`intergrax/runtime/nexus/agents/acp_uaep_shim.py`) copies the host invoker's `policy_bundle` onto the agent run config only when it is not `None` and the config has none; an existing bundle is never overwritten and `None` stays `None`.

No engine, gate, rule or policy file was changed.

### Declarative gate behaviour (open finding, not accepted)

- `DeclarativePolicyEnforcer.evaluate_tool_invocation` returns ALLOW when no rule applies (`intergrax/runtime/policy/declarative_enforcer.py`, branch `if not applicable_rules`), and `require_meaningful_side_effect_authorization` (`intergrax/runtime/policy/declarative_tool_authorization_gate.py:32-46`) only requires an ENFORCE-mode enforcer. With a bundle carried, the declarative gate therefore no longer refuses a side-effecting tool that no rule matches. This holds for the declarative gate only.
- `docs/project/technical/adr/entries/2026-07-20/ADR-POLICY-SIDE-EFFECT-001.md` line 17 says of `evaluate_meaningful_side_effect`: "Default is **fail closed** (DENY when identity/principal missing or no matching rule / indeterminate)." That ADR text is about the `RuntimePolicyEngine` method, not the declarative enforcer; the two defaults differ. Open finding, not accepted; deciding the default is reserved.
- Other fail-closed checks that still refuse an unmatched side-effecting tool on the strict LKW host (per the independent security review; the first was also exercised by a test, see below): (1) the capability grant check (`intergrax/runtime/nexus/tools/invoker.py` `_require_agent_runtime_governance`, ~1020-1113), (2) the side-effect authorization port (`_require_canonical_meaningful_side_effect_authorization`, ~833-965), which denies without an operation profile.
- `rag.ingest_document` is still denied by the side-effect port on strict LKW because LKW seeds no operation profile (the review's finding; I found no operation-profile reference under `applications/local_workspace_application` or `agents/local_indexer`, but did not run the port).
- In a non-strict composition (BALANCED/LAB) neither check 1 nor 2 exists, which is why the bundle is now withheld there when no port is composed.
- No shipped caller produces `requested_actions`: the only non-test occurrence of `requested_actions=` in `intergrax/`, `agents/` and `applications/` is the pass-through in `intergrax/runtime/kernel/step_kernel.py:304`.
- Hosts affected: a bundle has a declarative runtime only when the environment sets `policy_rules`: the LKW host (ENFORCE) and the lab profile (`AUDIT_ONLY` default, gate refuses with `non_enforcing_mode`).

Tests: `test_declarative_gate_alone_passes_side_effect_tool_without_matching_rule` pins the declarative gate behaviour only. `test_strict_composition_refuses_unmatched_destructive_tool_before_its_handler_runs` (LKW `tests/host/test_local_workspace_policy_wiring.py`) invokes a real production-mode `RuntimeToolInvoker` with the LKW bundle and a destructive tool no rule matches: refused by the capability grant check (`reason=capability_not_granted`), handler run count 0, side-effect port not reached. It isolates the canonical inner guard with a passing test guard, so it does not cover that guard. The non-strict case is covered by `test_non_strict_composition_without_the_port_drops_the_bundle_and_refuses_side_effect_tool`.

### Proof test

`test_orchestration_with_fake_providers` is still red, now past the declarative gate. With the bundle carried (probe on the caught indexing error, reverted) indexing fails with: `Agent runtime governance denied tool 'rag.ingest_document' (agent='local_indexer', capability='retrieval'): operation policy profile missing`, raised at `intergrax/collaborative_work/enforcement_gate.py:152` (the side-effect authorization port). LKW seeds no operation policy profile, so this is the denial the review predicted; it is outside this item's scope and was not chased. Before this change the same indexing failed earlier with `not_configured`, so the bundle now reaches the run config through `acp_uaep_shim`. `ExecutionReconstructionIntegrityError` (`policy_bundle_id` missing, `policy_provenance_projection.py:123`) still occurs in the same run: not the same cause as the one fixed here.

### Runs (this item)

| Run | Scope | Result | Exit |
|---|---|---|---|
| mrpf1 | 8 files, no extras (first run) | 15 failed, 102 passed | 1 |
| mrpf1c | same 8 files, `--extra llm-ollama --extra vector-qdrant` | 1 failed, 116 passed | 1 |
| base, no extras | `test_model_runtime_proof.py`, `test_strict_host_boot.py` at `5a9f3295c` | 13 failed, 50 passed | 1 |
| base, extras | same two files at `5a9f3295c` | 1 failed (`test_orchestration_with_fake_providers`), 62 passed | 1 |
| mrpf1d | 8 files + `test_runtime_context_lifecycle_r6b.py` + `test_local_workspace_policy_wiring.py`, both extras, final code | 1 failed (`test_orchestration_with_fake_providers`), 142 passed | 1 |

The 15 failures of mrpf1: 2 were a bug in my new tests (fixed); 13 are the same ids that fail at base without the extras (missing `ollama` and `qdrant_client`).

## Measurement 2026-12-14 (item ECS-S5-39-MRP, after PR 1839, PR 1852 and PR 2018)

This is a measurement by a reader who did not write the fixes. It sets no qualification status and no verdict. No product code and no test was changed. The run base is `origin/development` at `79470679bfbf032010e85ec44284870d3e64c53a`. PR 2018 (`c0c9d7514`, indexing authorization, OPD-16: the profile authorizes only `rag.ingest_document`) is in it. The two commits above `c0c9d7514` change `scheduler.py`, a scheduler test and an audit record, none of them on the tested paths. The same five files were also run at `c0c9d7514`, with the same result.

### Runs

Command, one shell, each file once: `uv run --extra llm-ollama pytest` on `model_runtime/test_model_runtime_proof.py`, `model_runtime/test_proof_session_close.py`, `model_runtime/test_proof_session_routing_tenant.py`, `host/test_lkw_indexing_operation_profile.py`, `host/test_lkw_host_indexing_governance_wiring.py` (all under `applications/local_workspace_application/tests/`).

| Run | Base | Extras | Result | Exit |
|---|---|---|---|---|
| 1 | `c0c9d7514` | none | 10 failed, 67 passed | 1 |
| 2 | `c0c9d7514` | `llm-ollama` | 77 passed | 0 |
| 3 | `79470679b` | `llm-ollama` | 77 passed | 0 |

The 10 failures of run 1 come from the environment, not from the code under test: the worktree venv lacks the optional `ollama` package, so the LLM adapter raises `LLMAdapterDependencyError` ("requires dependency 'ollama'", `native_ollama_adapter.py:109`). Eight failures show that error. One more is `test_failed_host_construction_closes_the_bundle_the_host_opened` (`AssertionError: Regex pattern did not match`, line 254 of `test_lkw_host_indexing_governance_wiring.py`); the tenth was not examined. All ten pass with the extra. This is the same missing-extra effect as in the earlier runs of this record. No live model server was started.

### Earlier causes

| Cause in this record | State | Evidence |
|---|---|---|
| Trust admission (`RevisionTrustAdmissionNotComposedError`) | Not observable by these tests | `_use_proof_strict_composition` still wraps the composition with `with_admitting_trust_admission` (test stub), so the refusal is neither hit nor shown gone. The refusal stays in product code and is covered by `tests/unit/applications/test_reference_launcher_trust_admission_enforced.py`, not run here. |
| Durable store (`EffectiveProfileRevisionError`) | Gone | The proof tests pass with an injected file-backed store; `test_proof_composition_without_durable_store_fails_closed_and_restores_env` shows the refusal stays when none is available. |
| `capability_not_granted` | Gone | `test_orchestration_with_fake_providers` passes through the real governance path to indexing (asserts `fixture.workspace_id is not None` and no re-index). With the profile removed, `test_strict_ingest_without_provisioned_governance_is_refused` shows the denial is `collaborative_work.operation_profile.missing`, not the capability check. |
| `not_configured` side-effect authorization | Gone | Same two tests: the gate is reached and decides with a rule id from the operation profile, so the enforcer is no longer None. A DEBUG-level run of `test_orchestration_with_fake_providers` contained no `not_configured`. |
| `operation policy profile missing` (found in F1) | Gone for `rag.ingest_document` | `test_created_workspace_allows_ingest_only_and_survives_a_host_restart` (ALLOW for the ingest operation, DENY for write and delete, also after a host restart) and `test_host_start_provisions_a_workspace_created_before_the_profile_existed`. |
| `ExecutionReconstructionIntegrityError` (`policy_provenance_projection.py:123`) | Not reproduced; not shown gone | The raising code is unchanged (`_require_non_empty`; known bundle-less decisions are projected explicitly since PR 1830). A DEBUG-level run of `test_orchestration_with_fake_providers` contained no `Reconstruction` or `policy_bundle_id` line. No test in these five files asserts on it, so this is an observation of one run, not a pin. |

### What these tests replace

- Providers: `_FakeAdapter` is not called by the orchestration test. `ModelRuntimeProofRunner._qualify_provider` is replaced by `_fake_qualify`, which returns PASS for every stage (health, generation, planning, tool call, grounded ask, citation) without calling a model. `index_identity_is_complete` is replaced by `lambda identity: True`. Embeddings are `use_offline_embedding`: a hash of the text, no semantic meaning. The OTLP endpoint is a loopback fixture. Whether `vector_store="qdrant"` runs against a server was not examined.
- Authorization: the orchestration test does not call the governance seed (`lkw_collaborative_governance_seed` supplies only `use_offline_embedding` and the operation id constant there). The indexing authorization comes from the product path (`provision_lkw_indexing_governance`, called at workspace creation and at host start), not from a test seed or stub. The one authorization-related stub is the trust admission above.
- A green result therefore does not prove: a real model provider (Ollama or vLLM) generates, plans, calls tools or answers grounded questions; embedding or retrieval quality; a live vector store; real trust admission verdicts; that `ExecutionReconstructionIntegrityError` cannot occur. It shows that, with fake qualification, offline embeddings and the stubbed trust admission, the strict LKW composition indexes the fixture through the product's governance path.

### Other side-effecting tools

`test_other_side_effecting_tools_stay_denied_without_profile` (`host/test_lkw_indexing_operation_profile.py`), parametrized over `workspace.delete_file`, `workspace.write_file`, `memory.write`, `cache.set`: after provisioning, each has no operation profile and the gate returns DENY. Related passing tests: `test_enumerated_lkw_tools_allowed_set_is_exactly_the_expected_set`, `test_bare_shared_operation_id_has_no_profile_and_is_denied`, and at host level the DENY for write and delete in `test_created_workspace_allows_ingest_only_and_survives_a_host_restart`.
