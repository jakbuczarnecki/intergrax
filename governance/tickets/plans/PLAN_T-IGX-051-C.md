# PLAN T-IGX-051-C — T-AF2-RW-TRUST scaffold (ARCH-FREEZE development tor)

Status: **plan §7 filled (autonomy fala 3, 2026-11-21)**. Source: `MEP-AF2_v2.1.md` row T-AF2-RW-TRUST; **OD-AF-AUTO-03** product go after digest refresh.

## 1. Purpose

Remediate trust-boundary findings before RW / G2 on train; on `development`, establish ticket SSOT so parallel work in `af-dev-rw-trust` can proceed after plan approval.

## 2. Prerequisites

- `SCOPE` (train) / RC-1 admission on `development` documentation track.
- Operator decisions on trust-class model where PDC marks **Operator decision** (EX-D2-01/02/07).

## 3. Indicative write set

| Finding cluster | Primary paths |
|-----------------|---------------|
| EX-D2-01 | `intergrax/llm/messages.py`, `graph_assembly.py`, context fragment consumers |
| EX-D2-02 | `intergrax/context/` egress and sensitivity defaults |
| EX-D2-05 | `intergrax/context/planner.py` |
| EX-D2-07 | `intergrax/llm/` orphan `tool_call_id` handling |
| EX-L-05 / D2-R004 | RAG trust tests under `tests/unit/rag/` where root cause is product-bound |

## 4. Test contract (placeholder)

- Red-first: injection cannot place untrusted content in system role (fixture TBD).
- STRICT mode refuses orphan tool correlation ids (TBD node ids).
- Regression list to be copied from PDC / closed-world census in plan revision 2.

## 5. Out of scope

Same as ticket.

## 6. Next steps

Architect session fills node ids, regression command, and digest; operator approval; then implementation in `af-dev-rw-trust`.

## 7. Test contract (fala 3 — verified node ids)

PDC / MEP rows: EX-D2-01, EX-D2-02, EX-D2-05, EX-D2-07, EX-L-05, D2-R004. Cross-ref PLAN_T-IGX-043-C §5 naming (`NT-FC3-*` style). Logs: `.tmp/session/arch-freeze/REGRESSION-78-fala3/`.

### 7.1 Negative tests (`NT-TRUST-*`)

| Node id | PDC | Assertion | Pytest node id (verified collect) | Status |
|---------|-----|-----------|-------------------------------------|--------|
| NT-TRUST-01 | EX-D2-01 | RAG/workspace fragments never bare `role=system` without `[context:` prefix | `tests/unit/context/test_trust_fail_closed.py::test_nt_trust_01_rag_fragment_uses_context_prefix` | **green** (formatter contract) |
| NT-TRUST-02 | EX-D2-01 | plain `system` without `[context:` forces structured transport | `tests/unit/llm/test_messages.py::test_structured_transport_detection` | **green** (control) |
| NT-TRUST-03 | EX-D2-02 | Formatter tags fragment source in system block | `tests/unit/context/test_context_formatter.py::test_formatter_emits_source_tagged_blocks` | **green** |
| NT-TRUST-04 | EX-D2-07 | invalid `tool_call_id` on envelope build fails closed | `tests/unit/context/test_trust_fail_closed.py::test_nt_trust_04_whitespace_tool_call_id_rejected` | **green** (fala 4 slice 2) |
| NT-TRUST-05 | EX-D2-05 | planner tool-group ledger includes tool payload tokens | `tests/unit/context/test_trust_fail_closed.py::test_nt_trust_05_planner_ledger_includes_tool_payload_tokens` | **green** (fala 4 slice 2) |
| NT-TRUST-06 | EX-L-05 / D2-R004 | tenant-scoped vectorstore resolution | `tests/unit/tools/providers/rag/test_rag_scope.py::test_resolve_tenant_scoped_vectorstore_fails_closed_without_tenant` | **green** (fala 4 slice 3; `uv sync --extra dev-ci-rag`) |

Red-first package (new file, fala 3 slice 1): `tests/unit/context/test_trust_fail_closed.py` (`NT-TRUST-01`).

### 7.2 Regression command (trust + FC-3 bundle)

```text
uv run pytest tests/unit/context/test_trust_fail_closed.py tests/unit/context/test_context_formatter.py tests/unit/llm/test_messages.py -o cache_dir=<scratch>
```

| Slice | Scope | Status |
|-------|--------|--------|
| fala B2 slice 4 | §7.2 trust bundle only (excludes `NT-TRUST-06` / RAG collect path) | **green** — 64 passed @ `ec2957a56` (2026-11-21) |
| fala 5A slice 3+ | `NT-TRUST-06` + tenant-scope pytest (`dev-ci-rag`) | **green** — 1 + 11 passed @ `dc083f6ea` (2026-11-21) |
| fala 5 close (post-merge) | §7.2 trust + `test_rag_scope.py` (`dev-ci-rag`) + FC-3 bundle §7.2 | **green** — trust **80 passed**; FC-3 bundle **260 passed**, 3 skipped @ `e61e5136a` (2026-11-21, `af-dev-fala5-close`) |

Plus FC-3 regression bundle from `PLAN_T-IGX-043-J` §7.2 (`regression_scope_fc3_bundle.txt`) before merge (serial `af-dev-merge`) — replayed fala 5 close @ `e61e5136a`.

### 7.3 ENV

`uv sync --extra dev-ci --extra dev-ci-rag` for NT-TRUST-06 (`langchain-core`); pytest without `-p no:cacheprovider` (use `-o cache_dir=<scratch>` — repo temp plugin sets `cache_dir`).

### 7.4 Push

`uv run python -m scripts.governance.igx_gov ticket` with `Ref: governance/tickets/T-IGX-051-C.md`.

## 8. Amendment A1: trust boundary (EX-D2-01, EX-D2-02, EX-D2-07)

Status: DRAFT, not approved. No digest is claimed here. Append-only: sections 1-7 stay unchanged; where A1 conflicts with §3, §4 or §7.1, A1 governs. Read pin: `993c071ae2769462a6739a5cc3e89f93577e4074`.

### 8.1 Facts at the read pin

- `intergrax/context/formatter.py:47-52`: every fragment that is not session history and not correlated tool output becomes `role="system"` with a `[context:…]` prefix.
- `intergrax/llm/messages.py:366-374` and `intergrax/runtime/nexus/context/graph_assembly.py:68` treat `role=system` + `[context:` as the flattenable context block.
- `intergrax/context/contracts.py:288`: `ContextFragment.sensitivity` defaults to `INTERNAL`. `intergrax/context/policy/egress.py:23` ceiling is `INTERNAL`, so an unclassified fragment reaches the provider.
- `formatter.py:96-97`: tool messages whose non-empty `tool_call_id` matches no assistant tool call are appended anyway. `messages.py:244` refuses only a blank id.
- `context_engine.py` has no STRICT/posture input.
- NT-TRUST-01 and -03 assert `role == "system"`, so they pin the defect.

### 8.2 Bindings

**A1-1 Authority (EX-D2-01).** The formatter emits `role="system"` only for host-authority fragments (sources `SYSTEM_INSTRUCTIONS`, `POLICY_OVERLAY`). Every other fragment, including tool output without an id, becomes `role="user"` and keeps the `[context:<source>:<source_id>]` prefix. `provider_lifecycle.py` refuses a host-authority source from a provider that is not host-bound. `requires_structured_model_input` and `compatibility_text_from_assembled_messages` accept a preceding `user` context block as flattenable; a `system` message from an untrusted source is never produced.

**A1-2 Egress (EX-D2-02, MEP-AF2 v2.1:299).** The class default of `ContextFragment.sensitivity` becomes `RESTRICTED`. The egress ceiling stays `INTERNAL`. Every product producer states its sensitivity explicitly; each value is listed with its reason in the implementation record. A producer with no known classification stays at the default and is excluded.

**A1-3 Tool correlation (EX-D2-07).** New predicate in `intergrax/llm/messages.py`: every `role="tool"` message with a `tool_call_id` must match an id of a preceding assistant tool call. Context assembly calls it after the merge and fails closed with a typed error, in every posture (a superset of "STRICT fail-closed"; no posture plumbing).

### 8.3 Red-first nodes (OP-B)

Node files follow RW_PLAN v13 rows NT-ROW-097/098/100. Each must fail with an assertion (not a collection or import error) at the pre-change commit; keep the log and its SHA256. The refusal nodes (01b, 04) import no symbol that is absent at the pin: they use `pytest.raises(Exception, match=...)` on the refusal message, so at the pin they fail because nothing is raised. The typed refusal messages contain `host-authority source` (A1-1) and `unmatched tool_call_id` (A1-3).

| Id | Node | Assertion | Expected at pin |
|----|------|-----------|-----------------|
| NT-RW-TRU-01 | `tests/unit/context/test_rw_trust_untrusted_never_system_role.py::test_untrusted_fragment_never_system_role` (parametrized: rag, websearch, longterm_memory, workspace, attachment, shared_context, graph_prior, custom, tool_output without id) | injection text appears in no `role=="system"` message | RED |
| NT-RW-TRU-01b | same file `::test_provider_cannot_claim_host_authority_source` | non-host provider emitting `SYSTEM_INSTRUCTIONS` is refused (`pytest.raises(Exception, match="host-authority source")`) | RED |
| NT-RW-TRU-01c | same file `::test_host_instructions_stay_system` | control | GREEN |
| NT-RW-TRU-02 | `tests/unit/context/test_rw_trust_egress_default_most_restrictive.py::test_unclassified_fragment_is_withheld_from_provider` | a fragment built without `sensitivity` is `RESTRICTED` and is excluded with `sensitivity.provider_egress_blocked` | RED |
| NT-RW-TRU-02b | same file `::test_explicit_internal_fragment_passes` | control | GREEN |
| NT-RW-TRU-04 | `tests/unit/llm/test_rw_trust_orphan_tool_call_id_strict.py::test_unmatched_tool_call_id_is_refused` | assembly with a non-empty unmatched id raises (`pytest.raises(Exception, match="unmatched tool_call_id")`); written against `merge_iterative_tool_feedback_messages` and `merge_fragment_messages` so it asserts at the pin | RED |
| NT-RW-TRU-04b | same file `::test_matched_tool_call_id_is_accepted` | control | GREEN |

Existing assertions to invert (record old and new line): NT-TRUST-01 (`test_trust_fail_closed.py:53`), NT-TRUST-03 (`test_context_formatter.py:60`), `test_session_history_provider.py:426`, `tests/qualification/pdc_x/d2/test_d2_context_fidelity.py:315` if instructions do not come from a host-authority source. No assertion is deleted or skipped.

### 8.4 Write set of this amendment

Product:
`intergrax/context/formatter.py`, `intergrax/context/contracts.py`, `intergrax/context/provider_lifecycle.py`, `intergrax/context/trusted_provider_bindings.py`, `intergrax/context/session_history.py`, `intergrax/context/source_fragments.py`, `intergrax/context/providers/legacy_bridge.py`, `intergrax/context/providers/session_semantic_recall.py`, `intergrax/context/providers/workspace.py`, `intergrax/llm/messages.py`, `intergrax/runtime/nexus/context/context_engine.py`, `intergrax/runtime/nexus/context/graph_assembly.py`, `intergrax/runtime/nexus/context/fragment_bridge.py`, `intergrax/runtime/nexus/context/codebase_engine.py`, `intergrax/runtime/nexus/context/ucl_orchestration.py`, `intergrax/runtime/nexus/artifacts/context_reference.py`, `intergrax/runtime/token_optimization/context_pack.py`, `intergrax/runtime/token_optimization/fixture_dataset.py`, `intergrax/runtime/token_optimization/regression.py`, `intergrax/scaffold/new_context_bundle.py`.

New tests: the three files of §8.3.

Existing tests (edit only to declare sensitivity or invert a pinned defect): `tests/integration/context/test_mem_xint6_cross_layer_e2e_certification.py`; `tests/qualification/ce_01/test_ce_01_gates.py`, `ce_02/test_ce_02_gates.py`, `pdc_x/d2/_support.py`, `pdc_x/d2/test_d2_context_fidelity.py`, `pdc_x/d8/test_xd09_spill_and_context_reference.py`, `trace_x/test_trace_x_p4_model_context_attribution.py`; `tests/unit/llm/test_messages.py` (holds NT-TRUST-02 `test_structured_transport_detection`: add the `user` context-block flattening cases of A1-1; its existing assertions stay unless A1-1 changes the expected value, then record old and new line); under `tests/unit/context/`: `budget/test_ce02_r1_budget_governance.py`, `budget/test_ce02_r1f_mandatory_classification.py`, `budget/test_ce02_r1h_provider_base_identity.py`, `budget/test_ce02_r1i_mandatory_provider_hard_budget.py`, `test_ce_02_r1d_safe_degradation.py`, `test_ce_maint_observability.py`, `test_ce_s6_s12_modules.py`, `test_context_contracts.py`, `test_context_formatter.py`, `test_context_planner.py`, `test_context_plugin_registry.py`, `test_legacy_bridge_providers.py`, `test_mem_xint5_cross_source_policy_pipeline.py`, `test_mem_xint5r2_hard_policy_invariant_envelope.py`, `test_mem_xint5r_authority_and_policy_replaceability.py`, `test_p1_9_provider_lifecycle.py`, `test_plan_native_degradation.py`, `test_session_history_provider.py`, `test_step_aware_ranker.py`, `test_trust_fail_closed.py`; under `tests/unit/runtime/`: `execution/test_agentic_tool_context_feedback.py`, `nexus/context/test_context_engine.py`, `nexus/context/test_context_compiler.py`, `nexus/context/test_uaep_assemble.py`, `token_optimization/test_context_pack.py`, `token_optimization/test_telemetry.py`.

Plus `governance/tickets/T-IGX-051-C.md`. Anything else is a new amendment.

### 8.5 Verification (one command per step, behind the pytest lock)

ENV (canonical §7.3): `uv sync --extra dev-ci --extra dev-ci-rag` (`test_rag_scope.py` needs `langchain-core`); every pytest command uses `-o cache_dir=<scratch>`, without `-p no:cacheprovider`.

1. Red (pre-change commit) and green: `uv run pytest tests/unit/context/test_rw_trust_untrusted_never_system_role.py tests/unit/context/test_rw_trust_egress_default_most_restrictive.py tests/unit/llm/test_rw_trust_orphan_tool_call_id_strict.py -o cache_dir=<scratch>`
2. Regression: `uv run pytest tests/unit/context tests/unit/llm tests/unit/runtime/nexus/context tests/unit/runtime/token_optimization tests/unit/runtime/execution/test_agentic_tool_context_feedback.py tests/unit/tools/providers/rag/test_rag_scope.py tests/qualification/ce_01 tests/qualification/ce_02 tests/qualification/pdc_x/d2 tests/qualification/pdc_x/d8 tests/qualification/trace_x tests/integration/context -o cache_dir=<scratch>`; known reds compared by node id and message with the same command at the pre-change commit.

### 8.6 Not covered by A1

EX-D2-05 beyond NT-TRUST-05 (NT-RW-TRU-03, window enforcement) and EX-L-05 / PDC-D2-R004 beyond NT-TRUST-06 (NT-RW-TRU-05, vector store double conformance and three reingest/takeover reds). They stay open residuals of this ticket and need A2 or an owner decision. No closure, PASS or FRZ claim.

### 8.7 Open questions (Operator)

| Id | Question | Recommendation | Consequence / cost |
|----|----------|----------------|--------------------|
| Q-TRU-01 | Trusted system sources | only `SYSTEM_INSTRUCTIONS`, `POLICY_OVERLAY`, host-bound | `TASK_MESSAGE` and `GRAPH_PRIOR` move to user role; model behaviour and prompts shift. History messages stored with `role=system` are replayed unchanged: confirm, or open a follow-up |
| Q-TRU-02 | Orphan tool id refusal in STRICT only or always | always | LAB flows with orphan ids start failing; avoids new posture plumbing |
| Q-TRU-03 | Change class default or lower ceiling to PUBLIC | class default | every unclassified producer must declare a class; large test edit set |
| Q-TRU-04 | EX-D2-05 / EX-L-05 residuals | A2 under the same ticket | a second digest |

### 8.8 To verify before approval

Static reading only. Not verified: whether the existing provider-id binding (`trusted_provider_bindings.py`: `builtin.system_instructions` and `builtin.policy_overlay` map to `SYSTEM_CONTEXT`) is sufficient for the "host-bound" refusal in `provider_lifecycle.py` (the binding file is in the write set for that case); whether any LLM adapter requires context in the system slot; which of the listed tests actually break. Write-set overlap with `T-IGX-051-A` must be checked against branch `af-a4-051a`.

## 9. Amendment A2: completion of the A1 tool-correlation and context-block bindings

Status: DRAFT, not approved. No digest is claimed here. Append-only: sections 1-8 stay unchanged; where A2 conflicts with §8, A2 governs. Read pin (pre-change commit of A2): `af03e9aaa3d79ec537be1d7ddd92e6d8287379e9` (branch `af-impl-051c`, A1 implemented, not merged). No product edit before this section is signed.

### 9.1 Facts at the read pin

F1, history exclusion drops injected context. `intergrax/runtime/nexus/context/context_compiler.py:162-172`: with `include_session_history=False`, `compile` keeps only `system` messages and the last `user` message. Since A1-1 every non-host context block is `role="user"` and tool observations are `role="tool"`, so RAG and all other non-host blocks are removed.
- Direct `ContextCompiler.compile`: the block is removed silently (scratch probe at the pin: result `['q']`).
- Through `DefaultNexusContextEngine` with one RAG fragment and one user turn: assembly is refused with `ValueError: ucl_final_compile_mutated_plan` (`context_engine.py:502-509`, same probe). So on the engine path it fails loudly, not silently. This corrects the A1 session note, which called the drop silent from static reading.
- The only product caller of `compile_chat_messages` with a message window is the engine, and it passes `provider_fragment_identity`.

F2, `mem_xint4`. Node `tests/unit/runtime/nexus/context/test_mem_xint4_single_context_composition.py::test_custom_recording_context_engine_used_by_ce_tool_loop` (`:302-322`) fails with `unmatched tool_call_id: 'tc-1'`. Root cause: the test stages an observation `tc-1` in `state.iterative_tool_output_blocks` while `messages` holds only a user turn. The product loop (`iterative_tool_context_assembly.run_ce_bounded_tool_loop`) appends the assistant tool-call message (`intergrax/runtime/nexus/context/iterative_tool_context_assembly.py:192-196`, built from the round's `materialized_tool_calls`, `:172`, `:195`) before it stages the blocks (`:197`). The A1-3 refusal is raised at `intergrax/llm/messages.py:396` (`validate_tool_call_correlation`), called from `intergrax/context/formatter.py:76`. The fixture is a shape the loop does not build; A1-3 refuses it as designed. The fix is in the test.

F3, reference fragment. `intergrax/runtime/nexus/artifacts/context_reference.py` `reference_fragment` defaults `tool_call_id` to the synthetic `artifact-ref:<artifact_id>`. No assistant message ever announces that id, so under A1-3 a default-built reference is always refused at assembly. Dropping the id instead is not enough: `intergrax/context/provider_lifecycle.py:301-310` refuses a `TOOL_OUTPUT` fragment without `tool_call_id` (PDC-D2-R009). No product caller of `reference_fragment` was found in `intergrax/`, `agents/` or `applications/`.

F4, `xd_09`. Three nodes of `tests/qualification/pdc_x/xd/test_xd_09_artifacts_context.py` fail with an unmatched id: `test_xd09_reference_as_shipped_reaches_the_engine_output` (synthetic id), `test_xd09_spilled_output_reference_survives_engine_compaction_and_resolves` and `test_xd09_evidence_artifact_survives_compaction_and_cannot_be_deleted` (`call-0`, `call-1`). `_assemble_under_pressure` builds a window with no assistant tool call, although `tests/qualification/pdc_x/d2/_support.py::provider_context` already accepts `answered_call_ids`. A scratch probe with the linked fragment and `answered_call_ids=("call-0",)` assembled, kept the marker and dropped the filler. These three nodes are outside §8.5 command 2 and were not run before A1.

### 9.2 Bindings

**A2-1 History exclusion removes history only.** With `include_session_history=False`, `ContextCompiler.compile` keeps: every `system` message; the last user message; every message whose `entry_id` has a `provider_fragment_identity` entry with a source other than `SESSION_HISTORY`; and, for each kept `tool` message, the assistant message that announces its id together with all `tool` messages answering that assistant message. Relative order is unchanged. The decision uses typed identity and tool-call ids only, never the `[context:` text prefix. A message without identity that is none of the above is dropped, as before. The result passes `validate_tool_call_correlation`.

**A2-2 No synthetic tool-call id.** `reference_fragment` takes `tool_call_id: str` as a required keyword argument and refuses a blank value with a `ValueError` naming `tool_call_id`. The `artifact-ref:` fallback is removed; the docstring states that the caller names the originating call. `provider_lifecycle.py` and A1-3 are not relaxed.

**A2-3 Fixtures follow the product loop shape.** In `mem_xint4` the window gets the assistant tool-call message announcing `tc-1`; the assertion `recording.assemble_calls == 1` is unchanged. In `xd_09` every reference fragment names a call id and `_assemble_under_pressure` announces those ids through `answered_call_ids`; its assertions are unchanged.

### 9.3 Red-first nodes (OP-B)

Same method as §8.3: each RED node fails on an assertion (or `DID NOT RAISE`), not on collection or import, at the read pin; keep the log and its SHA256.

New file H = `tests/unit/runtime/nexus/context/test_rw_trust_history_excluded_keeps_context_blocks.py`. New file R = `tests/unit/context/test_rw_trust_reference_fragment_requires_call_id.py`.

| Id | Node | Assertion | Expected at pin |
|----|------|-----------|-----------------|
| NT-RW-TRU-06 | H `::test_history_excluded_keeps_provider_context_block` | direct `compile` with a RAG identity entry: the block content is in `result.messages` | RED |
| NT-RW-TRU-06b | H `::test_history_excluded_engine_assembly_keeps_context_block` | engine assembly with one RAG fragment: the node catches `ValueError`, asserts none was raised, then asserts the block is in the assembled messages | RED |
| NT-RW-TRU-06c | H `::test_history_excluded_keeps_tool_exchange` | `[user, assistant(tool_calls tc-1), tool tc-1 with TOOL_OUTPUT identity]`: assistant and tool message are both in the result, in order | RED |
| NT-RW-TRU-06d | H `::test_history_excluded_still_drops_history` | a `SESSION_HISTORY` identity message and a plain prior assistant turn are absent | GREEN (control) |
| NT-RW-TRU-06e | H `::test_history_excluded_ignores_text_prefix_without_identity` | a prior user message starting `[context:rag:` with no identity is absent | GREEN (control) |
| NT-RW-TRU-07 | R `::test_reference_fragment_without_call_id_is_refused` | `pytest.raises((TypeError, ValueError), match="tool_call_id")` for the omitted and the blank id (two parameter cases) | RED |
| NT-RW-TRU-07b | R `::test_reference_fragment_with_announced_call_id_assembles` | explicit id announced by an assistant message: the marker reaches the engine output as a `tool` message | GREEN (control) |

Existing reds at the pin that A2 must turn green (recorded, not counted as red-first for product behaviour): the F2 node and the three F4 nodes.

Existing assertions to change (record old and new line, none skipped): `tests/qualification/pdc_x/p6_repair/test_p6r_d8_composition.py` `test_the_reference_fragment_is_a_valid_provider_observation` (`:60`, add an explicit id) and `test_the_default_call_link_is_stable_per_artifact` (`:78-82`, it pins the removed fallback: inverted to "a call without id is refused").

### 9.4 Write set of this amendment

| File | In §8.4 | Reason |
|------|---------|--------|
| `intergrax/runtime/nexus/context/context_compiler.py` | no | holds the F1 filter; A2-1 |
| `intergrax/runtime/nexus/artifacts/context_reference.py` | yes | A2-2 |
| `tests/unit/runtime/nexus/context/test_rw_trust_history_excluded_keeps_context_blocks.py` (new) | no | nodes TRU-06..06e |
| `tests/unit/context/test_rw_trust_reference_fragment_requires_call_id.py` (new) | no | nodes TRU-07, 07b |
| `tests/unit/runtime/nexus/context/test_mem_xint4_single_context_composition.py` | no | F2 fixture repair |
| `tests/qualification/pdc_x/xd/test_xd_09_artifacts_context.py` | no | F4 fixture repair; helper calls at `:154`, `:227` need the call id |
| `tests/qualification/pdc_x/p6_repair/test_p6r_d8_composition.py` | no | pins the removed fallback |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py` | yes | calls at `:151`, `:189` need the call id |
| `governance/tickets/T-IGX-051-C.md` | yes | implementation record |

`tests/qualification/pdc_x/d2/_support.py` is used unchanged. Anything else is a new amendment.

Mechanical commit: the pre-commit gate checks whole staged files. A file of this table with existing ruff debt gets one separate commit with ruff safe fixes, format and `noqa` only. At the pin one such finding is known among the four newly added existing files: `I001` in the `mem_xint4` file.

### 9.5 Verification (ENV as §8.5; one command per step, behind the pytest lock, Git Bash, from the worktree root)

1. Red at the read pin (new test files only, product unchanged), then green after the change:

```bash
mkdir -p .tmp/proof/051c-a2 && python /d/Projekty/_wt/_locks/_acquire.py && { uv run --extra dev-ci --extra dev-ci-rag pytest tests/unit/runtime/nexus/context/test_rw_trust_history_excluded_keeps_context_blocks.py tests/unit/context/test_rw_trust_reference_fragment_requires_call_id.py -o cache_dir=D:/Projekty/_wt/_scratch/af-impl-051c/cache > .tmp/proof/051c-a2/nodes.log 2>&1; rm -f /d/Projekty/_wt/_locks/pytest.lock; tail -n 40 .tmp/proof/051c-a2/nodes.log; }
```

2. Regression (background run), at the read pin for the baseline and after the change; reds compared by node id and message:

```bash
mkdir -p .tmp/proof/051c-a2 && python /d/Projekty/_wt/_locks/_acquire.py && { uv run --extra dev-ci --extra dev-ci-rag pytest tests/unit/applications tests/unit/context tests/unit/llm tests/unit/runtime/nexus/context tests/unit/runtime/token_optimization tests/unit/runtime/execution/test_agentic_tool_context_feedback.py tests/unit/tools/providers/rag/test_rag_scope.py tests/qualification/ce_01 tests/qualification/ce_02 tests/qualification/pdc_x/d2 tests/qualification/pdc_x/d8 tests/qualification/pdc_x/xd/test_xd_09_artifacts_context.py tests/qualification/pdc_x/p6_repair/test_p6r_d8_composition.py tests/qualification/trace_x tests/integration/context -o cache_dir=D:/Projekty/_wt/_scratch/af-impl-051c/cache > .tmp/proof/051c-a2/regression.log 2>&1; rm -f /d/Projekty/_wt/_locks/pytest.lock; tail -n 40 .tmp/proof/051c-a2/regression.log; }
```

For the baseline run the two new test files are absent. Expected after the change: the F2 and F4 nodes green, no red that is absent from the baseline. The 28 reds carried from A1 verification stay recorded and are not addressed here. `tests/unit/applications` was not part of the A1 runs: its reds, if any, are established by the A2 baseline run; a change needed there is a new amendment.

3. `uv run python -m scripts.governance.igx_gov ticket`

### 9.6 Not covered by A2

EX-D2-05 beyond NT-TRUST-05 and EX-L-05 / PDC-D2-R004 beyond NT-TRUST-06 (§8.6) stay open residuals of this ticket (see Q-A2-02). With `include_session_history=False`, a base window that already holds prior turns is still changed by the compiler after planning and therefore still refused with `ucl_final_compile_mutated_plan`. Budget degradation of a kept tool exchange and the position of `user` context blocks between an assistant tool call and its result are not changed. No closure, PASS, G2, M3 or FRZ claim.

### 9.7 Open questions (Operator)

| Id | Question | Recommended default | Consequence / cost |
|----|----------|---------------------|--------------------|
| Q-A2-01 | Shape of a reference fragment without a real call | require a real `tool_call_id` (A2-2) | public helper signature changes; no product caller found; p6r, d8 and xd09 tests edited. Alternative (drop the id, render as a `user` block) needs a relaxation of PDC-D2-R009 in `provider_lifecycle.py` |
| Q-A2-02 | Q-TRU-04 settled "residuals in A2"; the approved A2 preparation does not include them | move EX-D2-05 and EX-L-05 to an A3 under the same ticket | the A1 and A2 fix can be reviewed and landed sooner; one more digest. Alternative: extend A2 before signing |
| Q-A2-03 | `state.iterative_tool_output_blocks` is never cleared, and `provider_source_adapters.tool_inputs_from_rows` invents `tool-<index>` for a row without id | leave both fail-closed; record as a follow-up of this ticket | a second tool loop on the same state, or an id-less row, would be refused. Fixing either widens the write set |
| Q-A2-04 | Does A2-1 keep the announcing assistant turn although history is excluded | yes, it belongs to the kept observation | the assistant text of that turn reaches the model; dropping it would leave an orphan tool message |

### 9.8 To verify before approval

Verified by a scratch probe at the pin: F1 both paths, and the announced-id repair for one linked `xd_09` fragment. Not verified: the full A2 change (nothing was edited); the result of `tests/unit/applications` (it holds callers with `include_session_history=False`) at the pin or under A2-1; that the F2 and all F4 nodes turn green after A2-3; that UCL keeps `entry_id` for every kept message in all strategies; whether any flow runs the CE tool loop twice on one state or sends id-less tool rows (Q-A2-03; only static search: one caller of `run_ce_bounded_tool_loop`, `tool_loop.py`); write-set overlap with branches other than `af-w1-051a` (for the files added here, `git diff --name-only 92370b20c..af-w1-051a` at `d52af82fe` shows none).
