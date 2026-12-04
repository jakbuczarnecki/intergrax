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
