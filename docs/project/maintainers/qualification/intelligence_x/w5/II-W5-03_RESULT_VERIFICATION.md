# IIS-W5-03 Result verification and alternatives

Phase A candidate on branch `ii-w5-03-result-verification`, base `9023dfab8e`. No test was run.

## Before

`RuntimeToolInvoker` accepted any output of the exact declared type (`invoker.py` `_validate_output`). No post-result
check existed (W1-01 M18 NOT_FOUND); `tool_verify_hooks.py` held only the high-risk approval gate.

## Changed

| Item | Where |
|---|---|
| Declarations: `result_invariants`, `result_reference_fields` | `tools/core/contracts.py` `ToolContract`. No existing field could carry them: `semantic_evidence_reference` is one static string per tool |
| Verdict `verified` / `not_verified` / `rejected` | `tool_verify_hooks.py` `review_tool_result`: exact type, schema revalidation, invariants, reference fields |
| Wiring, every caller of the invoker | `invoker.py` `RuntimeToolInvoker.invoke` |
| Rejection | `ToolExecutionResult.fail(QUALITY_ERROR)`, effect certainty unchanged |
| Alternatives | `tool_loop.py` `_finish_canonical_tool_invocation` (planner patterns and public pattern bridge) |
| Eligible set | `plan_context_invocation.py`: ids marked `eligibility: eligible` in the W5-01 selection record |
| Record per attempt | Trace `intergrax.diag.tools.result_verification` (tool, verdict, reason, receipt, alternative); `raw_trace["replaced_attempts"]` |

## Alternative rules

All must hold: recoverable failure (`quality`, `timeout`, `dependency`, or a tool error that started); failed and
replacement tools both without side effects; same non-empty `category`; replacement accepts the same argument names;
replacement is in the eligible set and not yet tried. Count per call is bounded by `max_tool_iterations`. Each
replacement goes through the invoker again (governance, policy, idempotency with its own key) and the tool-call budget.

## Limits

| Limit | Detail |
|---|---|
| Declarations | IMPLEMENTED for `security.summarize_findings`, `health.check_profile`, `filesystem.list`, `filesystem.glob`, `filesystem.read_text`, `filesystem.write_text`, `cache.get`, `workspace.search`, `eval.summarize_release`, `message_bus.enqueue` (their `bundle.py`; tests `tests/unit/runtime/nexus/tools/test_shipped_tool_result_invariants.py`). Every other built-in tool is `not_verified` |
| Idempotency and boundary events | Recorded inside the invoker before the verdict: they state the physical completion. A replay is verified again |
| Recovery redrive | `invoker.py` `invoke_sanctioned_physical_redrive` does not apply the verdict (ERL path) |
| No alternatives | `catalog_dispatch.py` (tool named by the caller), `patterns/deterministic_chain.py`, the gateway, `runtime/nexus/context/iterative_tool_context_assembly.py` (sets no eligible set), and hosts without tool selection |
| Native transcript | The replacement's output answers the original tool call id |
| Goal-level verification | Not done here; stays with Decision Verification (W6-06) |

## Phase B must run

`tests/unit/runtime/nexus/tools/test_tool_result_verification.py`, the existing tool invoker, tool loop, idempotency and
verify-hook tests, and a host fixture with a malformed result and a permitted alternative.

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w5_03_hosted_tool_alternative.py`: with the shipped invoker, a rejected planned call is replaced by the permitted alternative (through `nexus.capability_plan` naming both tools; the model planner is scripted).

Repaired: a `nexus.tools` request that names no tool offers the planner the effective allowed set, never wider, and a call outside that set is refused before it runs, for every pattern and the plugin bridge (`PERMISSION_ERROR`, effect not started, `tool_call_refused` trace). `test_iis_w5_03_hosted_tool_permission.py`, `tests/unit/runtime/nexus/tools/test_iis_permitted_tool_enforcement.py`.

Repaired 2027-01-01: the patterns pass `tool_choice` to the planner; the shipped `CatalogToolPlanner.plan_tools` now takes it and hands it to the planning service (`tests/unit/runtime/nexus/tools/test_single_pass_shipped_planner.py`). Before that the shipped planner could not run under `single_pass`.
