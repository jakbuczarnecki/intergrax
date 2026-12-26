# IIS-W5-06 Task-appropriate model routing

Phase A candidate. Base: `8638948ab1`. Nothing below was proven by a test run; no live provider was called.

## What exists

| Mechanism | Where | Used by a host |
|---|---|---|
| Hint ordering of primary and fallbacks | `llm_adapters/registry/model_router.py` `ModelRouter.ordered_profiles` | `registry/profile.py` `create_adapter_with_failover`; `runtime/wiring/llm_resolver.py` |
| Rule evaluation with allow-list | `llm_adapters/routing/evaluator.py` `LLMRoutingEvaluator` | `runtime/wiring/llm_resolver.py` `evaluate_llm_routing`, `RoutingEvaluatingLLMAdapter` |
| Failover authorisation | `llm_adapters/registry/failover_policy.py` `assert_failover_chain_authorized` | `create_adapter_with_failover`; restrictive only when an `LLMRoutingProfile` exists |
| Live routing hint (AHI) | `applications/_shared/llm_routing_wiring.py` `resolve_live_model_routing_wiring` | Product hosts with the adaptive loop; consumed, not changed |

## Added

`ModelRouter.select_for_task` (same router, same decision record with four new defaulted fields).

| Rule | Behaviour |
|---|---|
| Eligibility | Permitted, not declared ineligible, not declared unavailable, at or above the floor for the task complexity |
| Order | Cheapest qualified first; with the `quality` hint, highest declared quality first; ties keep declared order |
| Fallback | Only the rest of the returned chain; empty chain means no model |
| Unknowns | Quality, cost, availability and cost basis are recorded as `unknown`; unknown quality fails a floor |
| Deterministic path | `requires_model=False` returns without looking at any profile |

## State

| Question | Answer |
|---|---|
| Code exists | Yes |
| Wired to a host | No. No host declares quality figures, floors, costs per profile or task complexity |
| Behaviour proven | No; tests written, not run |

## Needed changes outside this task's write scope

| File or owner | Change |
|---|---|
| `llm_adapters/contracts/llm_profile.py` or host configuration | Declared quality and complexity floors. `LLMProfile.options` is not usable: it is passed to the adapter constructor |
| `runtime/wiring/llm_resolver.py` | Call `select_for_task`, build the failover chain from its result (not from `ordered_profiles`), trace the decision |
| `runtime/execution/budget` (IIS-W5-07) | Per-profile declared cost and price table digest as `declared_cost` / `cost_basis` |
| `llm_adapters/registry/profile.py` | `create_adapter_with_failover` must accept the qualified chain |

## Limits of the existing path

| Finding | Where |
|---|---|
| `cheapest` and `fastest` reorder by position, not by any price or latency | `model_router.py` `ordered_profiles` |
| Without an `LLMRoutingProfile`, failover candidates are not restricted | `failover_policy.py` `default_failover_eligibility_policy` |
| Profile identity is `provider:model`; two endpoints of one model are not distinguished | `routing/evaluator.py` `profile_identity` |

## Phase B must run

`tests/unit/llm_adapters/test_model_router_task_selection.py`, the existing router, routing and failover tests,
and after host wiring: profile-matched trials, quota and failure traces, cost and quality comparison.
