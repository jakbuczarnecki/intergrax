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

## Wiring (branch `ii-w5-07-wiring`)

| Point | Code |
|---|---|
| Declaration | `llm_adapters/contracts/llm_profile.py` `LLMProfile.declared_quality`, `quality_floors` (on the primary profile); omitted from serialization when absent |
| Selection | `runtime/wiring/llm_resolver.py` `select_qualified_profiles`, only with floors and at least one declared quality |
| Chain | `registry/profile.py` `create_adapter_with_failover(qualified_chain=...)`; empty chain raises `NoQualifiedLLMProfileError` |
| Trace | log record with candidates, reason, cost basis; `peek_model_routing_decision(adapter)` |
| Cost | price of 1000 input plus 1000 output tokens from the ledger price source; same `price_ref@digest` text |
| Adapter cache | `routing/evaluating_adapter.py` `_evaluation_cache_key` includes the task class when floors exist |

## State

| Question | Answer |
|---|---|
| Code exists | Yes |
| Wired to a host | Resolver path yes; no host declares quality or floors, so behaviour is unchanged |
| Behaviour proven | No; tests written, not run |

Open limits:

- A task class without a declared floor is refused (router fail-closed). The task class may come from the
  `capability` metadata key. With no task class, no floor is applied.
- The ledger records `price_basis` only when a cost limit loads a price source.
- `resolve_runtime_llm_profile` reports the declared profile, not the qualified selection.
- The decision is not a runtime event; it is a log record and a per-adapter record.
- Availability and per-profile ineligibility are not supplied by the resolver (recorded as unknown).

## Limits of the existing path

| Finding | Where |
|---|---|
| `cheapest` and `fastest` reorder by position, not by any price or latency | `model_router.py` `ordered_profiles` |
| Without an `LLMRoutingProfile`, failover candidates are not restricted | `failover_policy.py` `default_failover_eligibility_policy` |
| Profile identity is `provider:model`; two endpoints of one model are not distinguished | `routing/evaluator.py` `profile_identity` |

## Phase B must run

`tests/unit/llm_adapters/test_model_router_task_selection.py`, `test_iis_w5_06_resolver_wiring.py`, the existing router, routing and failover tests,
and after a host declaration: profile-matched trials, quota and failure traces, cost and quality comparison.

Update 2027-01-01: `tests/unit/llm_adapters/test_iis_w5_06_no_vendor_in_selection.py` asserts that model routing names no vendor.
