# ECS-S5-13 D6-11: flows that can reach a tenant scope check without a resource tenant

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
(item ECS-S5-13, row D6-11; Q3 red-first). Decision: OPD-101. Product change commits: `ff56e98fb3`, `1eee6571bd`, `2b9088e2b6`.
Made by the implementer. Static search over `intergrax/`, `agents/` and `applications/`; not an independent review.

## The rule and its two callers

| Request tenant | Resource tenant | Declared global | Result |
|---|---|---|---|
| present | same | no | allow |
| present | other | no | deny |
| present | none or blank | no | deny (changed) |
| present | none or blank | yes | allow |
| present or none | present | yes | deny (contradiction) |
| none | present | no | deny |
| none | none | any | unchanged: each caller's `allow_unscoped` |

- `intergrax/runtime/security/tenant_scope.py`: `tenant_scope_denial_reason`.
- Caller 1: `TenantSecurityMiddleware` in `intergrax/applications/_shared/application_security_wiring.py`
  (`BEFORE_TASK_INTAKE` only, `allow_unscoped=False`).
- Caller 2: `PluginSecurityDefenseMiddleware` in `intergrax/runtime/security/defense_plugin.py`
  (`allow_unscoped=True`, at whatever hook points a plugin declares; the shipped bundle declares
  `BEFORE_TOOL_CALL`, `intergrax/runtime/security/defense_registry.py:25`; an external
  `intergrax.security_defenses` plugin may declare any hook point).

The declaration is `MiddlewareExecutionSubjectFacet.resource_is_global`
(`intergrax/contracts/middleware_hook_semantics.py`): a strict boolean, default false. Only code that builds the
typed subject can set it. No builder reads it from runtime state, request or task metadata or tool arguments.

## Flows

| # | Construction (file:line) | Hook points | Before the change | Verdict | Effect of the change |
|---|---|---|---|---|---|
| F1 | `runtime/hooks/tool_hooks.py:30-64` (from `runtime/nexus/tools/tool_gateway.py:105`) | `BEFORE_TOOL_CALL`, `AFTER_TOOL_CALL` | both tenants = `state.tenant_id`, which raises when empty | carries tenant | none |
| F2 | `runtime/hooks/nexus_lifecycle_hooks.py:39-73` | intake, classification, planning, finalization | `resource_tenant_id_for_task(task)`, falls back to the validated `task.tenant_id` | carries tenant | allow/deny unchanged; a metadata override can only match or deny |
| F3 | `runtime/nexus/context/context_manager.py:191-213` | `BEFORE_CONTEXT_BUILD`, `AFTER_CONTEXT_BUILD` | resource tenant omitted | may omit | now names the task's resource tenant |
| F4 | `runtime/nexus/uaep/uaep_executor.py:327-343` | context build, step, `AFTER_LLM_OUTPUT`, validation | resource tenant omitted | may omit | now names the request tenant |
| F5 | `runtime/hooks/llm_hooks.py:30-51` | LLM inference and output | resource tenant omitted; no production caller | may omit | unchanged, left denied when a request tenant is present |
| F6 | `runtime/hooks/governance_hooks.py:39` (from `runtime/nexus/orchestration/lifecycle_bridge.py:68`, `runtime/nexus/retry/retry_engine.py:120`, `runtime/nexus/uaep/uaep_executor.py:637,677`) | governance points | no subject, both absent | may omit both | none |
| F7 | `runtime/nexus/execution/graph_executor.py:868` | agent selection | no subject | may omit both | none |
| F8 | `runtime/nexus/execution/graph_executor.py:1336` | handoff | no subject | may omit both | none |
| F9 | `runtime/human/hitl_hooks.py:55` | human approval | no subject | may omit both | none |
| F10 | `runtime/task_memory/memory_view.py:264` | memory write (hook registry, not the two callers) | no subject | does not reach the callers | none |
| F11 | `runtime/hooks/middleware_context_builders.py:87-92` (`subject_from_runtime_state`) | none; no production caller | copies what runtime state holds | may omit | unchanged; never reads `resource_is_global` |

All paths above are under `intergrax/`. `agents/` and `applications/` construct no hook context or subject.

## Why F3 and F4 carry the tenant and are not global

The resource at those points is the context, step and output of the run or task that the hook belongs to. The run
is owned by the request tenant and the task by its tenant (or by the resource tenant its trusted intake check
already uses, F2). Naming that owner is stating whose resource it is, not copying the request tenant into a foreign
resource.

## Global flows and flows left denied

- Production flows that are legitimately global: none found. No producer declares `resource_is_global`.
- Left denied: F5 (`llm_hook_context`), which has no production caller. A future caller has to supply the owner
  tenant.

## Residual limits

- A hook with neither tenant keeps the old behaviour of each caller (F6 to F9).
- Fixed, no longer a limit: F3 ignored the hook results, so a block did not stop graph context assembly. Since
  `1eee6571bd` it applies the UAEP hook guard and the graph node fails with the reason. `MODIFY` is still not
  applied on this path.
- The search is static: a hook context built dynamically or by third-party host code is outside it, and such a
  context is denied when it has a request tenant and no resource tenant.
