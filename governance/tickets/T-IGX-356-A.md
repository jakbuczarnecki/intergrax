# T-IGX-356-A | Repair the red tests blocking the W3 closure of T-IGX-043-D, 051-I and 043-N

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- Skill bridge in tool selection (product defect): `SkillPackSelectionStrategy` bound and resumed skill packs
  without the host prompt registry and policy bundle, so a skill with prompt instructions or policy fragments
  failed closed on that path. `ToolSelectionContext` now carries both from `RuntimeContext`. The fail-closed
  check itself is unchanged.
- ME-15 execution binding: the test called the canonical binding without the now required prompt registry.
  It supplies one, asserts the prompt pin, and asserts that binding without a registry is still refused.
- U3 closure gate: three tests read modules that had moved. They read the canonical execution modules, and the
  invoker construction ban covers the whole agent trees instead of three files.
- Nexus finalization hook tests: the scope was opened without governance identity, so PRE_MODEL refused the
  run before finalization. Both scopes bind the identity of the request under test.

## Test contract

- `uv run pytest tests/integration/marketplace/test_me15_marketplace_skill_composition_e2e.py tests/unit/runtime/architecture/test_platform_execution_unification_u3_agent_plugin_execution_closure.py tests/unit/runtime/nexus/test_nexus_loop_finalization_hook_failure.py tests/unit/runtime/nexus/tools/test_tool_selection_strategy.py -q`

## Write set

- `governance/tickets/T-IGX-356-A.md`
- `intergrax/runtime/nexus/tools/patterns/parallel_semantic_batch.py`
- `intergrax/runtime/nexus/tools/plan_context_invocation.py`
- `intergrax/runtime/nexus/tools/tool_selection.py`
- `tests/integration/marketplace/test_me15_marketplace_skill_composition_e2e.py`
- `tests/unit/runtime/architecture/test_platform_execution_unification_u3_agent_plugin_execution_closure.py`
- `tests/unit/runtime/nexus/test_nexus_loop_finalization_hook_failure.py`
- `tests/unit/runtime/nexus/tools/test_tool_selection_strategy.py`

## Lifecycle state

ready_for_audit

## Review

Review: PASS @ e1ea788a60dabfd0eefed1ca18029369bcf59eb1
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
