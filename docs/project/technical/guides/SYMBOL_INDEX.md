# Symbol index (F5 — token-efficient code lookup)

Use this **before** repo-wide semantic search. Grep the path directly.

| Symbol | Primary definition |
|--------|-------------------|
| `HarnessKernel` | `intergrax/runtime/kernel/step_kernel.py` L175 |
| `NexusLoop` | `intergrax/runtime/nexus/nexus_loop.py` L251 |
| `StepOutcome` | `intergrax/agents/authoring/step_outcome.py` L20 |
| `AgentStepContext` | `intergrax/contracts/agent_step_context.py` L16 |
| `AgentRunRequest` | `intergrax/contracts/agent_run.py` L132 |
| `AgentRunTrace` | `intergrax/contracts/agent_run_trace.py` L110 |
| `ToolRuntime` | `intergrax/runtime/nexus/tools/tool_runtime.py` L124 |
| `PolicyEngine` | `intergrax/runtime/policy/policy_engine.py` L46 |
| `RuntimeEvent` | `intergrax/contracts/runtime_event.py` L44 |
| `UnifiedTaskRunner` | `intergrax/runtime/task/unified_task_runner.py` L22 |
| `HarnessApplication` | `intergrax/applications/harness/app.py` L29 |
| `ApplicationHost` | `intergrax/harness/application_host.py` L14 |
| `AgentRegistry` | `intergrax/runtime/registry/agent_registry.py` L37 |
| `CapabilityGraph` | `intergrax/runtime/architecture/capability_graph.py` L71 |
| `CognitiveAgent` | `intergrax/agents/authoring/patterns/base.py` L34 |
| `DecisionRecord` | `intergrax/contracts/uaep_decision_record.py` L14 |
| `IntegrationProfile` | `intergrax/integrations/contracts/integration_profile.py` L68 |
| `ContextEngine` | `intergrax/context/protocols.py` L169 |
| `StepLLMRouter` | `intergrax/agents/authoring/llm_router.py` L121 |
| `EffectiveAgentRunEnvironment` | `intergrax/agents/run_environment.py` L35 |

## Common paths

| Area | Path |
|------|------|
| Nexus core | `intergrax/runtime/nexus/` |
| Orchestration | `intergrax/runtime/nexus/orchestration/` |
| Tool runtime | `intergrax/tools/` |
| Agent contracts | `intergrax/contracts/agent_contract_meta.py` |
| Tier-3 hosts | `applications/` |
| Tier-2 agents | `agents/` |

Regenerate: `uv run python scripts/docs/generate_symbol_index.py`
