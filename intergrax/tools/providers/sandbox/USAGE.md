# Sandbox tool bundle

**Bundle id:** `sandbox`  
**Tools:** `sandbox.exec`

## Dependencies (`ToolWiringContext`)

| Field | Required | Purpose |
|-------|----------|---------|
| `sandbox_session` | Yes | Active `SandboxSession` from `intergrax/runtime/sandbox/` |

Tier-3 example:

```python
from intergrax.runtime.sandbox.session import SandboxSession
from intergrax.tools.contracts.tool_profile import ToolProfile
from intergrax.tools.registry.bootstrap import register_default_tools
from intergrax.tools.registry.factory import build_registry_from_profile
from intergrax.tools.registry.wiring import ToolWiringContext

register_default_tools()
session = SandboxSession.create(base_dir, tenant_id="t1", task_id="task-1")
ctx = ToolWiringContext(sandbox_session=session)
registry = build_registry_from_profile(ToolProfile(enabled=["sandbox.exec"]), ctx=ctx)
```

## Run tenant

A run uses a sandbox session only when its tenant equals the session's `tenant_id`, compared exactly.
`RuntimeToolInvoker` puts the run's tenant on the request; a direct caller of the sandbox or CodeCraft
services sets `ToolWiringContext.run_tenant_id`. A missing run tenant or session tenant refuses
(`sandbox_run_tenant_missing`, `sandbox_session_tenant_missing`, `sandbox_tenant_mismatch`).

Lab hosts: a session opened under a label tenant serves only runs that carry the same label. A host
composed without a tenant opens its session under `harness`, so only runs labelled `harness` may use it.

CodeCraft gap synthesis: `CodeCraftOrchestratorGapSynthesisPort` requests carry no run tenant. Whoever composes
the port must set `run_tenant_id` on its wiring context, otherwise it refuses.

## Allowlisted operations

Default: `echo`, `read_file`, `write_file`, `list_files` (see `DEFAULT_SANDBOX_OPERATIONS`).

## Agent allow-list

```python
AgentContract(allowed_tools=["sandbox.exec"], ...)
```
