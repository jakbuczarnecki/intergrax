# ECS-S3-05 residual nodes: retained run record (EQOA-A2-046)

- Revision: `3b074fe1987ef0beaa81454a4059437c3467915f` (PR #1577 branch, clean tree). `intergrax/`, `agents/`, `applications/` and `tests/` are identical to `development` `e4f72c4ec`.
- Command: `uv run pytest "applications/governed_contractor_application/tests/host/test_gr6_wire_production_decision_governance.py::test_strict_host_composition_wires_agent_boundary_and_integration" "tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py::test_npsc42_orchestration_backend_access_confined_to_allowlist" -v`
- Exit code: 0
- Scope: these two nodes only. This is an implementer run, not an independent audit; no qualification status changes.

## Log

```text
============================= test session starts =============================
platform win32 -- Python 3.12.11, pytest-8.4.2, pluggy-1.6.0 -- D:\Projekty\intergrax\.claude\worktrees\agent-a3f544b7eba0f3027\.venv\Scripts\python.exe
cachedir: build\pytest\38864-9db2561d\pytest-cache
rootdir: D:\Projekty\intergrax\.claude\worktrees\agent-a3f544b7eba0f3027
configfile: pyproject.toml
plugins: anyio-4.12.1, Intergrax-ai-0.1.0, asyncio-0.25.3
asyncio: mode=Mode.AUTO, asyncio_default_fixture_loop_scope=None
collecting ... collected 2 items

applications/governed_contractor_application/tests/host/test_gr6_wire_production_decision_governance.py::test_strict_host_composition_wires_agent_boundary_and_integration PASSED [ 50%]
tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py::test_npsc42_orchestration_backend_access_confined_to_allowlist PASSED [100%]

============================== warnings summary ===============================
applications\governed_contractor_application\tests\host\test_gr6_wire_production_decision_governance.py:65
  D:\Projekty\intergrax\.claude\worktrees\agent-a3f544b7eba0f3027\applications\governed_contractor_application\tests\host\test_gr6_wire_production_decision_governance.py:65: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================== 2 passed, 1 warning in 103.54s (0:01:43) ===================
```
