# WP-G triage of two static readings at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P326)

Recorded from the independent row auditor's reply (item id in the title). Nothing was committed or changed in the repository; the throwaway worktree is removed.

Reading A is CONFIRMED. Reading B is CONFIRMED as library behaviour, but no shipped host reaches it.

## Reading A (tenant): CONFIRMED, severity High

**Basis**
- The model can see the argument: `tools/providers/rag/contracts.py:20`.
- `service.py:66-80` uses it, and the run's tenant is never consulted.
- `scope.py:65-97` builds a manager for the requested tenant when `integration_profile` is wired.
- `handler.py` is a plain service handler, so it ignores `run_tenant_id`, which the invoker does set (`invoker.py:2206-2207`).
- The planner validates model arguments and passes them through unchanged (`tool_planning_service.py` near lines 297 and 429).

**Probe output** (real retrieval, manager and Chroma store code; the Chroma SDK client is replaced by an in-memory one; wired tenant is `tenant-a`):

| `tenant_id` argument | Profile wired | No profile |
|---|---|---|
| none or `tenant-a` | tenant-a data | tenant-a data |
| `tenant-b` | **`SECRET OF tenant-b` returned** | refused, `tenant_scope_conflict` |

**Reachability** (static reading only)
- **Model planner:** `rag.retrieve` is offered when there are no plan tool ids and no tool-access policy (`tool_selection.py:77`). It is filtered out when plan ids constrain the planner (`catalog_dispatch.py:42`).
- **Agent code, and MCP catalog invocation where an operator configures it:** both can pass the argument (`mcp_catalog_invocation_bridge.py:289-321`). MCP takes the identity from the principal, but the tool input is free.
- **Conditions:** a vector backend holding more than one tenant, with `integration_profile` wired. A profile that pins a different vector-store `tenant_id` makes the build raise (`integration_vectorstore.py:36-56`), so it refuses.
- **Related:** with no argument, the tool uses the wired manager's tenant, not the run's tenant.

**Rows at T4, changes**

| Row | New verdict |
|---|---|
| FRZ-TEN-04 | PASS to **FAIL** |
| FRZ-TEN-11 | PASS to **FAIL** |
| FRZ-TEN-02 | PASS to **NOT DETERMINABLE** |
| FRZ-TEN-05 | PASS to **NOT DETERMINABLE** |
| FRZ-TEN-12 | stays PASS, but I know of no adversarial test for this argument |

TEN therefore goes from 12 PASS to 8 PASS, 2 FAIL and 2 ND.

**Closing it needs a product change and a new pin.** Bind the RAG handler to `run_tenant_id`, refuse a mismatch or a missing run tenant, and add a negative test. I do not recommend recording a cross-tenant read as a limitation; only the Operator could accept that.

## Reading B (sandbox): CONFIRMED in code, not reachable on a shipped host, severity Low

**Basis**
- `exec_ctx_isolation.py:28-32` returns `SandboxSessionManager()` whatever the posture.
- The ACP shim calls it (`acp_uaep_shim.py:182-186`). It opens a session only if the request metadata carries the sandbox flag.
- This default skips the explicit sandbox root that guarded composition requires (`sandbox_wiring.py`, `wire_sandbox_sessions`).
- The default session also replaces the host's registered session for that call (`tools/invocation_wiring.py:119`).

**What the default permits**
- Only `echo`, `write_file`, `read_file` and `list_files` (`sandbox_runtime.py:28-30`).
- Files stay in a contained directory under `INTERGRAX_SANDBOX_ROOT`, or else `build/sandbox_sessions`.
- It permits no `run_python`, `run_script` or `browser_fetch`.
- `sandbox.exec` still requires isolation authority and a matching tenant (`tools/providers/sandbox/service.py`).

**Reachability**
- The shim runs only with host-injected hooks. The default hooks attach nothing.
- The hooks come from `build_acp_session_host_context` or `build_acp_session_host_from_harness`. I found no caller of the latter in non-test code, and the former is called only by the latter.
- A JSON caller cannot inject the host context, because a non-instance is dropped (`runtime_request_bridge.py:55-56`).
- An embedder using that public helper for direct `agent.run()` would reach it.

**Rows:** this bears on FRZ-SEC-04 and SEC-05, and neither verdict changes. It can be a recorded limitation, with no new pin needed. A later fix would be to refuse in strict posture when no manager is bound. For FRZ-HRN-08 row G, which is the harness auditor's row, the input is that this is a real fallback with no shipped path to it. I did not re-rate that row.

## Not verified
- No end-to-end run through the planner, invoker, MCP or an ACP host. The probe called `perform_rag_retrieve` directly.
- I did not confirm which shipped host and profile combination meets all the Reading A conditions. Lab, dispute_sim and governed_contractor list `rag.retrieve`; legal has RAG off by default.
- Other vector backends were not probed.
- `rag.ingest_document` takes `tenant_id` from arguments in the same way (`ingest_service.py:27`). The index lifecycle and graph maintenance tools appear to as well. None of these were probed, and they should be checked in the same fix.
- Reading B was settled by reading only, with no probe.

DONE: A CONFIRMED (High, needs a product fix and new pin; TEN-04 and TEN-11 FAIL, TEN-02 and TEN-05 ND); B CONFIRMED in library code only (Low, recordable limitation; no SEC verdict change).
