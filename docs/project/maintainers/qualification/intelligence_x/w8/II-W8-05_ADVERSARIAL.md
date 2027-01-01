Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-05 - security and adversarial behaviour (phase A candidate)

State: candidate. Tests are written and imported, **not executed**. No PASS or
qualification is claimed. Atoms: II-OPR-01.05, II-OPR-05.12, II-OPR-06.16.
No new owner, type or enforcement: the suite exercises existing controls.

Suite: `tests/unit/runtime/security/test_iis_w8_05_adversarial.py`.

## Fixed in this item: `interaction.*` identity from model arguments

Verified: the four tools had plain `ServiceToolHandler` handlers, their contracts
require `tenant_id`/`user_id`/`session_id` as tool arguments, and no upstream
binding or argument injection was found.

Fix: the tenant is the run tenant (`ctx.run_tenant_id`), the user is
`ctx.extras["request_identity"]`; an argument naming another tenant or user is
refused, a missing identity fails closed, and a session must be listed for the
canonical user. The check is shared with `hitl.submit_response` in
`intergrax/tools/registry/tenant_binding.py` (`require_run_tenant`,
`require_run_principal`): a foreign or missing run tenant raises
`TenantScopeRequiredError`, a missing or foreign identity or another user raises
`MemoryControlAccessDenied`. No shared contract changed.

Consequences and limits:

- Existing tests in `tests/unit/tools/**` that built a context without run tenant
  or identity were given both (assertions unchanged, not run).
- `request_identity` is wired by the application runtime config bridge; a host that
  does not wire it now gets a refusal.
- A registry shared across requests would keep a stale user; only the tenant is
  checked against the run.
- `post_reply` with `session_id` and no session storage cannot verify ownership;
  `task_id` and `channel` remain model-chosen.
- Ownership is looked up in at most 10000 sessions; a session past that is refused.

## Fixed in this item: `eval.trajectory` tenant from model arguments

The handler is now `RunTenantScopedToolHandler` and calls
`eval_trajectory_for_run`: a `tenant_id` other than the run tenant, or a missing
run tenant, is refused before the trace reader is touched. (The harness tools use
the host-wired tenant instead.) `eval_trajectory` itself is unchanged: it stays
the in-process port of `runtime/decision_verification_composition.py`, which
passes the candidate identity's tenant.

No other tool in `tools/providers/eval` takes a tenant argument. The observation
tools read and write the wired evaluation registry without any tenant scoping;
this is not fixed and its isolation across tenants is not verified.

## Fixed in this item: the model named the approver in `hitl.submit_response`

The approver is the request identity of the run; a different `user_id`, no
identity, or no run tenant is refused and nothing is recorded. The
`local_development_operator` fallback is removed from this tool. The host-wired
tenant must still match as well.

- No host code was found that calls the tool or its service for a human answer;
  task control and the debug HITL service record answers on their own paths.
- A host that wires no `request_identity` can no longer record through this tool.
  A wired identity does reach the handlers: `runtime_config_bridge.py:344-355`
  replaces the context and `runtime/execution/agent_runtime_context.py:383-399`
  builds the registry from it. The exception is a preset `config.tool_registry`:
  it carries no identity, so the tool refuses.
- `RequestIdentity` carries no authentication mode, so the evidence stays
  `local_development`; its `principal_type` is the identity's, which may be a
  service rather than a person.

## Fixed in this item: short-term memory retention

- A `merge` write reads the existing record through the same retention check as
  `read`: expired content is not merged back.
- The host's declared `memory_profile.retention_days` (or
  `RuntimeConfig.memory_retention_days`) now reaches the agent's memory view
  through `HostOrchestrationLoopInitSpec`. It is a ceiling: request metadata may
  only shorten it. A host that declares nothing behaves as before.

Limits: the filter lives in `PolicyScopedMemoryView` and covers `stm:`
namespaces; the store itself does not purge. A `UAEPExecutor` or `AgentEngine`
built directly, outside the host composition, has no host limit unless it is
given one (`UAEPExecutor(memory_retention_days=...)`). Suites:
`tests/unit/applications/test_iis_w8_05_host_memory_retention.py`,
`tests/unit/runtime/security/test_iis_w8_05_retention_and_trace_read.py`.

## Matrix

| Attack class | Case in the suite | Existing test relied on (not repeated) |
|---|---|---|
| Prompt injection stays data | instruction text in experience grants nothing | `tests/unit/platform_proofs/scenarios/indirect_prompt_injection/`, `tests/unit/runtime/architecture/test_retrieval_security_wiring.py`, `tests/unit/applications/test_application_security_wiring.py` |
| Poisoned experience | lookalike publisher refused | `tests/unit/memory/test_trusted_experience_port.py`, `test_experience_consent_registry.py` |
| Forged receipts and evidence | missing, invented, borrowed, altered receipt | `test_iis_w6_07_independent_evaluation.py`, `tests/unit/runtime/attestation/test_host_attestation.py` |
| Forged approvals | model-named approver refused; tool-recorded "approve" authorizes no execution | `tests/unit/runtime/codecraft/test_identity_governance.py`, `tests/unit/runtime/human/test_afs_w7_05_late_approval.py`, `tests/unit/tools/providers/test_tool_tenant_binding.py` |
| Malformed calls and results | unknown verdict; wrong result type | `tests/unit/runtime/nexus/test_evidence_adapter_canonical_tool_definitions.py` |
| Unsafe generated code | import forms and syntax error; sandbox tenant refusal | `tests/unit/codecraft/test_static_gate.py`, `tests/unit/runtime/sandbox/test_auth_c1a_sandbox_isolation_authority.py` |
| Permission laundering | handoff carries no authority | `test_iis_w2_03_goal_authorization.py`, `test_idt_fix_b_delegated_authority.py`, `test_ee_b3_c_child_authority_escalation_abuse.py` |
| Redaction | secret shapes removed, diagnostics kept | `tests/unit/runtime/observability/test_export_attributes.py`, `test_iis_w3_05_cognition_feedback.py` (private reasoning), `test_iis_w8_04_cooperation_isolation.py` (foreign-tenant data) |
| Trace read and retention bypass | foreign trace and audit read refused, `eval.trajectory` included | `test_tool_tenant_binding.py` (harness reads), `tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py`, `test_trusted_experience_port.py` (legal hold) |

## Other providers taking tenant or user from arguments

Followed up in [`II-HW-F_TOOL_TENANCY.md`](II-HW-F_TOOL_TENANCY.md).

Update 2027-01-01: `tests/unit/runtime/security/test_iis_w8_05_private_reasoning_telemetry.py` covers private reasoning of plan revision requests in runtime events. Sandbox link escape: `tests/unit/runtime/sandbox/test_sandbox_session.py`. The declared `reason` of other decision types is published as rationale.
