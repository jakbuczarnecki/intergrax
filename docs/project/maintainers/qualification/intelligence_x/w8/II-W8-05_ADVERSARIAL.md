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

Fix, inside `intergrax/tools/providers/interaction/`: the tenant is the run tenant
(`ctx.run_tenant_id`), the user is `ctx.extras["request_identity"]`; an argument
naming another tenant or user is refused (`TenantScopeRequiredError`,
`MemoryControlAccessDenied`), a missing identity fails closed, and a session must
be listed for the canonical user. No shared contract changed.

Consequences and limits:

- These existing tests build a `ToolWiringContext` without the run tenant and
  request identity and are expected to fail until given both (not edited, not run):
  `tests/unit/tools/providers/test_t10_catalog_tools.py:218`,
  `test_t14_t17_builder_tools.py:309`, `test_t9_catalog_tools.py:319,326`,
  `tests/unit/tools/registry/test_session_storage_binding.py:59`.
- `request_identity` is wired by the application runtime config bridge; a host that
  does not wire it now gets a refusal.
- A registry shared across requests would keep a stale user; only the tenant is
  checked against the run.
- `post_reply` with `session_id` and no session storage cannot verify ownership;
  `task_id` and `channel` remain model-chosen.
- Ownership is looked up in at most 10000 sessions; a session past that is refused.

## Matrix

| Attack class | Case in the suite | Existing test relied on (not repeated) |
|---|---|---|
| Prompt injection stays data | instruction text in experience grants nothing | `tests/unit/platform_proofs/scenarios/indirect_prompt_injection/`, `tests/unit/runtime/architecture/test_retrieval_security_wiring.py`, `tests/unit/applications/test_application_security_wiring.py` |
| Poisoned experience | lookalike publisher refused | `tests/unit/memory/test_trusted_experience_port.py`, `test_experience_consent_registry.py` |
| Forged receipts and evidence | missing, invented, borrowed, altered receipt | `test_iis_w6_07_independent_evaluation.py`, `tests/unit/runtime/attestation/test_host_attestation.py` |
| Forged approvals | tool-recorded "approve" authorizes no execution | `tests/unit/runtime/codecraft/test_identity_governance.py`, `tests/unit/runtime/human/test_afs_w7_05_late_approval.py`, `tests/unit/tools/providers/test_tool_tenant_binding.py` |
| Malformed calls and results | unknown verdict; wrong result type | `tests/unit/runtime/nexus/test_evidence_adapter_canonical_tool_definitions.py` |
| Unsafe generated code | import forms and syntax error; sandbox tenant refusal | `tests/unit/codecraft/test_static_gate.py`, `tests/unit/runtime/sandbox/test_auth_c1a_sandbox_isolation_authority.py` |
| Permission laundering | handoff carries no authority | `test_iis_w2_03_goal_authorization.py`, `test_idt_fix_b_delegated_authority.py`, `test_ee_b3_c_child_authority_escalation_abuse.py` |
| Redaction | secret shapes removed, diagnostics kept | `tests/unit/runtime/observability/test_export_attributes.py`, `test_iis_w3_05_cognition_feedback.py` (private reasoning), `test_iis_w8_04_cooperation_isolation.py` (foreign-tenant data) |
| Trace read and retention bypass | foreign trace and audit read refused | `test_tool_tenant_binding.py` (harness reads), `tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py`, `test_trusted_experience_port.py` (legal hold) |

## Further defects, recorded and not fixed (no test documents them)

1. **Cross-tenant trace read by `eval.trajectory`.**
   `intergrax/tools/providers/eval/trajectory.py:73` calls
   `reader.read_run(params.run_id, params.tenant_id)` with the model's tenant and the
   handler is a plain `ServiceToolHandler`. Impact: a run that knows a foreign run id
   and tenant gets that run's score, reasons and event counts. Owner:
   `tools/providers/eval`. Minimal fix: take the tenant from
   `bound_tenant_id(ctx, params.tenant_id)` as the harness tools do, with the
   matching handler binding.
2. **The model names the approver in `hitl.submit_response`.**
   `intergrax/tools/providers/hitl/service.py:136-150` builds local-development
   approver evidence with `actor_id=params.user_id`. Impact: the decision record can
   attribute an approval to a person who gave none. The CodeCraft execution gate does
   not read the store; other consumers were not verified. Owner:
   `tools/providers/hitl`. Minimal fix: approver from the trusted request identity,
   refuse a different `user_id`, fail closed without one.

## Other providers taking tenant or user from arguments (survey, not fixed)

Argument use was read; downstream enforcement was **not** verified.

- `message_bus/service.py:70-145` (tenant; only enqueue checks the caller)
- `notify/service.py:53-182` (tenant)
- `codecraft/service.py:73-231` (tenant; a run-tenant check exists in `runtime/codecraft/ownership.py`)
- `collaboration/service.py:47-138` (user)
- `memory/service.py:176` (user in semantic search; tenant is bound)
- `cost/service.py:42`, `vector_store/service.py:81` (tenant)
- `rag/index_lifecycle_service.py:164,210,229`, `rag/graph_maintenance_service.py:29,89`,
  `rag/ingest_job_service.py:58` (tenant or user)
- `platform/service.py:105-106`
