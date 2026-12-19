# T-IGX-205-A | repair the fixable reds of full CI run 47804319051

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- gate-tests: random identifiers in parametrize values made xdist workers collect different test ids.
- gate-governance-tier: ACP-AP-02 matched prose; `external_contractor_adapter` instance contract lost `owner_team`.
- gate-governance-wiring: align the wiring audit scripts with the current fail-closed host contracts.
- durable-diagnostics-external-proof: the restart proof worker predates PRODUCT fail-closed composition and the
  separate occurrence history.

## Test contract

- `uv run pytest tests/unit/runtime/architecture/test_gr10_r11_r1_hitl_fresh_allow_continuation_authority.py tests/unit/scripts/test_check_agent_acp_ap02_tool_loop_boundary.py agents/external_contractor_adapter/tests/test_external_contractor_adapter_agent.py`

## Write set

- `agents/external_contractor_adapter/external_contractor_adapter_agent.py`
- `agents/external_contractor_adapter/tests/test_external_contractor_adapter_agent.py`
- `scripts/maintenance/check_agent_acp_ap02_tool_loop_boundary.py`
- `scripts/maintenance/check_harness_guardrail_wiring.py`
- `scripts/maintenance/check_harness_observability_wiring.py`
- `scripts/maintenance/check_harness_reliability_wiring.py`
- `scripts/maintenance/check_harness_security_wiring.py`
- `scripts/maintenance/check_llm_catalog_miss_observability.py`
- `tests/integration/applications/architecture/harden_1c_restart_proof_worker.py`
- `tests/unit/runtime/architecture/test_gr10_r11_r1_hitl_fresh_allow_continuation_authority.py`
- `tests/unit/scripts/test_check_agent_acp_ap02_tool_loop_boundary.py`
- `governance/tickets/T-IGX-205-A.md`

## Out of scope

Files of open PRs, mandate-excluded paths, known-red register rows, KR-15 pins, live vendors, Docker, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ eb02d2c28e79806453f5a72d0141cfa26a7c5b22
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
