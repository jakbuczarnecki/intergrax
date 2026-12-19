# ECS-S5-17 (WB03) preregistration (stage DES)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-17, WB03, gap class G-DEC, OD-031)

Area: WB03 (fail-closed). Findings: EQOA-A4-026, EQOA-A4-031, EQOA-A4-037, EQOA-A3-027.
This file is hashed (SHA256 in `PREREGISTRATION.sha256`) and committed before any probe is run (stage EXE). Probes run once, sequentially, at the then-current `origin/development` revision, in a clean worktree. No `-n`, one pytest at a time. Prior campaign results (EC17 receipts, "39 passed") are history only and are not evidence for this run.

## Probes and oracles

### P1 - EQOA-A4-026 (inbound verifier defaults to no-op)
- Command: `uv run pytest tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py tests/unit/runtime/interactions/test_interaction_intake_service.py -q --tb=line`
- Oracle: exit code 0, 0 failed, 0 errors, and at least one test collected from each file. A pass means the verifier factory rejects an unset or unknown mode and intake requires a verifier (fail-closed). Any failure or error confirms a defect for COR. Collection of zero tests from either file is a probe defect (not a pass).

### P2 - EQOA-A4-031 (UAEP path skips context assembly when engine or adapter is unset)
- Command A (static): `git grep -n -e "if self._context_engine is not None and self._llm_adapter is not None" -e "raise" -- intergrax/runtime/nexus/uaep/uaep_executor.py`, then inspection of the matched `if` block for an `else` branch that raises or emits a fail-closed denial.
- Command B (tests): `uv run pytest tests/integration/context/test_mem_xint6_cross_layer_e2e_certification.py::test_fail_closed_without_context_engine_when_sources_active tests/qualification/pdc_x/d2_repair/test_d2r_pre_context_policy_gate.py::test_f_d2_10_markers_without_the_relocated_uaep_root_fail_closed -q --tb=line`
- Oracle: the finding is closable only if Command A shows that the UAEP path no longer silently skips assembly (the conditional has a fail-closed branch for an unset engine or adapter) AND Command B exits 0. If the conditional skip persists without a fail-closed branch, the finding is not closed whatever Command B returns; the disposition is an exact blocker naming Operator decision OD-031 (explicit fail-closed on the unset UAEP assembly path), owner Operator. The producer takes no OD-031 decision and changes no product code.

### P3 - EQOA-A4-037 (HITL decision persistence is a silent no-op)
- Command: `uv run pytest tests/unit/runtime/nexus/test_od_037_guard_human_decision_persistence.py tests/integration/runtime/test_nexus_loop_governance.py tests/qualification/pdc_x/d1/test_d1_adversarial_lifecycle.py -q --tb=line`
- Oracle: exit code 0, 0 failed, 0 errors, at least one test collected from each file. A pass means human-decision persistence is not a silent no-op in the production Nexus construction (negative guard tests present and green). Any failure confirms a defect for COR.

### P4 - EQOA-A3-027 (skill execution pinning strict-path evidence)
- Command: `uv run pytest tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py -q --tb=line`
- Oracle: exit code 0, 0 failed, 0 errors, at least one test collected. A pass means the strict-path pinning wiring (store precedence) is confirmed at the run revision. Any failure confirms a defect for COR.

## Run protocol and record rules
- Revision: record `git rev-parse origin/development` before and after the run; they must be equal, else the run is repeated once.
- Manifest (EVD): per command the exact text, exit code, sha256 of the captured output, and pass/fail counts.
- Disposition (DIS): per finding one of ALREADY_CORRECTED_VERIFIED (oracle met), CONFIRMED_DEFECT (for COR), or BLOCKER (exact: missing input and owner). A finding is never marked closed on historical results.
- AUD, COR, DRV, CLS: written as "pending AUD" stubs by the producer; the independent verifier fills AUD.
