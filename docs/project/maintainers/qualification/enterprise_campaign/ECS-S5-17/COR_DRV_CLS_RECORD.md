# ECS-S5-17 (WB03) stages COR, DRV, CLS

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-17, WB03, stages COR, DRV, CLS)

Inputs: `EVIDENCE.md` (run revision `2756394d326a7ddc61a7033ab842d0dffa38a94c`), `DISPOSITION.md` (DIS), `V_AUD_INDEPENDENT_VERIFICATION.md` (AUD, overall CONFIRMED_SCOPED). No product code is changed by this record; the mutations below were temporary, local and restored (the worktree was clean afterwards).

## COR

A4-026, A4-037 and A3-027 were confirmed "already corrected" (no open defect). COR therefore proves that the guarding tests are real negative tests: the fix hunk is reverted temporarily, one test is run once and must FAIL, then the file is restored and the same test must PASS (checkout `8b6531c79`, one pytest at a time, no `-n`).

| Finding | Guarding negative test | Reverted fix hunk (temporary) | Reverted result | Restored result |
|---|---|---|---|---|
| EQOA-A4-026 | `tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py::test_nt_fc3_int1_create_inbound_verifier_env_unset` (intake side: `..._int8_intake_service_verifier_none_raises`) | `intergrax/runtime/interactions/verification/factory.py`: the `raise SecurityConfigurationError(... INBOUND_VERIFIER_MODE_UNSET ...)` for an unset mode replaced by `raw_mode = "none"` (the no-op default) | exit 1, `1 failed` | exit 0, `1 passed` |
| EQOA-A4-037 | `tests/unit/runtime/nexus/test_od_037_guard_human_decision_persistence.py::test_od_037_guard_1_production_mode_missing_store_and_ack_false_raises` (cases 2-4: in-memory store, acknowledged opt-out, lab mode) | `intergrax/runtime/nexus/nexus_loop.py`: production-mode guard `if not disable_human_decision_persistence:` replaced by `if False:` (silent no-op) | exit 1, `Failed: DID NOT RAISE HumanDecisionPersistenceNotConfiguredError` | exit 0, `1 passed` |
| EQOA-A3-027 | `tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py::test_both_backends_resolve_to_kv_store_t1` (t3, t8 pin the same precedence) | `intergrax/skills/skill_execution_pinning_wiring.py`: `document_store=document_store if kv_store is None else None` replaced by `document_store=document_store` (KV no longer authoritative) | exit 1, `ValueError: wire_skill_execution_pinning_store accepts kv_store or document_store, not both` | exit 0, `1 passed` |

Every corrected defect has an existing negative test; no test was added.

A4-031: COR = **BLOCKED_EXACT**. Blocker: Operator decision **OD-031** (explicit fail-closed on the unset UAEP assembly path, accepting that partial hosts will stop), row "Decisions that unblock work" in `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/orchestration/EQO_OPERATOR_UNLOCK_PACKET.md`. Owner: Operator (reserved decision). Not implemented here, not decided here: `intergrax/runtime/nexus/uaep/uaep_executor.py` line 373 keeps the conditional skip. Unblocking input: OD-031 recorded as accepted; then a Composer changes `uaep_executor.py`, adds the four packet tests with negative cases, and runs the IIAC activation check (changes under `intergrax/` after ae467c8c).

## DRV

Probed paths: `intergrax/runtime/nexus/uaep/uaep_executor.py`, `intergrax/runtime/interactions/`, `intergrax/runtime/nexus/nexus_loop.py`, `intergrax/skills/`, `intergrax/core/security/`, `intergrax/applications/_shared/`, and the probe test files of P1-P4 (P1: two files; P2B: `test_mem_xint6_cross_layer_e2e_certification.py`, `test_d2r_pre_context_policy_gate.py`; P3: three files; P4: one file).

- `git diff --stat 2756394d3 origin/development -- <probed paths>` (origin/development `6867e97183bcb43a2c03e7de399e1389fc86aa10`): empty, exit 0.
- Whole product tree for context: `git diff --name-only 2756394d3 origin/development -- intergrax agents applications pyproject.toml uv.lock` lists only `intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/runtime/architecture/golden_dataset_admission.py`, `intergrax/runtime/events/schema_guard.py`; none is a probed path or fix site.
- Result: **no drift** on probed paths; preregistered probes not re-run. Repeat P2A and P2B after the OD-031 correction.

## CLS

### Per finding
| Finding | Final disposition | Evidence |
|---|---|---|
| EQOA-A4-026 | CLOSED | P1 22 passed (`run/P1.log`, `EVIDENCE.md`), AUD reproduced; negative test proven real (COR) |
| EQOA-A4-037 | CLOSED | P3 31 passed (`run/P3.log`), AUD reproduced; negative test proven real (COR) |
| EQOA-A3-027 | CLOSED | P4 9 passed (`run/P4.log`), AUD reproduced; negative test proven real (COR) |
| EQOA-A4-031 | BLOCKED_EXACT, owner Operator, input OD-031 | P2A line 373 conditional skip without fail-closed branch (`run/P2A.log`); P2B green but does not cover the branch; AUD CONFIRMED_SCOPED |

### Stages
| Stage | Record |
|---|---|
| DES | `PREREGISTRATION.md`, `PREREGISTRATION.sha256` (hash predates run, AUD section 1) |
| EXE | `run/P1.log`, `P2A.log`, `P2B.log`, `P3.log`, `P4.log` |
| EVD | `EVIDENCE.md` |
| DIS | `DISPOSITION.md` |
| AUD | `V_AUD_INDEPENDENT_VERIFICATION.md` (CONFIRMED_SCOPED, bound to `2756394d3`) |
| COR | this file, section COR |
| DRV | this file, section DRV |
| CLS | this file, section CLS |

### Instance acceptance
All eight stages recorded: yes. Preregistration hash predates run: yes. Every routed finding has a disposition or an exact blocker: yes (A4-031: OD-031, Operator). Independent verdict bound to the run revision: yes. Negative tests exist for each corrected defect: yes.

**Acceptance of instance ECS-S5-17 (WB03) is met** as an instance record. The area itself is **not closed**: A4-031 stays open (G-DEC) until the Operator records OD-031; COR and DRV for it are then a follow-on, outside this instance.
