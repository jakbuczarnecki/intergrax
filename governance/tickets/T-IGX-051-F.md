# T-IGX-051-F — T-AF2-RW-GATES (W3)

Train node **T-AF2-RW-GATES**, ticket **T-IGX-051-F** per `MEP-AF2_v2.1.md` W3 table (`SCOPE`, `PT-WA`; PROD + NONPRODUCT).

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Previous implementer sessions: local_3271e255-3e28-4a68-bff2-fc03f72acb0e
History: preserve

## Write set

Residual package under M-002 (the earlier landed work is described by the plan):

- `intergrax/runtime/adaptive/governance_pipeline.py`
- `intergrax/runtime/architecture/evaluation_assets.py`
- `intergrax/runtime/events/spine_consolidation.py`
- `intergrax/runtime/events/trace_bridge.py`
- `tests/qualification/pdc_x/d1/test_d1_upgrade_retire.py`
- `tests/qualification/pdc_x/d5/test_d5_contracts.py`
- `tests/qualification/pdc_x/d6/test_xd06_provider_boundary.py`
- `tests/unit/architecture/test_rw_gates_trace_bridge_schema.py`
- `tests/unit/runtime/adaptive/test_adaptation_engine_wave2.py`
- `tests/unit/runtime/events/test_event_catalog.py`
- `tests/unit/runtime/nexus/engine/test_runtime_state_event_bus.py`
- `tests/unit/runtime/observability/test_observability_emitter.py`
- `governance/tickets/T-IGX-051-F.md`

## Residual findings (2026-12-07)

No PDC register row or FRZ status is changed by this record.

| Finding | State | Evidence or reason |
|---|---|---|
| EX-D5-03 | OPEN | Operator decision: which ticket class, subject field and verifier bind a promotion authorization |
| EX-L-01, EX-L-11 | OPEN | The `get_steps` drift is gone. Incident suite on this branch: 75 failed, 210 passed; 57 stop at `platform.nexus_loop` in `platform_proofs/scenarios/ai_incident_investigation/application/scenario.py`, and `platform_proofs/` is outside M-002 `allowed_paths`. Behind it, a probe fix showed `incident_terminal_state_not_accepted` |
| EX-L-13 | CLOSED for step, validation, retry and diagnostic events; OPEN for bridged `LLM_CALL` | `test_rw_gates_trace_bridge_schema.py`, `test_execute_scenario_task_persists_finalized_trace_for_orchestration`; `llm_call.v3` needs a context assembly reference the bridge does not have |
| EX-D3-04 | CLOSED | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py` (with the `llm-ollama` extra) |
| D1-R015 | CLOSED | `test_d1_upgrade_retire.py::test_r015_one_package_release_is_reused_by_two_application_hosts` |
| D5-R002 | FIXED under `T-IGX-211-A`, independent acceptance pending | `load_golden_dataset` (`intergrax/runtime/architecture/golden_dataset_admission.py`) reads `storage_ref`, calls `verify_content` and rejects any mismatch; the Phase V governance report loads every dataset of its bundle against a pinned digest. `test_golden_dataset_admission.py`, `test_rw_gates_golden_dataset_content_admission.py`. Admission point is the release gate; no runtime eval run consumes the asset |
| D6-R015 | CLOSED | `test_xd06_provider_boundary.py::test_xd06_tenant_data_outside_scope_or_classification_never_reaches_the_model` |
| REG-09 | CLOSED (test level) | `test_rw_gates_gate_completeness.py`, `test_rw_runtime_no_vendor_sdk_outside_providers.py`; the FRZ row stays with independent audit |

## Review

Pending: independent review of the pull request by a session that is not an implementer session above.

Review: PASS @ 60db2716d25f1b89bf8dd8d634365ad23a146f81
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

## Scope

Close the RW-GATES gaps recorded at HEAD `fc2ccb73dea161156d067019548f88e08f033fd9` in `gate_presence.md` while preserving what is already **PRESENT**: stage-plus-ticket promotion gating (`intergrax/runtime/architecture/agent_promotion.py`, `scripts/gates/check_mvp_promotion_gates.py`, `scripts/gates/check_agent_promotion_eval_gate.py`), `RuntimeEvent` schema (`intergrax/contracts/runtime_event.py`), and eval digest contracts (`intergrax/contracts/evaluation_contracts.py`, `intergrax/runtime/evidence/eval_evidence_contracts.py`).

**Deliver (MEP row T-AF2-RW-GATES acceptance):** gate bound to stage plus ticket; one canonical scenario `get_steps` signature; runtime event payload schema reconciled; digest enforcement where still advisory; NOT_COMPOSED reachability gates that **raise** when a gated capability is composed without its contract (today `intergrax/applications/_shared/deploy_activate_pipeline.py` is pass-through only).

**MEP remediation map (allocation quote):** EX-D5-03, EX-L-01/11/13, EX-D3-04 (`get_steps(context)`), D1-R015, D5-R002, D6-R015 → owner node T-AF2-RW-GATES.

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-F.md`.

## Plan digest

Plan digest: 858051f895860365f2627ebd0198fb0088772d3ee549d065fd0acd54092fb8e8

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-051-F, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Test contract

After plan approval, one verification step at a time per `intergrax-core` test budget:

- Negative: unrelated governance ticket → promotion **DENIED** (`NT-RW-GATES-PROMO-DENY` or equivalent named in the approved plan).
- Negative: corrupted eval signature or digest → verification **DENIED** (`NT-RW-GATES-DIGEST-DENY`).
- Negative / reachability: composing a feature that is **NOT_COMPOSED** without satisfying the gate contract → **raises** (not pass-through) (`NT-RW-GATES-NC-RAISE`).
- Regression scope: existing promotion gate tests, eval digest tests, and runtime-event observability tests listed in the approved plan §7.
- Contract typing wave-packet check if any `intergrax/contracts/**` path is edited (OD-AF-11; otherwise N/A).

Exact pytest paths and gate script invocations are defined only in the approved plan.

## Out of scope

- Mass typing remediation on `intergrax/contracts/**` (owner **T-AF2-RW-TYP**, ticket **T-IGX-051-G**, OD-AF-11).
- Dependency batch / `uv.lock` port (`T-IGX-051-H`; see `deps_051h_disposition.md` in prep pack).
- Supply-chain, tenant, trust, recovery, and OBS train nodes outside the MEP T-AF2-RW-GATES write set.
- FRZ stage promotion, G6 PASS, merge to `development`, or IIAC re-pin.
- Copying an external roadmap or prior signed draft from outside this repository into tracked trees.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-051-F. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Lifecycle state

in_progress

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-DEBT-04 | NT-DEBT-04-1, NT-DEBT-04-2 |
| FRZ-REG-09 | NT-REG-09-1, NT-REG-09-2 |

Planned test files still outside the extracted write set: `tests/unit/architecture/test_rw_gates_gate_completeness.py`. **AF-W2-CLOSURE-03:** `tests/unit/architecture/test_rw_gates_partial_inventory.py` (NT-DEBT-04-1) is declared in `PLAN_T-IGX-051-F.md` §3c and the RW plan write set (distinct from eval-digest guard).

FIND-AF2 mapping that names this ticket: FIND-AF2-13.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: PDC-D5-R002 only (PR #1051). Residual: no runtime evaluation consumes the asset.
