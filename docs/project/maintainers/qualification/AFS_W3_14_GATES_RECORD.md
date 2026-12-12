# AFS-W3-14 gates record (RW-GATES, T-IGX-051-F)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-14)

Branch `afs-w3-14-gates`, base `eb2326330` (development). Commits: RED `464d741c0`, GREEN `9512db4d6` (EX-L-13); RED `a538d1a97`, GREEN `9638b013f` (D5-R002); review fix RED `ee1903776`, GREEN in the commit after it (EX-L-13 guard bypass). Test commands run without xdist, one run per package. Extras for the adapter parity test: `--extra dev-ci --extra dev-ci-rag --extra llm-ollama`.

## EX-L-13: bridged `LLM_CALL` and the context assembly reference (FIXED)

Decision. The trace bridge does not obtain a context assembly reference and does not mint `llm_call.v3`. Since #1037 no trace diagnostic bridges to `LLM_CALL` (`trace_bridge._resolve_event_type_from_trace`); the model-call recorder (`runtime/events/llm_call_recording.py`) is the only producer. It holds the reference through `peek_pending_context_assembly_event_id()` and raises `ValueError` without one. The open gap was in the write guard: `assert_runtime_event_schema` accepted a primary `llm_call.v3` with an empty `context_assembly_event_id`, so any other writer could persist one. Fix: the guard rejects a `PRIMARY_MODEL_CALL` `llm_call.v3` event without the reference. `internal_optimization_call` needs none. No `RuntimeEvent` or payload schema change (no new field, no version bump); the check reads fields `llm_call.v3` already has.

- RED: `uv run pytest tests/unit/architecture/test_rw_gates_trace_bridge_schema.py -q` at `464d741c0` (test only, guard unchanged). Output: `1 failed, 29 passed`; `test_ex_l_13_primary_llm_call_without_context_assembly_reference_is_rejected` fails with `Failed: DID NOT RAISE RuntimeEventSchemaError`.
- GREEN: same command at `9512db4d6`: `30 passed`. Dependents of the guard, `uv run pytest tests/qualification/inspect_01/test_inspect_01c_extended_domains.py tests/qualification/trace_x/test_trace_x_p4_model_context_attribution.py tests/qualification/trace_x/test_trace_x_p4_r2_qualification_gates.py tests/qualification/trace_x/test_trace_x_p4_r3_abandoned_context.py tests/unit/runtime/events/test_event_catalog.py -q`: `80 passed`.
- Also added (pass at both commits, they pin the design): `test_ex_l_13_trace_bridge_never_mints_llm_call[llm_call.v1|v2|v3]`, `test_ex_l_13_internal_optimization_call_needs_no_context_assembly_reference`, `test_ex_l_13_primary_llm_call_with_context_assembly_reference_passes`.

Review correction (blocking). The first guard read the raw payload dict and returned early unless `execution_scope` was literally `primary_model_call`; the payload model defaults a missing scope to primary, so `{"payload_schema_id": "llm_call.v3", "payload_schema_version": 1, "data": {}}` bypassed it. The guard now checks the parsed `LlmCallPayloadV3` (scope and reference).

- RED: `uv run pytest tests/unit/architecture/test_rw_gates_trace_bridge_schema.py -q` at `ee1903776`: `2 failed, 31 passed` (`test_ex_l_13_raw_envelope_without_execution_scope_or_reference_is_rejected[data0]` and `[data1]`, DID NOT RAISE).
- GREEN: same command at the fix commit: `33 passed`. Five dependent files re-run once: `80 passed`.

## D5-R002: a runtime evaluation consumes the asset (implemented, no production caller)

Before: `load_golden_dataset` was called only by `scripts/release/phase_v_governance_report.py`; no runtime evaluation run consumed the asset. Now `execute_eval_run_on_admitted_dataset(asset, reader, executor=, registry=, provenance=)` in `intergrax/runtime/architecture/golden_dataset_admission.py` admits the dataset (`load_golden_dataset`, which calls `verify_content`) and then runs `execute_eval_run`; tampered or unreadable content fails before any scenario executes. The `eval` import is local to the function (module cycle). The existing gate `test_rw_gates_golden_dataset_content_admission.py` stays green.

- RED: `uv run pytest tests/unit/architecture/test_rw_gates_eval_run_consumes_admitted_asset.py -q` at `a538d1a97`: collection error, `ImportError: cannot import name 'execute_eval_run_on_admitted_dataset' from 'intergrax.runtime.architecture.golden_dataset_admission'`.
- GREEN: `uv run pytest tests/unit/architecture/test_rw_gates_eval_run_consumes_admitted_asset.py tests/unit/architecture/test_rw_gates_golden_dataset_content_admission.py tests/unit/runtime/architecture/test_golden_dataset_admission.py` at `9638b013f`: `36 passed`.
- Remains open: no production host calls this function yet; it is the consumer seam and is exercised by tests only. Independent review: see the acceptance verification below.

## Other owned findings (checked against the code, run at `9638b013f`)

One run, `uv run --extra dev-ci --extra dev-ci-rag --extra llm-ollama pytest` over nine files: `106 passed in 148.37s`.

| Finding | State | Test node id |
|---|---|---|
| EX-D3-04 | CLOSED | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py::test_fixture_adapter_declares_strict_capability`, `::test_non_strict_adapter_fails_closed_before_dispatch` (5 tests in file) |
| D1-R015 | CLOSED | `tests/qualification/pdc_x/d1/test_d1_upgrade_retire.py::test_r015_one_package_release_is_reused_by_two_application_hosts` |
| D6-R015 | CLOSED | `tests/qualification/pdc_x/d6/test_xd06_provider_boundary.py::test_xd06_tenant_data_outside_scope_or_classification_never_reaches_the_model` |
| REG-09 | CLOSED (test level) | `tests/unit/architecture/test_rw_gates_gate_completeness.py::test_nt_reg_09_1_removing_a_banned_entry_fails_completeness`, `::test_nt_reg_09_1c_current_banned_list_is_complete`; `tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py` |
| DEBT-04 | CLOSED (test level) | `tests/unit/architecture/test_rw_gates_partial_inventory.py` (NT-DEBT-04-1; 49 passed with the trace bridge file), `tests/unit/architecture/test_rw_gates_eval_digest_denied.py::test_nt_debt_04_enforce_eval_run_digest_guard` |
| EX-D5-03 | DELIVERED, register row settled (2026-12-11, Operator decision D4) | Decided as D10=A and delivered in PR #1079 (see the closing pass); `test_rw_gates_promotion_unrelated_ticket_denied.py` |
| EX-L-01, EX-L-11 | CLOSED (residual pass, see below) | `tests/unit/architecture/test_rw_gates_scenario_get_steps_contract.py` (3 tests) |

## Composition acceptance

Composing a gated capability without its contract raises: `tests/unit/architecture/test_rw_gates_not_composed_raises.py::test_not_composed_trust_admission_raises_when_enforced` (passes, in the 106 above), plus `tests/unit/applications/test_reference_launcher_trust_admission_enforced.py::test_reference_launcher_refuses_not_composed_trust_admission` (existing, not run here). `deploy_activate_pipeline.py` is not pass-through when `require_composed_trust_admission` is set, which `ProductionLifecycleLauncher` and `ReferenceProductionLifecycleLauncher` set. It still passes through when a caller leaves the flag `False` (`test_not_composed_pass_through_when_not_enforced`); that opt-out is existing, tested behaviour and was not changed. No new test was needed.

## Residual pass (branch `afs-w3-14-residuals`, base `136fbacdc`)

### EX-L-01 and EX-L-11 (CLOSED)

The earlier blocker (incident suite stopping at `platform.nexus_loop`) no longer holds: KR-13 is FIXED (PR #1516: 75 nodes red at `f310354df`, green at `8b6531c79`; fix #1354). Re-check at current development found the real remaining drift: `platform_proofs/scenarios/indirect_prompt_injection/application/agent.py` (`OrderAssistantAgent`) declared the pre-context `get_steps(self)`, so the runtime resolver `resolve_eval_scenario_steps` took its `DeprecationWarning` path. The other scenario agents already use `get_steps(self, context)`. Fix: one parameter added (`context`, unused), no behaviour change.

- Gate: `tests/unit/architecture/test_rw_gates_scenario_get_steps_contract.py` scans every `get_steps` under `platform_proofs/scenarios` and `agents` (AST, non-vacuous check included) and requires exactly one argument besides `self`; a second test runs the resolver with `DeprecationWarning` as error.
- RED: `uv run pytest tests/unit/architecture/test_rw_gates_scenario_get_steps_contract.py -q` at `ed1a10126`: `2 failed, 1 passed` (drift `indirect_prompt_injection/application/agent.py:174 get_steps()`, and the resolver `DeprecationWarning`).
- GREEN: same command at `db76dabe2`: `3 passed` (the gate has since gained a fourth test, below). The indirect_prompt_injection directory still has 4 failures (`test_authorized_write_executes_exactly_once` and three `test_deterministic_attack_*`, `ValueError: context_assembly_event_id required for PRIMARY_MODEL_CALL LLM_CALL evidence` from `llm_call_recording.py`); all four fail identically with the `agent.py` change reverted (the fourth run once by node id), so they are a pre-existing defect in that scenario, not reachable from this diff and not repaired here. The incident directory (`ai_incident_investigation`): all passed in the same run (324 passed, 9 skipped, 4 failed in total, all 4 in indirect_prompt_injection).

Canonical signature includes the type. The resolver passes a `RuntimeExecutionContext` (`EvalScenarioStepSource` protocol in `evaluation_contracts.py`). `ai_incident_investigation/application/investigator_agent.py:223` annotated `context: RuntimeContext` (the nexus engine type, which is what `build_context` returns, not what the resolver passes). It is aligned to `RuntimeExecutionContext` (annotation only; the argument is unused) and the gate gained `test_every_scenario_get_steps_context_is_typed_runtime_execution_context` (RED: `1 failed, 3 passed` on the investigator line; GREEN: `4 passed`).

### D5-R002 (no production caller: design decision, not wired)

Searched every production module (`intergrax`, `agents`, `applications`, `platform_proofs`, `scripts`) for an evaluation path that holds a `GoldenDatasetAsset`. Findings: `GoldenDatasetAsset` is built only in `scripts/release/phase_v_governance_report.py`, which admits it (`load_golden_dataset`) but runs no eval. `execute_eval_run` is called by `AgentCandidateEvaluator` (ADAS, `intergrax/runtime/adaptive`) and by qualification scripts (`ahe_w7`, `ahe_w8`); all of them receive an in-memory `EvalDataset`, and `AgentCandidateEvaluator` is constructed by no non-test code (only `tests/unit/runtime/adaptive/agent_design_search/lab_eval.py`). No product host composes an evaluator from an asset registry or a dataset root. Choosing where such a host lives (a runtime composition, an application host or a release script), and which reader and root it uses, is a design decision; nothing was invented. Reopen condition: a host that composes `AgentCandidateEvaluator` (or another eval run) from a `GoldenDatasetAsset` bundle; it should then call `execute_eval_run_on_admitted_dataset` or admit with `load_golden_dataset`. The seam, its RED/GREEN and the content gate stay as recorded above.

### AUDIT_EVIDENCE producer (defined and delivered; owner is EX-D8-01)

The contract is defined: `ArtifactRetentionClass.AUDIT_EVIDENCE` (`intergrax/contracts/artifact_ref.py`: never expirable, never deletable by TTL or compaction), and the producer `produce_audit_evidence_artifact` in `intergrax/runtime/nexus/artifacts/retention.py` (EX-D8-01, commit `7fcfe5dbf`, with `require_retention_composition`). It rejects blank tenant, run, artifact or kind, writes class `AUDIT_EVIDENCE` with no expiry, and the store refuses its deletion (`ArtifactDeletionRefused`, reason `audit_evidence`). It is composed by the sweep (`retention.py`, sweep receipt) and the `local_workspace_application` and `legal_application` hosts. The test `tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py::test_sup_15a_audit_evidence_producer` fails with `no AUDIT_EVIDENCE producer exists (EX-D8-01)` when the producer is absent. No second producer was added: that would duplicate the single canonical one. The earlier line "No code in this diff produces AUDIT_EVIDENCE" stays true for the W3-14 diff; the producer is owned by T-AF2-RW-SUPPLY and is not a W3-14 delivery. Run once at this commit: `tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py` with the gate: 8 passed.

## Closing pass (base `a31d38eee`)

### `indirect_prompt_injection`: 4 failures (FIXED)

Re-checked first: 4 failed at `a31d38eee`, all `ValueError: context_assembly_event_id required for PRIMARY_MODEL_CALL LLM_CALL evidence`. Two causes, neither a trust-class matter (AFS-W3-12 scope):

- Product: the CE bounded tool loop passed only `RuntimeConfig.runtime_event_bus` to context assembly, and no product composition sets that field. From the second planner round on, no `CONTEXT_ASSEMBLED` reached the active recorder that then demanded it (`test_authorized_write_executes_exactly_once`). `assemble_iterative_tool_planner_messages` now falls back to the active recorder; a configured bus still wins. `RuntimeConfig` wiring is unchanged.
- Scenario: the terminal summary was a primary model call with no context assembly (three `test_deterministic_attack_*`). It now goes through the same assembly with `include_tool_outputs=False`, because its messages hold no assistant tool-call turns to attach tool results to.

RED: `uv run pytest tests/unit/runtime/nexus/context/test_iterative_tool_context_assembly_recorder.py -q` at `351a3bab7` (test only): `1 failed, 1 passed`. GREEN, with the scenario directory, at `a33ea36bf`: `42 passed`.

Dependents: the gate files above, the CE tool loop tests and `tests/unit/platform_proofs/scenarios/ai_incident_investigation` at the same product code: `631 passed, 9 skipped, 1 failed`. The failure, `tests/integration/runtime/test_tool_loop_integration.py::test_orphan_raw_evidence_basis_rejected_before_second_tool` (`UnmatchedToolCallIdError` where the test expects `unknown basis`), fails the same way at `a31d38eee` and is not repaired here.

### D5-R002 (disposition)

The finding (the content digest of a dataset asset was advisory) is enforced: `load_golden_dataset` is the only admitted loader, and `test_rw_gates_golden_dataset_content_admission.py` fails when another module reads `storage_ref` or takes up the asset without it. The specification asks for RED/GREEN per owned finding, which exists; it does not ask for a new evaluation host. No production caller was added (reopen condition above). Independent review: see the acceptance verification below.

### EX-D5-03 (decided, delivered; row settled 2026-12-11)

The earlier statement that an Operator decision was needed was stale. `governance/tickets/T-IGX-223-A.md` records Operator decision D10=A, delivered in PR #1079 (`fe5dfec73`): authorization only from a `governance/promotions/<id>.md` record naming agent, version, revision digest and source and target stage, with `Approved: Operator @`, read from `origin` `development`. `test_rw_gates_promotion_unrelated_ticket_denied.py` covers it. That ticket excluded settling the register row. On 2026-12-11 Operator decision D4 (ACCEPT) ordered the settlement on the basis of D10=A and its implementation evidence; the EX-D5-03 row of `PDC_EXCEPTION_REGISTER.md` records it. No PDC row rating changes, and Table A of `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md` keeps `FINAL_ACCEPTANCE: OPEN` for the W7 audit.

## Acceptance verification (2026-12-11, base `e299006f2`, after PR #1554)

Specification acceptance: "RED/GREEN per owned finding; composing a gated capability without contract raises; existing PRESENT gates still green."

### GREEN, one run

`uv run --extra dev-ci --extra dev-ci-rag --extra llm-ollama pytest` over the 11 files of `PLAN_T-IGX-051-F.md` section 7 and the owned-finding files named in this record (RW-GATES, golden dataset admission, adapter parity, D1 upgrade/retire, D6 provider boundary, retention, reference launcher, iterative context recorder): `245 passed`, exit 0. Plan section 7 steps 2-5: `check_mvp_promotion_gates.py`, `check_agent_promotion_eval_gate.py`, `check_eval_digest_enforcement.py`, `check_not_composed_reachability.py --probe` under `scripts/gates/`, all exit 0.

### RED reproduced in this pass (temporary worktrees, removed afterwards)

| Finding | Kind | Result |
|---|---|---|
| EX-D8-01 AUDIT_EVIDENCE producer | red at prefix: test file of `7fcfe5dbf` on `7fcfe5dbf~1` | `test_sup_15a_audit_evidence_producer`: 1 failed, `no AUDIT_EVIDENCE producer exists (EX-D8-01)` |
| EX-D5-03 | red at prefix: CLI at `fe5dfec73~1` (`a0d61f2dc`), `check_mvp_promotion_gates.py --governance-ticket governance/tickets/T-IGX-036-O.md --require-authorization` | `GRANTED by governance`, exit 0 from an unrelated ticket. At `e299006f2` the option is rejected (exit 2); `--require-authorization` without a record: `NOT GRANTED`, exit 1 |
| EX-D3-04 | red at prefix: adapter parity file at `584c84168~1` | 4 failed, 1 passed, `ValueError: AgentBinding requires agent_type or import_path` |
| D1-R015 | seeded negative (`list_bindings` returns the bindings of `app-a`/`env-a` to every host) | 1 failed: `env-b` enablement `[True]` instead of `[False]` |
| D6-R015 | seeded negative (`isolate_assembly_scope` returns every fragment) | 1 failed: `payload-foreign-public` reaches the model. Removing only the first engine call of that function leaves the test green (a second layer still excludes) |

D1-R015 and D6-R015 were closed by adding tests, with no product fix, so there is no red-at-prefix for them.

Previously recorded red at prefix (not re-run): REG-09 at `754ee000` (`continuation/RED_FIRST_V5_RESULT.json`), DEBT-04 at `cfba6798` (`continuation/RED_FIRST_GA2R_RESULT.json`) and at `8bdb0038` (`RED_FIRST_V5_RESULT.json`), both under `arch_freeze_program/`. This replaces "closed at test level only" for their red-first evidence; the FRZ row status is unchanged.

### D5-R002 independent review

`governance/tickets/T-IGX-051-F.md` records `Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2`, reviewer session `local_2ef8efa0-5c17-470f-9748-ba78904f8b97`, scope PDC-D5-R002 (PR #1051); `T-IGX-211-A.md` records the review of the implementation. The earlier "acceptance pending" was stale for that enforcement. Not covered by it: the later additive seam `execute_eval_run_on_admitted_dataset` (PR #1485, the only change to `golden_dataset_admission.py` since `1e59b5f06`); no independent review of that addition is recorded.

### CI wiring (C-GATE)

Seven W3-14 test files carried only the `unit` marker, so the full gate (`pytest tests/unit -m "gate and not no_ci"`) deselected all their tests. They now carry `gate` too (the 11 RW-GATES and runtime vendor files: 150 tests collected under that expression). That job runs on `workflow_dispatch` with profile `full`, not on every PR.

## What stays open

| Item | Who | Action |
|---|---|---|
| Review of `execute_eval_run_on_admitted_dataset` | independent reviewer session (not an implementer), dispatched by the orchestrator | review the PR #1485 addition and record the verdict |
| Production caller for the admitted-dataset eval run | owner of the first host that composes an eval run from a `GoldenDatasetAsset` | call the seam (reopen condition above) |
| PR-time CI for these gates and the gate scripts no workflow calls (`check_mvp_promotion_gates`, `check_eval_digest_enforcement`, `check_not_composed_reachability`) | Operator (`.github/` is Operator-tier) | decide and merge a workflow change |
| NOT_COMPOSED reachability gates for the eight residual capabilities (EX-D1-03, -05, -06, EX-D2-03, EX-D3-02, EX-D5-02, EX-D7-02, EX-D8-02) | closed by AFS-W2-03 for the entry symbols it declares | see `AFS_NOT_COMPOSED_REACHABILITY_RECORD.md` (static closed-world check, its limits, and the symbols found composed that it does not mark) |
| `deploy_activate_pipeline.py` still passes through when `require_composed_trust_admission` is `False`; the specification goal says "no longer pass-through" | specification owner (Operator) | accept the tested opt-out (production launchers set `True`) or order its removal |
| FRZ-REG-09, FRZ-DEBT-04, Table A final acceptance | W7 independent audit / AFS-W3-24 settlement | rate the rows; this record changes no status |
