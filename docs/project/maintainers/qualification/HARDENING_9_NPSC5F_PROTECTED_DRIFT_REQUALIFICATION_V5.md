# HARDENING-9 - NPSC-5F Protected Drift Requalification V5

**Task:** `AFS-W2-08-P19` (delivery specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, tasks AFS-W2-08 / AFS-W3-22)  
**Trigger:** CI `full` run 49002836103 @ `b0350ca2f`: NPSC-5F P0, R1, R2, R3, R3-H1, R4 and Final sentinels red on production drift.  
**Old baselines:** R1 `33576b80521d`, R2 `22c4793da4ba`, R3 `48a33db23fa`, R4 quality `52b9dc41ed7d`, Final plane `eba9f6bff1e1`, H1 `62fdceac2122`.  
**New baseline (Final, R1, R2, R3, R4 quality):** `9a33246a30e57f78ebb383b4baf5a08fea2f1cff` (PR 1730, ancestor of `origin/development`).  
**H1 baseline and record constants are NOT moved here** (`62fdceac2122` / `c94ba8ffe16e`, as on `development`). The H1 sentinel stays red, exactly as on `development`, until a follow-up PR pins both constants to the merge commit of PR 1727 (the record constant must name a commit that carries this record; none exists before this PR merges). This record does not claim H1 green.  
**Review status (history, in order):** an independent review failed the first version (`3e027fe42`); a second, non-author reader then read 63 of the 64 commits listed below (the 64th, `9a33246a3` (PR 1730), was read by the orchestrator); the independent review at `2f933e8f7` returned FAIL (durability exception unaccepted, contradictory comment, tenant gap, cited tests not run; fixed in the commits after it); the independent review at `659032631` returned FAIL with two findings: (1) the H1 record pin named `ba6b32218`, which does not carry this record, so the check proved nothing; fixed by restoring both H1 constants, their comments and the H1 hard pin to the `development` version; (2) this record did not match the diff everywhere; fixed in this version. This is not a human sign-off. **r3 is not proven locally**: `test_npsc5f_r3_final_governed_evidence_export.py` hit the 1700 s timeout without a result; CI full run `49089963577` at `659032631` is in progress and its result is not known yet. **Durability exception:** the acceptance is a transcribed Operator decision (decision register row `AF-PKG2-PR1727`, relayed by the orchestrating session on 2026-12-13); it is not signed in this record.

## Method

1. For each sentinel the drifted protected paths were listed with its own collector (`testing_support/npsc5f_*_drift.py`), then every commit since the old baseline touching those paths (64 distinct commits, tables below).
2. Each commit diff was read for its effect on the guarantee the sentinel protects: durable evidence commit-before-delivery, tenant scope, journal ordering and completeness, fail-closed governed export, reconstruction quality (no invented evidence, lineage and identity coherence).
3. The behaviour tests that prove those guarantees were run (below); each test file named in the per-commit table has a recorded result and tested SHA.
4. Result: no commit breaks the commit-before-delivery, tenant, ordering, export or reconstruction guarantees. **One exception is recorded, not hidden:** dc8ab5ade, b3c616515 and 010691b82 lowered the durability class of former step and model-call diagnostics (next section). Two defects were introduced and fixed inside the window (f7e7127a9 fixed by 9a33246a3, 7d782af85 fixed by 54936ecf7). No product code is changed by this PR.
5. The baselines were advanced with the repository mechanism (constant in `testing_support/`, the hard pin in the sentinel test, the SHA record in the family qualification documents). No protected path list was shrunk and no drift check was loosened.

### Accepted exception: durability class of former step and model-call diagnostics

`dc8ab5ade`, `b3c616515` and `010691b82` are not typing only. Diagnostics that the trace bridge emitted as `STEP_STARTED` or `LLM_CALL` (retention classes that persist as MANDATORY) are now `DOMAIN_SIGNAL` `platform.diagnostic.trace` with `RetentionClass.DEBUG`, which `evidence_persistence_requirement` maps to BEST_EFFORT (`evidence_durability.py:38-50`; the bus tolerates a failure instead of failing closed at `event_bus.py:396-409`; kind registered at `spine_consolidation.py:152-157`). The delivery priority of the former `LLM_CALL` rows also fell. Reason given by the commits: those rows were invented step and model-call evidence (routing, catalog-miss, judge and trace diagnostics were not model invocations); real `llm_call.v3` evidence is written only by the model-call recorder and stays MANDATORY. This is a deliberate weakening of the durability of diagnostic rows and needed **Operator acceptance**. Status at `2f933e8f7`: not yet accepted (review FAIL). **Status from 2026-12-13: accepted** (decision register row `AF-PKG2-PR1727`), see the Refresh section. The new test `tests/unit/runtime/events/test_evidence_durability_class_pins.py` pins `platform.diagnostic.trace` as DEBUG/BEST_EFFORT and `LLM_CALL` as MANDATORY so that neither can change silently.

### H1 sentinel: unchanged and red

`NPSC5F_R3_H1_QUALIFIED_BASELINE_SHA` (`62fdceac2122`), `NPSC5F_R3_H1_QUALIFICATION_RECORD_SHA` (`c94ba8ffe16e80466637a842e8ce71af854ccb67`), their comments and the H1 hard pin in `test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py` are identical to `origin/development` (restored after the review at `659032631`; an earlier commit of this PR had moved both to `ba6b32218`, which was reverted). The record constant must name the commit that carries the qualification record, and that commit does not exist until this record is on `development`; both constants move in a follow-up PR that pins them to the merge commit of PR 1727. Until then `test_npsc5f_r3_h1_integrated_head_pin_recorded` is red on `development` and on this branch alike (`git diff --name-only 62fdceac2122 origin/development -- intergrax/runtime/events/` lists 26 paths). The only difference from `development` in those two files is ruff lint and format (import order, `datetime.UTC`, line joins), which the commit gate requires for files in the diff; constants, comments and the hard pin are byte-identical in value. The H1 sentinel is NOT green. No other sentinel imports the H1 constants (repository search over `testing_support/` and `tests/`: only the H1 module and its test).

### Window

`git diff --name-only b0350ca2f 9a33246a30e57f78ebb383b4baf5a08fea2f1cff -- intergrax/runtime/events intergrax/runtime/observability intergrax/contracts/historical_reconstruction.py intergrax/contracts/runtime_event.py` prints exactly one file: `intergrax/runtime/events/spine_payload_codec.py` (commit 9a33246a3, PR 1730). `933af5845..9a33246a30e57f78ebb383b4baf5a08fea2f1cff` changes that same single protected file. `5501923fe` (2026-12-12), `6003cb0db` (2026-12-11) and `2bd347fa0` (2026-12-10) look recent but are ancestors of `b0350ca2f` (`git merge-base --is-ancestor` exit 0 for each), so they were already inside the CI-red range.

The final-plane collector exempts, as qualified compatible, the prefix `intergrax/runtime/observability/exporters/`; five commits touch only `exporters/otlp/otlp_transport.py` inside the protected trees and are therefore not in the table: `23393b4ab`, `20387c94e`, `d7f77f3ea`, `ccbf2df3b`, `0a7077cc8`.


## Guarantees and the evidence that proves them at the current head

| Id | Guarantee | Behaviour tests (all PASS, one run, 474 passed) |
| --- | --- | --- |
| E1 | durable commit before delivery, canonical write boundary, fail-closed production persistence | `test_evidence_persistence_boundary`, `test_validating_runtime_event_store`, `test_runtime_event_persistence`, `test_obs_diag_ec1_strong_typing_gates`, `test_obs_diag_ec1_runtime_event_coverage` |
| E2 | typed envelope, schema guard, version authority, spine and trace bridge | `test_schema_guard`, `test_runtime_event_payload_registry`, `test_runtime_event_payload_policy`, `test_spine_consolidation`, `test_trace_bridge`, `test_event_catalog`, `test_spine_human_payload_codec` |
| E3 | tenant scope of tool and skill boundary events, history bounds | `test_afs_w3_19_boundary_event_tenant` (tool and skill events only), `test_context_recording_tenant` (candidate collected, dropped, validation failed, trimmed and assembled events), `test_context_skill_recording`, `test_runtime_event_history_bounds` |
| E4 | journal ordering and completeness, as-of positions | `test_unified_run_journal`, `test_execution_position_asof`, `test_asof_projection` |
| E5 | governed, fail-closed export | `test_export_boundary`, `test_export_boundary_contracts`, `test_export_bridge`, `test_journal_export`, `test_otlp_exporter`, `test_otlp_http_transport`, `test_extension_sdk`, `test_observability_emitter`, `test_causal_evidence_export_mapping`, `test_modality_metrics` |
| E6 | bounded delivery QoS and buffer | `test_obs_delivery_qos_scale`, `test_queue_backed_event_delivery_buffer`, `test_npsc5f_v1_v2_compatibility`, `test_distributed_observability_transport` |
| E7 | reconstruction quality | `reconstruction/test_execution_reconstruction`, `test_execution_lineage_reconstruction`, `test_obs_asof_rebase_r1_lineage_integrity`, `test_p5_r1_policy_profile_provenance`, `test_policy_enforcement_audit_separation`, `test_trace_x_p5_r2_p4_integration_configuration_provenance` |
| E8 | planner, queue lifecycle and transport read events | `test_planner_events_plan_failed`, `test_transport_read` |

Command (single run, no xdist): `uv run pytest <the 39 files below> -q` - `474 passed in 93.51s`, exit 0, tree at `933af5845` plus the test fix (before PR 1730). After the merge of PR 1730 the changed codec test `test_spine_human_payload_codec.py` and the new durability pin test were run again, see the PR body.

Files:

- `tests/unit/runtime/events/test_evidence_persistence_boundary.py`
- `tests/unit/runtime/events/test_validating_runtime_event_store.py`
- `tests/unit/runtime/events/test_runtime_event_persistence.py`
- `tests/unit/runtime/architecture/test_obs_diag_ec1_strong_typing_gates.py`
- `tests/unit/runtime/architecture/test_obs_diag_ec1_runtime_event_coverage.py`
- `tests/unit/runtime/events/test_schema_guard.py`
- `tests/unit/runtime/events/test_runtime_event_payload_registry.py`
- `tests/unit/runtime/events/test_runtime_event_payload_policy.py`
- `tests/unit/runtime/events/test_spine_consolidation.py`
- `tests/unit/runtime/events/test_trace_bridge.py`
- `tests/unit/runtime/events/test_event_catalog.py`
- `tests/unit/runtime/events/test_afs_w3_19_boundary_event_tenant.py`
- `tests/unit/runtime/events/test_context_recording_tenant.py` (new, 9 passed)
- Results of the cited files, each run alone: trace_x p4 r1 4, r2 6, r3 5; fc1 nexus loop persistence posture 16; rw gates transport semantics 62; durable causal evidence persistence 15; operator wiring 40; egress http clients 10 (all passed)
- `tests/unit/runtime/events/test_context_skill_recording.py`
- `tests/unit/runtime/events/test_unified_run_journal.py`
- `tests/unit/runtime/events/test_execution_position_asof.py`
- `tests/unit/runtime/events/test_asof_projection.py`
- `tests/unit/runtime/events/test_planner_events_plan_failed.py`
- `tests/unit/runtime/events/test_transport_read.py`
- `tests/unit/runtime/events/test_runtime_event_history_bounds.py`
- `tests/unit/runtime/events/test_spine_human_payload_codec.py`
- `tests/unit/runtime/observability/test_export_boundary.py`
- `tests/unit/runtime/observability/test_export_boundary_contracts.py`
- `tests/unit/runtime/observability/test_export_bridge.py`
- `tests/unit/runtime/observability/test_journal_export.py`
- `tests/unit/runtime/observability/test_otlp_exporter.py`
- `tests/unit/runtime/observability/test_otlp_http_transport.py`
- `tests/unit/runtime/observability/test_extension_sdk.py`
- `tests/unit/runtime/observability/test_observability_emitter.py`
- `tests/unit/runtime/observability/test_causal_evidence_export_mapping.py`
- `tests/unit/runtime/observability/test_modality_metrics.py`
- `tests/unit/runtime/observability/test_obs_delivery_qos_scale.py`
- `tests/unit/runtime/observability/test_queue_backed_event_delivery_buffer.py`
- `tests/unit/runtime/observability/test_npsc5f_v1_v2_compatibility.py`
- `tests/unit/runtime/observability/reconstruction/test_execution_lineage_reconstruction.py`
- `tests/unit/runtime/observability/reconstruction/test_execution_reconstruction.py`
- `tests/unit/runtime/observability/reconstruction/test_obs_asof_rebase_r1_lineage_integrity.py`
- `tests/unit/runtime/observability/reconstruction/test_p5_r1_policy_profile_provenance.py`
- `tests/unit/runtime/observability/reconstruction/test_policy_enforcement_audit_separation.py`
- `tests/unit/runtime/observability/reconstruction/test_trace_x_p5_r2_p4_integration_configuration_provenance.py`
- `tests/unit/runtime/observability/exporters/test_distributed_observability_transport.py`

## Independent defect found in the sweep (fixed at its cause)

`tests/unit/runtime/observability/exporters/test_distributed_observability_transport.py::test_harness_runtime_wires_distributed_transport_without_execution_coupling` published a bare extension `event_kind` (`qualification.w5f.harness`) through a real harness bus. The canonical write boundary (`assert_canonical_production_runtime_event_payload`, adb4ce92c / afcb2cf6d) rejects an extension kind without a registered typed envelope. The guard is correct and unchanged; the test now registers a typed extension payload (`register_payload_schema(..., extension=True)`) and attaches it with `runtime_event_with_payload`, the way production extensions do.

## Per-sentinel drift (file and commits)

### Sentinel `r1` (old baseline `33576b80521dda7dfc0e5895c943f91dfebffa94`): 2 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/runtime/events/event_bus.py` | `f9636b61d` |
| `intergrax/runtime/events/stores/validating_runtime_event_store.py` | `afcb2cf6d` `4e9da45db` |

### Sentinel `r2` (old baseline `22c4793da4ba751fff6c93f780a7f6848650a5d9`): 2 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/runtime/events/stores/validating_runtime_event_store.py` | `afcb2cf6d` `4e9da45db` |
| `intergrax/runtime/events/unified_run_journal.py` | `e8064d72e` |

### Sentinel `r3` (old baseline `48a33db23fafab89b5fdb4ff217dfcb113dd6cc5`): 3 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/runtime/observability/export_boundary.py` | `69f5e6fcb` `97a5187b2` |
| `intergrax/runtime/observability/export_bridge.py` | `e8064d72e` `e4079dfb1` `cc59968df` |
| `intergrax/runtime/observability/journal_export.py` | `24d97d45e` `e8064d72e` `e4079dfb1` `c2b726947` |

### Sentinel `r4q` (old baseline `52b9dc41ed7dd83e5516d852f1ef7295cc0b10af`): 2 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/runtime/observability/reconstruction/execution_lineage_reconstruction.py` | `20af8b8e6` |
| `intergrax/runtime/observability/reconstruction/execution_reconstruction.py` | `20af8b8e6` `4c6b7d05e` `65f7e1ef4` `055ed448c` `c5e1a8987` |

### Sentinel `final` (old baseline `eba9f6bff1e19c14e9590ff22fb6312e27463450`): 56 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/contracts/runtime_event.py` | `60a6c3b29` `69f5e6fcb` |
| `intergrax/runtime/events/active_runtime_event_recorder.py` | `7d782af85` `54936ecf7` |
| `intergrax/runtime/events/context_skill_recording.py` | `e4079dfb1` `63e18ae92` `7d782af85` `54936ecf7` `6003cb0db` |
| `intergrax/runtime/events/event_bus.py` | `f9636b61d` |
| `intergrax/runtime/events/event_catalog.py` | `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/evidence_persistence_adapter.py` | `f9636b61d` |
| `intergrax/runtime/events/llm_call_recording.py` | `7d782af85` `54936ecf7` `bb1b7fa76` |
| `intergrax/runtime/events/payload_registry.py` | `adb4ce92c` `afcb2cf6d` `0e5262199` |
| `intergrax/runtime/events/payloads/__init__.py` | `afcb2cf6d` `1974bbd9a` `7d782af85` `54936ecf7` `c5e1a8987` `a9b4b752b` `d8a502174` |
| `intergrax/runtime/events/payloads/canonical.py` | `afcb2cf6d` `7d782af85` `54936ecf7` `cfb817acb` `1de7e69ea` |
| `intergrax/runtime/events/payloads/platform_families.py` | `1974bbd9a` `a9b4b752b` `1f7372e18` |
| `intergrax/runtime/events/payloads/spine_families.py` | `afcb2cf6d` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/planner_events.py` | `e8064d72e` `5501923fe` |
| `intergrax/runtime/events/queue_lifecycle.py` | `c02f3944c` `10263b94c` `4fad6fe94` |
| `intergrax/runtime/events/runtime_event_identity.py` | `972b73e55` |
| `intergrax/runtime/events/runtime_event_payload_policy.py` | `afcb2cf6d` `7d782af85` `54936ecf7` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/schema_guard.py` | `adb4ce92c` `2bd347fa0` |
| `intergrax/runtime/events/signals.py` | `972b73e55` |
| `intergrax/runtime/events/spine_consolidation.py` | `972b73e55` `dc8ab5ade` `4c85557f3` `d8a502174` |
| `intergrax/runtime/events/spine_payload_codec.py` | `afcb2cf6d` `f7e7127a9` `4e9da45db` `7d782af85` `54936ecf7` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/store.py` | `cd0a939ae` `c2b726947` `91d8cd051` `8d4b5b37f` |
| `intergrax/runtime/events/stores/validating_runtime_event_store.py` | `afcb2cf6d` `4e9da45db` |
| `intergrax/runtime/events/tool_event_summary.py` | `c14e15f49` |
| `intergrax/runtime/events/trace_bridge.py` | `afcb2cf6d` `972b73e55` `09be5f6b8` `d25f6f1e0` `a33320ab8` `e8064d72e` `e4079dfb1` `e7a754f68` `737a26965` `dc8ab5ade` `b3c616515` `010691b82` |
| `intergrax/runtime/events/transport_read.py` | `c14e15f49` |
| `intergrax/runtime/events/unified_run_journal.py` | `e8064d72e` |
| `intergrax/runtime/events/validating_evidence_persistence_port.py` | `f9636b61d` `55a7871c9` `4e9da45db` |
| `intergrax/runtime/observability/causal_evidence_record_codec.py` | `230d9500d` |
| `intergrax/runtime/observability/document_store_causal_evidence_persistence.py` | `ef8292179` `972b73e55` |
| `intergrax/runtime/observability/elasticsearch_export_wiring.py` | `972b73e55` `24d97d45e` `209b27779` |
| `intergrax/runtime/observability/emitter.py` | `972b73e55` `e8064d72e` `e4079dfb1` |
| `intergrax/runtime/observability/event_delivery/async_export_runner.py` | `24d97d45e` |
| `intergrax/runtime/observability/event_delivery/bounded_event_sink.py` | `b909c7315` |
| `intergrax/runtime/observability/event_delivery/otlp_event_export_sink.py` | `5a87046ba` |
| `intergrax/runtime/observability/event_delivery/queue_backed_event_delivery_buffer.py` | `b909c7315` |
| `intergrax/runtime/observability/event_delivery/runtime_event_delivery.py` | `c5e1a8987` `d8a502174` |
| `intergrax/runtime/observability/export_boundary.py` | `69f5e6fcb` `97a5187b2` |
| `intergrax/runtime/observability/export_bridge.py` | `e8064d72e` `e4079dfb1` `cc59968df` |
| `intergrax/runtime/observability/export_wiring.py` | `cc59968df` |
| `intergrax/runtime/observability/extension_sdk.py` | `e8064d72e` |
| `intergrax/runtime/observability/harness_slos.py` | `d8a502174` |
| `intergrax/runtime/observability/journal_export.py` | `24d97d45e` `e8064d72e` `e4079dfb1` `c2b726947` |
| `intergrax/runtime/observability/modality_metrics.py` | `216a9f592` `972b73e55` `e4079dfb1` |
| `intergrax/runtime/observability/operator_wiring.py` | `972b73e55` |
| `intergrax/runtime/observability/otlp_exporter.py` | `24d97d45e` |
| `intergrax/runtime/observability/otlp_http_transport.py` | `24d97d45e` `838ea2e9c` |
| `intergrax/runtime/observability/otlp_json_payload.py` | `24d97d45e` |
| `intergrax/runtime/observability/persistence_conformance.py` | `adb4ce92c` |
| `intergrax/runtime/observability/qualification_runtime_trace.py` | `62b977fa6` `e8064d72e` `e4079dfb1` `4180ccedc` `ff2948256` `cfb817acb` `772cb8b40` `1de7e69ea` |
| `intergrax/runtime/observability/reconstruction/execution_reconstruction.py` | `4c6b7d05e` `65f7e1ef4` `055ed448c` `c5e1a8987` |
| `intergrax/runtime/observability/reconstruction/integration_configuration_provenance_projection.py` | `055ed448c` `c5e1a8987` `25df09093` |
| `intergrax/runtime/observability/reconstruction/policy_provenance_projection.py` | `65f7e1ef4` `a452de39a` |
| `intergrax/runtime/observability/reconstruction/profile_provenance_projection.py` | `65f7e1ef4` |
| `intergrax/runtime/observability/runtime_event_export_mapping.py` | `69f5e6fcb` |
| `intergrax/runtime/observability/runtime_event_export_models.py` | `69f5e6fcb` |
| `intergrax/runtime/observability/trace_scope.py` | `972b73e55` |

### Sentinel `h1` (old baseline `62fdceac2122738751a8a1caeffe16c986dfe47d`): 26 drifted path(s)

| File | Commits since old baseline |
| --- | --- |
| `intergrax/runtime/events/active_runtime_event_recorder.py` | `7d782af85` `54936ecf7` |
| `intergrax/runtime/events/context_skill_recording.py` | `e4079dfb1` `63e18ae92` `7d782af85` `54936ecf7` `6003cb0db` |
| `intergrax/runtime/events/event_bus.py` | `f9636b61d` |
| `intergrax/runtime/events/event_catalog.py` | `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/evidence_persistence_adapter.py` | `f9636b61d` |
| `intergrax/runtime/events/llm_call_recording.py` | `7d782af85` `54936ecf7` `bb1b7fa76` |
| `intergrax/runtime/events/payload_registry.py` | `adb4ce92c` `afcb2cf6d` `0e5262199` |
| `intergrax/runtime/events/payloads/__init__.py` | `afcb2cf6d` `1974bbd9a` `7d782af85` `54936ecf7` `c5e1a8987` `a9b4b752b` `d8a502174` |
| `intergrax/runtime/events/payloads/canonical.py` | `afcb2cf6d` `7d782af85` `54936ecf7` `cfb817acb` `1de7e69ea` |
| `intergrax/runtime/events/payloads/platform_families.py` | `1974bbd9a` `a9b4b752b` `1f7372e18` |
| `intergrax/runtime/events/payloads/spine_families.py` | `afcb2cf6d` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/planner_events.py` | `e8064d72e` `5501923fe` |
| `intergrax/runtime/events/queue_lifecycle.py` | `c02f3944c` `10263b94c` `4fad6fe94` |
| `intergrax/runtime/events/runtime_event_identity.py` | `972b73e55` |
| `intergrax/runtime/events/runtime_event_payload_policy.py` | `afcb2cf6d` `7d782af85` `54936ecf7` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/schema_guard.py` | `adb4ce92c` `2bd347fa0` |
| `intergrax/runtime/events/signals.py` | `972b73e55` |
| `intergrax/runtime/events/spine_consolidation.py` | `972b73e55` `dc8ab5ade` `4c85557f3` `d8a502174` |
| `intergrax/runtime/events/spine_payload_codec.py` | `afcb2cf6d` `f7e7127a9` `4e9da45db` `7d782af85` `54936ecf7` `c5e1a8987` `d8a502174` |
| `intergrax/runtime/events/store.py` | `cd0a939ae` `c2b726947` `91d8cd051` `8d4b5b37f` |
| `intergrax/runtime/events/stores/validating_runtime_event_store.py` | `afcb2cf6d` `4e9da45db` |
| `intergrax/runtime/events/tool_event_summary.py` | `c14e15f49` |
| `intergrax/runtime/events/trace_bridge.py` | `afcb2cf6d` `972b73e55` `09be5f6b8` `d25f6f1e0` `a33320ab8` `e8064d72e` `e4079dfb1` `e7a754f68` `737a26965` `dc8ab5ade` `b3c616515` `010691b82` |
| `intergrax/runtime/events/transport_read.py` | `c14e15f49` |
| `intergrax/runtime/events/unified_run_journal.py` | `e8064d72e` |
| `intergrax/runtime/events/validating_evidence_persistence_port.py` | `f9636b61d` `55a7871c9` `4e9da45db` |

## Per-commit disposition (64 commits, chronological)

Sentinel column: `r1` `r2` `r3` `r4q` `final` `h1` = the sentinel whose protected path the commit touched. Evidence column: a test file name from the 474-test run (see above), an E-group, or a test file with its own result (passed count and tested SHA in the cell or in the list below).

Verdicts: compatible typing/refactor; compatible strengthens; compatible additive; compatible stricter (new fail-closed raises); net zero (added, then removed); defect fixed later in the window; EXCEPTION weaker durability class.

| Commit | Date | Subject | Sentinels | Verdict | Evidence | Diff fact |
| --- | --- | --- | --- | --- | --- | --- |
| `20af8b8e6` | 2026-09-16 | OBS-CONTRACT-BOUNDARY-1: make execution reconstruction contract-owned | r4q | compatible, typing/refactor only | E7 | reconstruction DTOs moved to contracts; behaviour unchanged |
| `62b977fa6` | 2026-09-18 | OBS-DIAG-P2A-R2: normalize completion alignment trace ownership | final | compatible, typing/refactor only | E2 | trace ownership normalised in qualification_runtime_trace; no write-path change |
| `ef8292179` | 2026-09-19 | fix(diagnostics): repair document query cursor contract reference | final | compatible, typing/refactor only | tests/unit/runtime/observability/test_durable_causal_evidence_persistence.py (15 passed, run at 2f933e8f7 plus this PR's test and comment edits) | import of DocumentQueryCursorCodec only |
| `b909c7315` | 2026-09-19 | refactor(observability): abstract bounded event delivery buffer | final | compatible, additive | E6 | delivery buffer behind a port; capacity must equal policy; unhealthy sink rejects; admission unchanged |
| `adb4ce92c` | 2026-09-21 | refactor(obs-diag): close strong typing and contract boundaries | final,h1 | compatible, strengthens guarantee | E2 | canonical write boundary requires typed envelope, mismatch fails closed |
| `afcb2cf6d` | 2026-09-21 | refactor(obs-diag): complete runtime event payload typing | final,h1,r1,r2 | compatible, strengthens guarantee | E1,E2 | validating store prepares canonical payload then schema-checks before inner append |
| `f9636b61d` | 2026-09-21 | refactor(obs-diag): enforce canonical runtime event write boundary | final,h1,r1 | compatible, strengthens guarantee | E1 | bus history, delivery and handlers use the persisted canonical event; commit before delivery unchanged; tenant resolution unchanged |
| `55a7871c9` | 2026-09-21 | refactor(obs-diag): close persistence lifecycle and static typing gaps | final,h1 | compatible, strengthens guarantee | E1 | validating port no longer closes a borrowed evidence port (explicit test) |
| `216a9f592` | 2026-09-21 | fix(architecture): harden W3 typed trace and retrieval contracts | final | compatible, typing/refactor only | E5 | typed trace/retrieval contract hardening in modality_metrics |
| `972b73e55` | 2026-09-21 | refactor(diagnostics,obs): harden protocol and persistence type boundaries | final,h1 | compatible, stricter (new fail-closed raises) | tests/unit/runtime/observability/test_operator_wiring.py (40 passed, run at 2f933e8f7 plus this PR's test and comment edits) | adds id and type validation that raises: events/spine_consolidation.py:214 validate_event_id(parent_event_id); observability/trace_scope.py:89-90 validate_run_id/validate_task_id; operator_wiring.py:229-232 TypeError for a backend that is not an ObservabilityExporter; document_store_causal_evidence_persistence.py:1348-1353 TypeError for a store that is not a ConditionalDocumentStore. Stricter, fail closed, not 'no behaviour change' |
| `f7e7127a9` | 2026-09-21 | feat(runtime): rozszerz legacy spine codec i typed DECISION_EMITTED | final,h1 | defect, fixed later in the window | test_spine_human_payload_codec.py | typed legacy-spine codec; defect: derived option_selected from options[0] for human approval events, fixed by 9a33246a3 (listed below). Its 'unknown' defaults for EXTERNAL_OPERATION_FAILED remain, but the only producer (runtime/external_operations/diagnostic/runtime_event_recorder.py:93) always passes operation_attempt_id, provider_id and operation_type |
| `4e9da45db` | 2026-09-21 | test(obs-diag): close EC1 canonical write validation gates | final,h1,r1,r2 | compatible, strengthens guarantee | E1 | codec ValueError mapped to RuntimeEventSchemaError (fail closed, same exception family) |
| `230d9500d` | 2026-09-21 | refactor(observability): strongly type causal evidence codec | final | compatible, typing/refactor only | test_npsc5f_v1_v2_compatibility.py | causal evidence codec strong typing; v1 and v2 compatibility file in the run |
| `24d97d45e` | 2026-09-21 | refactor(observability): close runtime weak typing boundaries | final,r3 | compatible, typing/refactor only | E5 | weak typing removed in export modules (dict[str, object], typed OTLP key values) |
| `09be5f6b8` | 2026-09-21 | fix(hitl): preserve approval identity on spine and resume rotation | final,h1 | compatible, strengthens guarantee | E2 | approval identity preserved on spine and resume rotation |
| `209b27779` | 2026-09-21 | fix(obs-diag): close final EC1 pyright contract blockers | final | compatible, typing/refactor only | E5 | pyright contract blockers only |
| `1974bbd9a` | 2026-09-22 | fix(obs-diag): close EC2 final qualification blockers | final,h1 | compatible, additive | E2 | DiagnosticSubsystemFailure payload family registered |
| `d25f6f1e0` | 2026-09-22 | fix(observability): align step-started trace payload | final,h1 | compatible, strengthens guarantee | E2 | step-started trace payload aligned to typed graph_node envelope |
| `a33320ab8` | 2026-09-22 | fix(observability): close canonical step payload family | final,h1 | compatible, strengthens guarantee | E2 | step payload family closed under the typed envelope |
| `cd0a939ae` | 2026-09-25 | refactor(persistence): move sqlite runtime composition out of integrations | final,h1 | compatible, typing/refactor only | E1 | sqlite runtime composition moved out of integrations |
| `5a87046ba` | 2026-09-26 | feat(harness): type observability transport and recertify W5 | final | compatible, typing/refactor only | E6 | OtlpTransportPort.export now takes only ObservabilityExportPayload (was object); events mapped by envelope_from_observability_export_payload |
| `e8064d72e` | 2026-09-30 | fix(ebh): eliminate closed-world nexus leakage outside execution engine | final,h1,r2,r3 | compatible, typing/refactor only | E4,E5 | imports of PersistedRun/RunTraceReader moved to contracts; ordering and export logic untouched |
| `e4079dfb1` | 2026-09-30 | fix(ebh): complete zero-leakage nexus isolation | final,h1,r3 | compatible, typing/refactor only | test_trace_bridge.py | deleted events/trace_bridge.py (parser trace bridge relocated for nexus isolation); restored as a 6-line shim by e7a754f68 and refilled by 737a26965 |
| `e7a754f68` | 2026-09-30 | fix(ebh): restore events trace_bridge shim after EE move | final,h1 | compatible, typing/refactor only | test_trace_bridge.py | restores events/trace_bridge.py (+6 lines) after e4079dfb1 deleted it |
| `737a26965` | 2026-09-30 | fix(ebh): finalize nexus isolation verification and tenant closure | final,h1 | compatible, strengthens guarantee | test_trace_bridge.py | trace_bridge.py +617 lines: nexus isolation verification and tenant closure; file back in place |
| `4180ccedc` | 2026-10-01 | refactor(ebh): close neutral host wiring contracts | final | compatible, stricter (new fail-closed raises) | E2 | neutral host wiring contracts; exact type checks raise TypeError (nexus_loop.py DecisionExposureSelectionComposition, qualification_runtime_trace.py CompletionAlignmentDiagV1) |
| `cc59968df` | 2026-10-01 | refactor(ebh): canonicalize runtime plugin registration contract | final,r3 | compatible, typing/refactor only | E5 | plugin contract drops the local PolicyEngineLike and RuntimeEventBusLike protocols and the HookRegistry import; bus typed as HostOrchestrationRuntimeEventPort |
| `63e18ae92` | 2026-10-02 | fix(context): harden structural runtime dependency contracts | final,h1 | compatible, typing/refactor only | E3 | structural runtime dependency contracts in context_skill_recording; tenant of those events now asserted by test_context_recording_tenant.py |
| `4c6b7d05e` | 2026-10-05 | test(trace): certify end-to-end execution reconstruction | final,r4q | compatible, stricter (new fail-closed raises) | E7 | execution_reconstruction.py adds _validate_cross_source_execution_identity_coherence: a foreign execution_id raises ExecutionReconstructionIntegrityError (stricter) plus lineage membership proof |
| `7d782af85` | 2026-10-06 | feat(trace): bind model calls to canonical context evidence | final,h1 | compatible, additive | tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py (4 passed, run at 2f933e8f7 plus this PR's test and comment edits) | adds context assembly binding fields to model-call evidence; defect: the recorder binding set the tenant ContextVar but reset only the recorder token, so the tenant stayed set after the scope; fixed by 54936ecf7 |
| `54936ecf7` | 2026-10-06 | fix(trace): harden context decision and model call attribution | final,h1 | compatible, strengthens guarantee | tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py (4 passed, run at 2f933e8f7 plus this PR's test and comment edits) | resets the tenant ContextVar with the recorder (binding.tenant_token) and hardens context decision attribution; closes the leak of 7d782af85 |
| `bb1b7fa76` | 2026-10-06 | fix(trace): scope context model relation and close P4 qualification | final,h1 | compatible, strengthens guarantee | tests/qualification/trace_x/test_trace_x_p4_r2_lifecycle.py (6 passed, run at 2f933e8f7 plus this PR's test and comment edits) | relation scoping lives in runtime/llm/model_call_attribution.py:99-119 (pending context assembly bind and reset) and :154-196 (model_call_attribution_scope); llm_call_recording.py only loses 2 lines |
| `65f7e1ef4` | 2026-10-07 | TRACE-X-P5-R1: attribute policy and profile provenance in execution reconstruction. | final,r4q | compatible, additive | E7 | policy and profile provenance projection; additive read model |
| `a452de39a` | 2026-10-07 | TRACE-X-P5-R1-R1: canonical policy read and child profile inheritance. | final | compatible, strengthens guarantee | E7 | policy provenance reads the typed envelope and fails closed on invalid envelope |
| `055ed448c` | 2026-10-09 | TRACE-X-P5-R2-P4: project integration config provenance into reconstruction. | final,r4q | compatible, additive | E7 | integration configuration provenance projection, optional reader (NOT_CONFIGURED by default) |
| `c5e1a8987` | 2026-10-09 | feat(trace-x): implement P4-R2 pin recovery staging and requirement spine | final,h1,r4q | compatible, additive | E2,E7 | requirement-spine event type, payload, codec, delivery priority CRITICAL |
| `25df09093` | 2026-10-10 | fix(trace-x): close P4 integrity matrix blocker 34 with exact evidence | final | compatible, strengthens guarantee | E7 | integrity blocker closed in provenance projection (stricter) |
| `60a6c3b29` | 2026-10-11 | fix(compat-x): close persisted legacy migration policy | final | compatible, strengthens guarantee | E2 | persisted runtime event deserialisation: explicit version gate, v1 retired, fail closed |
| `0e5262199` | 2026-10-11 | fix(runtime): fail-closed payload_schema_version on typed envelopes | final,h1 | compatible, strengthens guarantee | E2 | payload_schema_version required, int, must match schema (fail closed) |
| `69f5e6fcb` | 2026-10-11 | fix(compat-x): enforce single runtime event version authority | final,r3 | compatible, strengthens guarantee | E5 | export envelope takes source_schema_id from the source, single version authority |
| `a9b4b752b` | 2026-10-17 | Register typed platform.hook violation payload and durable Gate B evidence. | final,h1 | compatible, additive | E2 | typed platform.hook violation payload registered |
| `c2b726947` | 2026-10-23 | QUAL-X-FINAL: align Nexus persistence injection with EvidencePersistencePort. | final,h1,r3 | compatible, typing/refactor only | E1 | store.py:78-80 returns an implementation that is not a RuntimeEventPersistence unwrapped (not validating-wrapped by the store factory); the bus still wraps it. runtime_store parameters typed as EvidencePersistencePort |
| `97a5187b2` | 2026-11-13 | fix(pdc): B-P6-R integration repairs, items 8-14 and 16-17 (T-IGX-036-T) | final,r3 | compatible, typing/refactor only | E5 | formatting, UTC alias, import ordering in export_boundary; schema fields unchanged |
| `91d8cd051` | 2026-11-19 | chore(lint): mechanical ruff fix and format of write-set files (T-IGX-043-A S4a) | final,h1 | compatible, typing/refactor only | E1 | mechanical ruff fix |
| `8d4b5b37f` | 2026-11-20 | feat(nexus): explicit routing posture, fail-closed persistence and context composition (T- | final,h1 | compatible, strengthens guarantee | tests/unit/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py:111 test_strict_loop_ignores_ambient_runtime_events_env (file: 16 passed, run at 2f933e8f7 plus this PR's test and comment edits) | production_mode raises RuntimeEventPersistenceNotConfiguredError without persistence and ignores the ambient runtime-events env var |
| `ff2948256` | 2026-11-22 | Complete RW-GATES RuntimeEvent schema alignment and negative tests. | final | compatible, additive | E2 | adds TRACE_BRIDGE_PAYLOAD_SCHEMA_ID constant and qualification_runtime_trace_diagnostic_schema_ids() accessor (plus an import reorder) and negative tests |
| `cfb817acb` | 2026-11-24 | fix(runtime): align evaluator trace bridge with graph_node.v1 | final,h1 | net zero (added, then removed) | E2 | added graph_node_step_started_message to payloads/canonical.py (rest of the +/-620 lines is line-ending churn); the helper is absent from the tree after 1de7e69ea. Not a lasting strengthening |
| `772cb8b40` | 2026-11-25 | Merge EC-V3 integration branch tip into development. | final | compatible, typing/refactor only | E2 | merge of EC-V3 branch; only qualification_runtime_trace delta |
| `1de7e69ea` | 2026-11-25 | P0: replay ARCH-FREEZE unpublished paths onto fc-train base. | final,h1 | compatible, stricter (new fail-closed raises) | E2 | 66-file replay of unpublished arch-freeze paths; in payloads/canonical.py it removes graph_node_step_started_message (added by cfb817acb). Not typing only |
| `c02f3944c` | 2026-12-05 | fix(queueing): move queue lifecycle event semantics into the runtime | final,h1 | net zero (added, then removed) | E8 | queue lifecycle semantics added; withdrawn by 10263b94c |
| `10263b94c` | 2026-12-05 | revert(arch-freeze): withdraw early FRZ-BND-06 implementation pending approval | final,h1 | net zero (added, then removed) | E8 | revert of c02f3944c |
| `4fad6fe94` | 2026-12-05 | refactor(queueing): move queue lifecycle event semantics into the runtime events package | final,h1 | compatible, additive | tests/unit/architecture/test_rw_gates_transport_semantics.py (62 passed, run at 2f933e8f7 plus this PR's test and comment edits) | queue lifecycle event semantics added as a new module in the events package |
| `c14e15f49` | 2026-12-06 | refactor(runtime): move transport reads of runtime events into the runtime events package | final,h1 | compatible, additive | tests/unit/architecture/test_rw_gates_transport_semantics.py (62 passed, run at 2f933e8f7 plus this PR's test and comment edits) | transport reads of runtime events added as new read-only modules |
| `dc8ab5ade` | 2026-12-07 | fix(events): keep unclassified trace diagnostics off the step spine | final,h1 | EXCEPTION: weaker durability class | test_trace_bridge.py, test_event_catalog.py | EXCEPTION: unclassified trace diagnostics that were STEP_STARTED (MANDATORY) became DOMAIN_SIGNAL platform.diagnostic.trace with DEBUG retention, i.e. BEST_EFFORT (evidence_durability.py:38-50, event_bus.py:396-409, spine_consolidation.py:152-157). Reason: they were invented step evidence. Accepted 2026-12-13 (AF-PKG2-PR1727) |
| `b3c616515` | 2026-12-07 | fix(events): bridge non-model-call LLM diagnostics as diagnostic signals (#1030) | final,h1 | EXCEPTION: weaker durability class | test_trace_bridge.py | EXCEPTION: routing, catalog-miss and judge diagnostics that were LLM_CALL (MANDATORY) became signals (BEST_EFFORT); delivery priority of former LLM_CALL rows also fell. Reason: they were invented model-call evidence, not model invocations. Accepted 2026-12-13 (AF-PKG2-PR1727) |
| `4c85557f3` | 2026-12-07 | fix(events): spine budget 59 and scenario runtime build inputs (T-IGX-188-A) (#1026) | final,h1 | compatible, typing/refactor only | E2 | spine budget constant |
| `010691b82` | 2026-12-07 | fix(events): bridge model-call diagnostics as signals and clear TRACE-X reds (T-IGX-202-A) | final,h1 | EXCEPTION: weaker durability class | test_trace_bridge.py | EXCEPTION: removes the last bridge to LLM_CALL (core_llm call_recorded and adapter_returned diagnostics): MANDATORY became BEST_EFFORT signals. Real llm_call.v3 evidence is written only by the model-call recorder. Accepted 2026-12-13 (AF-PKG2-PR1727) |
| `1f7372e18` | 2026-12-08 | fix: break the hooks/events import cycle and record EC-25 BLOCKS verdicts (M-003) (#1226) | final,h1 | compatible, typing/refactor only | E2 | import cycle broken by moving HookAction to contracts |
| `d8a502174` | 2026-12-08 | fix: give policy gate audits their own event type (M-002) (#1284) | final,h1 | compatible, additive | E2 | POLICY_ENFORCEMENT_AUDIT own event type and payload; not governance evidence |
| `838ea2e9c` | 2026-12-09 | C5-fix-B (WIP, stopped): hosted ASGI behaviour tests, worker skill pin resolution, shared  | final | compatible, typing/refactor only | tests/unit/utils/test_egress_http_clients.py (10 passed, run at 2f933e8f7 plus this PR's test and comment edits) | otlp_http_transport builds its client through build_egress_async_client; the egress guard can refuse outbound requests for handlers declared without external side effects |
| `2bd347fa0` | 2026-12-10 | AFS-W3-14: close EX-L-13 and D5-R002, record owned RW-GATES findings (#1485) | final,h1 | compatible, strengthens guarantee | tests/qualification/trace_x/test_trace_x_p4_r3_abandoned_context.py (5 passed, run at 2f933e8f7 plus this PR's test and comment edits) | schema guard rejects a primary llm_call.v3 without a context assembly reference; ancestor of b0350ca2f (dated 2026-12-10) |
| `6003cb0db` | 2026-12-11 | AFS-W3-19: tenant propagation on boundary events (FRZ-TEN-02, FRZ-TEN-07) (#1627) | final,h1 | compatible, strengthens guarantee | test_afs_w3_19_boundary_event_tenant.py | tool and skill boundary events take tenant_id from the active scope. `test_context_recording_tenant.py` (new) asserts the tenant of context-candidate collected, dropped, validation-failed, trimmed and assembled events on a real `RuntimeEventBus` with a negative control (no tenant bound, other tenant bound) |
| `5501923fe` | 2026-12-12 | AFS-W2-08: retarget 2 stale guards, decouple planner events from execution runtime_state | final,h1 | compatible, strengthens guarantee | E8 | planner events take explicit tenant_id/run_id/metadata instead of RuntimeState |
| `9a33246a3` | 2026-12-12 | AFS-W2-08-P22: human approval codec never derives the choice from offered options (#1730) | final,h1 | compatible, strengthens guarantee | test_spine_human_payload_codec.py (re-run here) | P22: the codec no longer derives the choice from the offered options; HUMAN_APPROVAL_RECEIVED without a recorded choice raises ValueError, a request without one stays 'pending'. Only protected file in 933af5845..9a33246a3: events/spine_payload_codec.py |

## Refresh onto development at `ba6b32218` (window `9a33246a3..ba6b32218`, 45 commits)

Operator decision relayed by the orchestrating session on 2026-12-13 (not signed by the Operator here). The order in chat, English rendering: "for all decisions choose the recommended answers autonomously and continue the roadmap to the very end". The recommended option is accepted: the MANDATORY to BEST_EFFORT change for trace diagnostics (`dc8ab5ade`, `b3c616515`, `010691b82`) is an **accepted exception**; real `llm_call.v3` evidence stays MANDATORY (pinned by `test_evidence_durability_class_pins.py`). This replaces the earlier statement that the exception was not accepted and that the PR must not merge before the decision; the review FAIL at `2f933e8f7` stays recorded as history. The acceptance covers that exception only. Decision register row: `AF-PKG2-PR1727` in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (merged by PR 1778).

Method: `git diff-tree` of every commit in the window against the protected paths of all sentinels (`is_evidence_plane_protected_production_path` for the Final plane, which includes the R1 to R4 sets, the `intergrax/runtime/events/` prefix used by H1, `observability/`, `contracts/runtime_event.py`, `contracts/historical_reconstruction.py`), then the diff of every commit that changes a product file was read.

Result: **no commit in the window changes a protected path.** The collectors for r1, r2, r3, r4-quality and Final report empty drift from `9a33246a3`, so those five baselines are not moved (moving them would change no check). Because baselines are path-scoped, later commits outside the protected plane (nexus/uaep, hosts, environment_profile) cannot turn them red. The H1 sentinel is bound to `origin/development` and the whole `intergrax/runtime/events/` prefix; its 26 drifted paths since `62fdceac2` are covered by the 64-row table above (column `h1`) and the window adds no events change. Its two constants are NOT moved (see "H1 sentinel: unchanged and red").

Product code in the window that is not behaviour-neutral for the surrounding system is described per commit below; none is a defect in a protected plane. No commit was found to be a real defect.

| Commit | Date | Subject | Disposition (diff read) |
| --- | --- | --- | --- |
| `2afeddb62` | 2026-12-12 | ECS-S5-30-V: independent verdict on the Campaign C surface classification (NOT ACCEPTED) ( | documents and tests only (no product file); no protected file. |
| `5a4fafa6e` | 2026-12-12 | ECS-S5-27-R1: refresh Campaign B closure record against the independent verdict (#1731) | documents and tests only (no product file); no protected file. |
| `54615418b` | 2026-12-12 | ECS-S2-01-RP2: COMPAT-X re-pin 3 and REPLAY-X production-delta rows (#1732) | documents and tests only (no product file); no protected file. |
| `8b223565c` | 2026-12-12 | ECS-S5-27-N1: negative controls and test guard from the Campaign B follow-up list (#1733) | documents and tests only (no product file); no protected file. |
| `2bfbe6943` | 2026-12-12 | IIS-W0-02: re-verify the closed II-W0-02 capability contract (#1724) | documents and tests only (no product file); no protected file. |
| `2695eac3a` | 2026-12-12 | ECS-X-PRODV: independent verdict on five merged product corrections (#1735) | documents and tests only (no product file); no protected file. |
| `e5b93ce30` | 2026-12-12 | IIS-W0-03: documentary re-verification of II-W0-03 at the candidate baseline (#1736) | documents and tests only (no product file); no protected file. |
| `c7a5253b7` | 2026-12-12 | ECS-S1-16-R1: drop six impact entries, replay-x rows, audit to 2bfbe6943, evidence V3 (#17 | enterprise-audit impact map data and `impact_map.py` (audit tooling); not a runtime event or evidence path. Neutral to the planes. |
| `94f571c60` | 2026-12-12 | AFS-W2-03-P2: non-author read of nine EDER rows, roadmap wording fixes, getattr test fix ( | documents and tests only (no product file); no protected file. |
| `6a326342a` | 2026-12-12 | AFS-W2-08-P23: replay-X production delta disposition for the P22 approval codec change (#1 | documents and tests only (no product file); no protected file. |
| `8db4d1fc5` | 2026-12-12 | ECS-S5-30-R1: correct the Campaign C surface classification after verdict NOT ACCEPTED (#1 | documents and tests only (no product file); no protected file. |
| `1aab09e96` | 2026-12-12 | AFS-W2-03-P3: close nine EDER rows confirmed by non-author reads (#1741) | documents and tests only (no product file); no protected file. |
| `296c551a6` | 2026-12-12 | AFS-W2-08-P26: record PT-B02 local rows at 6a326342a (#1744) | documents and tests only (no product file); no protected file. |
| `204e16d62` | 2026-12-12 | ECS-X-PRODV-R1: DSN and LKW corrections from the independent verdict (#1739) | Slack companion host and document-store queue `colocated_worker.py` (worker DSN and in-flight count) with their tests; no events/observability file. Neutral to the planes; proved by its own new tests. |
| `c499ad097` | 2026-12-12 | IIS-W0-04: documentary re-verification of II-W0-04 at the candidate baseline (#1743) | documents and tests only (no product file); no protected file. |
| `4d3accabf` | 2026-12-12 | ECS-S5-27-N2: settle the remaining EQOA-A4-015 rows (#1734) | nexus task classifier, agent engine, uaep executor and one execution wiring file: explicit classifier posture (+43/-10 lines). Outside every protected path (nexus/execution wiring only); no event emitter or recorder touched. |
| `9d2eccada` | 2026-12-12 | ECS-S5-27-N2-V: independent verdict on PR 1734 (ACCEPTED WITH FINDINGS) (#1746) | documents and tests only (no product file); no protected file. |
| `e965e64c9` | 2026-12-12 | AFS-W2-08-P26: correct the R24 nt19 cause in the diagnostic runs record (#1747) | documents and tests only (no product file); no protected file. |
| `b39bc8766` | 2026-12-12 | AFS-W2-03-P4: remove the unlinked independent-audit claim for HARNESS-QINF-01 (#1745) | documents and tests only (no product file); no protected file. |
| `d27dba53c` | 2026-12-12 | ECS-S2-01-RP2-V: independent verdict on COMPAT-X re-pin 3 (PR 1732) (#1748) | documents and tests only (no product file); no protected file. |
| `8ddc3b6e6` | 2026-12-12 | ECS-S5-30-V2: second independent verdict on the Campaign C surface classification (#1750) | documents and tests only (no product file); no protected file. |
| `a546763ac` | 2026-12-12 | ECS-X-PRODV-R2: production posture corrections (#1751) | nexus posture contract, plan validator (stricter), graph executor, planning runner and execution classifier wiring. Stricter, fail closed, outside every protected path; no event emitter, recorder or journal touched. |
| `3cc163893` | 2026-12-12 | AFS-W2-08-P25: block provider calls of cancelled tasks without a deadline resolver (#1749) | `execution/deadline_scope.py` adds `bind_active_execution_protected_work_admission_only` (cancellation-only admission) and `execution/runtime.py` blocks provider calls of cancelled tasks without a deadline resolver; stricter. `execution/` is the EE-final plane, not an NPSC-5F sentinel (see Not covered). |
| `f10d21892` | 2026-12-12 | AFS-W3-22: bound doctor checks (concurrency, per-child limit, progress) (#1752) | `cli/doctor.py` bounded checks; no runtime path. |
| `2809efb5d` | 2026-12-12 | AFS-W2-08-P28: certify GR-2-R3 root-admission bridges, unpin line number, add gate marker  | documents and tests only (no product file); no protected file. |
| `ca45bab16` | 2026-12-12 | AFS-W2-08-P27: serialize SQLite schema migrations under one write lock (#1755) | SQLite schema migrations serialized under one write lock in seven stores (context lifecycle, decision checkpoint, human, long-running, task memory, idempotency, agents persistence). No event store, journal or evidence file touched. Not part of this PR's change; it arrives with development. |
| `ee34255f3` | 2026-12-13 | ECS-S5-30-R2: correct the drift classification per the second verdict (#1753) | documents and tests only (no product file); no protected file. |
| `d64d65b03` | 2026-12-13 | AFS-W3-22: update known-red register rows KR-21, KR-45, KR-46 (#1758) | documents and tests only (no product file); no protected file. |
| `9a392f93a` | 2026-12-13 | IIS-W0-05: candidate re-verification record at the current baseline (#1757) | documents and tests only (no product file); no protected file. |
| `51fe0edf7` | 2026-12-13 | ECS-S2-01-GATE-R1: defined registry state, extension schema pin, ledger freshness (#1754) | documents and tests only (no product file); no protected file. |
| `95d52d254` | 2026-12-13 | AFS-W2-08-P30: scope replay-X production deltas and bind qualification heads to developmen | documents and tests only (no product file); no protected file. |
| `35c2be9b8` | 2026-12-13 | ECS-S5-27-V2: second independent verdict on the Campaign B closure (NOT ACCEPTED) (#1760) | documents and tests only (no product file); no protected file. |
| `ced199042` | 2026-12-13 | AFS-W2-08-P34: repair two stale architecture tests and gate four fast ones (#1762) | documents and tests only (no product file); no protected file. |
| `021674686` | 2026-12-13 | AFS-W2-08-P33: test the delegated request run id and row graph_executor.py (#1763) | documents and tests only (no product file); no protected file. |
| `abe5e85af` | 2026-12-13 | ECS-X-PRODV-R3: explicit executor posture, child run id decision, resume coverage (#1764) | nexus graph executor, nexus loop and posture contract: explicit executor posture and child run id decision (+15 lines). Outside every protected path. |
| `059aed979` | 2026-12-13 | AFS-W2-08-P32: harness root cancellation admission and nested deadline root composition (# | `execution/orchestration.py` and `execution/runtime.py`: harness root cancellation admission and nested deadline root composition. EE-final plane, not an NPSC-5F sentinel (see Not covered). |
| `dd7b0c069` | 2026-12-13 | docs: normalize line endings to LF in six documents (#1767) | documents and tests only (no product file); no protected file. |
| `1ea0cd962` | 2026-12-13 | ECS-S5-27-DW3: independent verification of the open Campaign B items (#1768) | documents and tests only (no product file); no protected file. |
| `8cdddbb7a` | 2026-12-13 | AFS-W2-08-P35: parallel graph nodes can pop an inherited context binding (#1769) | `runtime/llm/model_call_attribution.py`: pending context-assembly binding is restored with `set` of the replaced value instead of `ContextVar.reset(token)`, so a parallel child task may pop an inherited binding. `runtime/llm/` is not a protected path. It touches the P4 model-call attribution that the trace_x p4 files prove; those files were run here. |
| `b3896bc05` | 2026-12-13 | AHS-W0-01: independent audit of AHE roadmap revision 2.0 and decision package for C-1..C-8 | documents and tests only (no product file); no protected file. |
| `9748f2805` | 2026-12-13 | AHS-W0-01: Operator decision record for revision 2.0 acceptance and C-1..C-8 (#1772) | documents and tests only (no product file); no protected file. |
| `6a6d13f18` | 2026-12-13 | AFS-W2-08-P36: row the PR 1764 and PR 1761 paths in the replay-x ledger (#1771) | documents and tests only (no product file); no protected file. |
| `d97743572` | 2026-12-13 | ECS-X-PRODV-R4: a delegated child never sees another execution's pending context-assembly  | `runtime/llm/model_call_attribution.py`: `peek_pending_context_assembly_event_id` returns "" when the head binding belongs to another execution (a child never sees a parent or sibling pending id). Stricter attribution, outside the protected paths; the trace_x p4 files were run here. |
| `ae2ce3a50` | 2026-12-13 | AHS-W0-01-CORR: accepted corrections F-1, F-3, F-4 and C-1..C-8 (#1773) | documents and tests only (no product file); no protected file. |
| `ba6b32218` | 2026-12-13 | AFS-W2-08-P37: refresh the model_call_attribution.py replay-x row for PR 1766 (#1774) | documents and tests only (no product file); no protected file. |

## Second refresh: development `b3abc2b24` (window `ba6b32218..b3abc2b24`, 16 commits)

Merged into the branch at `dc745e794`. No commit in this window changes a protected path: the r1, r2, r3, r4-quality and Final collectors return empty from `9a33246a3`, and the window adds no path under `intergrax/runtime/events/` (`git diff --name-only ba6b32218 b3abc2b24 -- intergrax/runtime/events/` is empty), so no baseline moves. H1 is unchanged and red (see "H1 sentinel: unchanged and red"). Per commit (diff files read):

| Commit | Disposition |
| --- | --- |
| `a8b89f4d4`, `25c18d302`, `4a71a3c88`, `de9064172`, `b45bbbbc6`, `2193b8100`, `c23930d03`, `b3abc2b24` | documents and tests only |
| `9140a2bf0`, `d55cf82f5` | `testing_support/decision_e2e/**/source_freeze_baseline.json` data (controlled alignment, model matrix, natural alignment baselines); not a protected path |
| `86848accb` | scripts and observer tooling plus `testing_support/pytest_admission.py` (getattr/setattr removal); no runtime path |
| `3b0c8e485` | application hosts and `intergrax/applications/_shared/development_serving_guard.py`: strict development serving refused; no event or evidence file |
| `09cba1adb` | nexus uaep executor, posture contract, agent engine, graph executor and one execution wiring file: fail closed on unset UAEP context assembly in strict posture (OD-031); stricter, outside every protected path |
| `d919674b2`, `12cadfc31` | `runtime/adaptive/**` promotion authority and evidence (stricter); outside every protected path |
| `02f3d12ac` | `runtime/nexus/tools/invoker.py`: one terminal classification helper for both invoker branches; outside every protected path |

## Freeze action

| Constant | Old | New |
| --- | --- | --- |
| `R1_POST_R2_QUALIFIED_BASELINE_SHA` | `33576b80521d` | `9a33246a30e5` |
| `R2_POST_QUALIFIED_BASELINE_SHA` | `22c4793da4ba` | `9a33246a30e5` |
| `R3_POST_QUALIFIED_BASELINE_SHA` | `48a33db23fa` | `9a33246a30e5` |
| `R4_QUALITY_IMPLEMENTATION_SHA` | `52b9dc41ed7d` | `9a33246a30e5` |
| `NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA` | `eba9f6bff1e1` | `9a33246a30e5` |
| `NPSC5F_R3_H1_QUALIFIED_BASELINE_SHA` | `62fdceac2122` | unchanged (follow-up PR) |
| `NPSC5F_R3_H1_QUALIFICATION_RECORD_SHA` | `c94ba8ffe16e` | unchanged (follow-up PR) |
| `R4_POST_QUALIFIED_BASELINE_SHA` | `52b9dc41ed7d` | unchanged (no drift on its protected set) |

Hard pins updated with the constants: `test_npsc5f_final_evidence_plane_qualification`, `test_npsc5f_final_protected_drift`, `test_npsc5f_r4_final_reconstruction_quality_qualification_and_freeze`, `test_npsc5f_r4_quality_protected_drift`. Document pins: `NPSC_5F_R1_DURABLE_EVIDENCE_RE_SIGNOFF_PERSISTENCE_BOUNDARY.md`, `NPSC_5F_R4_FINAL_RECONSTRUCTION_QUALITY_QUALIFICATION_AND_FREEZE.md`. The H1 hard pin is not changed.

## Full CI result at ce5268b29 (history at that SHA, not green)

History at that SHA, not the current head. Run `49016719990`, profile `full`, tested head `ce5268b298646da498740e9bd78d5404319fbc75`; conclusion **FAILURE**. The current head is `659032631` plus the commit that adds this text: CI full run `49089963577` at `659032631` is in progress and its result is not known yet.

- Green: shards `runtime-qual-5e`, `runtime-qual-5f-r1`, `runtime-qual-5f-r2`, `runtime-qual-5f-r3`, `integrations`, `applications`, `rest`, `governance-quality`; `platform-plugin-windows-e2e`; both external-proof jobs (`diag-final-external-proof`, `durable-diagnostics-external-proof`).
- Shard `runtime`: 7077 passed, 3 skipped, 3 failed:
  - `test_ee_final_enterprise_no_execution_core_drift_since_revalidation` (EE-final, a separate item, see "Not covered");
  - `test_npsc5f_final_head_matches_origin_development` (compares HEAD with `origin/development`, so it is red on an unmerged branch);
  - `test_npsc5f_r3_h1_integrated_head_pin_recorded` (red on purpose until the separate H1 pin PR).
- `gate-governance-tier` and `gate-governance-wiring`: red on `harness_no_getattr` only (41 sites in `scripts/governance`, `scripts/hooks`, `scripts/observer` and `testing_support/pytest_admission.py`, plus 1 in `tests/unit/applications/test_ecs_x_posture_host_planner.py`). None of these files is changed by this PR. `gate-tests` is the aggregate job and is red because of the failures above.

## Local test results for the refresh (which file ran on which commit)

On `86cd0ba19` (branch tree = development `ba6b32218` + this PR; `b3abc2b24` was merged afterwards and changes no protected path):

- passed: p0 reconciliation 16; r1 resignoff 2; r1 event spine reconciliation 8; testing_support final drift 13; r4 quality drift 5; r4 final reconstruction quality 5; r4 final historical reconstruction 5; r1 final commit/tenant integrity 29; r2 final journal ordering 33; `test_distributed_observability_transport.py` 10; final evidence plane qualification 9 passed and 1 failed (`test_npsc5f_final_head_matches_origin_development`, red by design on any branch that is not the origin/development tip).
- **r3 not proven locally**: `test_npsc5f_r3_final_governed_evidence_export.py` hit the 1700 s timeout without a result. CI full run `49089963577` at `659032631` is in progress and its result is not known yet; the CI shard r3 is the proof.
- Not re-pinned and not fixed here: `test_ee_final_enterprise_no_execution_core_drift_since_revalidation` (execution core, needs a human enterprise requalification).

On the head after the review at `659032631` (H1 constants restored to `development`), run again: final drift, r4 quality drift, distributed transport and the durability class pin test (results in the PR body). The H1 file is expected red: `test_npsc5f_r3_h1_integrated_head_pin_recorded` fails on this branch and on `development` alike; its other nodes pass.

## Not covered by this record

- Tenant of `record_context_candidate_collected`, `record_context_candidate_dropped`, `record_context_validation_failed` and `record_context_assembly` events after `6003cb0db`: closed by the new `tests/unit/runtime/events/test_context_recording_tenant.py` (see the tenant result in the test list). Note on the assembled event: `CONTEXT_ASSEMBLED` takes its tenant from `metadata["tenant_id"]` only (no active-tenant fallback, unchanged by `6003cb0db`); both production callers in `context_manager.py` pass `task.tenant_id` there. The test pins that contract.
- Every test cited in the per-commit table was executed locally, one file at a time, on the PR branch (base `2f933e8f7`, plus this PR's test and comment edits; no product code differs; H1 text above): see the list of results above.
- The H1 sentinel (26 `events/` paths) stays red until the follow-up PR described in "H1 sentinel: unchanged and red"; it is not claimed green.
- `test_ee_final_enterprise_execution_engine_certification.py::test_ee_final_enterprise_no_execution_core_drift_since_revalidation` (pin `REVALIDATION_COMMIT` `1b130296b`, 2026-09-17) is not an NPSC-5F sentinel and is not advanced here: `git diff 1b130296b..HEAD -- intergrax/runtime/execution` lists 154 files from 154 commits (governance identity, deadline and cancellation authority, durable continuation, tenant isolation, provider invocation, and more), not one adapter file. Re-certifying the execution engine over that range is an enterprise certification decision for a human.

## Follow-up 2026-12-13 (AFS-W2-08-P44): H1 pin

`NPSC5F_R3_H1_QUALIFIED_BASELINE_SHA` and `NPSC5F_R3_H1_QUALIFICATION_RECORD_SHA`, and the hard pin in `test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py`, now name `815e711aea7036ae20a4b8f3a034123c11c0c4a7`, the merge commit of PR 1727, which carries this record. Coverage check: `git log 62fdceac2122..815e711ae -- intergrax/runtime/events/` lists 42 commits; each appears in the per-commit table above with an `h1` row, and none is newer than `9a33246a3` (no `events/` change in the later window). The r1, r2 and r3 collectors report empty drift from the new baseline. The H1 sentinel is green from this follow-up on.
