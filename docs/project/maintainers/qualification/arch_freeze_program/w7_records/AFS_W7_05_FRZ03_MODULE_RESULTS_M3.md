# AFS-W7-05 FRZ-03: results of the 21 freeze-selection modules without an M3 record (AFS-W7-05-P435)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

This is a run record by a certifier and recorder. It rules on no row and changes no row status. A run at a commit with the same non-docs content as M3 is evidence about that content; it is not run `52758776104`.

`AFP` = `docs/project/maintainers/qualification/arch_freeze_program/`. `M3` = `af686cd497310f2133eae49caac86428a2a77546`. `E` = `AFP/w7_records/AFS_W7_05_FRZ03_evidence/`. Module and node lists: [second-ruling evidence](AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md), section B1.

## Identity and environment

- Tested commit of every run: `325a485923b23a03248814688f8de76d305e18b7` (`development` at fetch time), branch `afs-w7-05-frz03-module-results-m3`.
- `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` was empty before the runs. Differences under `docs/` are not empty; a test that reads documents reads the HEAD version.
- Working tree during the runs: the only changes were the new XML files under `E` and the two findings rows of this package in `AFP/ARCH_FREEZE_DEFERRED_FINDINGS.md`, added while group 1 ran.
- Local Windows 11, no Docker, no xdist, one pytest at a time, 2026-12-30. No workflow dispatch. Each module ran once; no rerun, no change to code, tests or fixtures.
- Command: `P <paths> F`, run through `scripts/hooks/igx_bounded.py`. `P` is the prefix of the [second-ruling evidence](AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md) (section "Identity and environment"); `F` = `-q -p no:randomly --tb=short -rfsE --junitxml=E/<name>.xml`. Paths of a group are its modules in the table below.
- `igx_goal test-claim` / `test-record` were not used: the brief names no goal id.

## Invocations

| Group | XML under `E` | Free RAM before | Exit | Tests | Failed | Errors | Skipped | Duration (JUnit) | sha256 of the committed blob |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | `g1_architecture.xml` | 24.43 GB | 0 | 111 | 0 | 0 | 0 | 362.85 s | `a345c3a5151269764cdb238dbbe634fd8680f100780fd5210a7d7e20ddef4ad4` |
| G2 | `g2_governance_tools.xml` | 12.04 GB | 0 | 90 | 0 | 0 | 0 | 26.21 s | `48f09baafba399534a94aff3eae4955ce6eb10a8c25cddbf85e310870631fcf5` |
| G3 | `g3_qualification.xml` | 21.06 GB | 0 | 167 | 0 | 0 | 0 | 331.48 s | `bbc1a95d0c44ef7677eb30638617af76d177409b18d6d2d378c551a73b3989fd` |

Line-ending conversion by Git can change the bytes of a checked-out copy.

## Modules (21)

Total: 368 tests, 368 passed, 0 failed, 0 errors, 0 skipped. Duration per module is the sum of its JUnit test-case times.

| # (B1) | Module | Group | Mandatory nodes | Tests | Passed | Failed | Errors | Skipped | Duration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py` | G1 | 0 | 20 | 20 | 0 | 0 | 0 | 230.91 s |
| 3 | `tests/unit/architecture/test_ebh_2i_final_rescan_gate.py` | G1 | 0 | 12 | 12 | 0 | 0 | 0 | 7.33 s |
| 4 | `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py` | G1 | 0 | 15 | 15 | 0 | 0 | 0 | 57.71 s |
| 6 | `tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py` | G1 | 0 | 9 | 9 | 0 | 0 | 0 | 0.12 s |
| 7 | `tests/unit/runtime/architecture/test_ue_9br1_runtime_event_legacy_retirement_gate.py` | G1 | 0 | 8 | 8 | 0 | 0 | 0 | 11.84 s |
| 8 | `tests/unit/runtime/events/test_evidence_persistence_boundary.py` | G1 | 0 | 23 | 23 | 0 | 0 | 0 | 2.91 s |
| 9 | `tests/unit/runtime/architecture/test_ebh_2f_r2_integration_plugin_contract_typing_gate.py` | G1 | 0 | 24 | 24 | 0 | 0 | 0 | 35.87 s |
| 13 | `tests/unit/runtime/governance/test_gr2_execution_admission_governance.py` | G2 | 1 | 5 | 5 | 0 | 0 | 0 | 0.91 s |
| 14 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py` | G2 | 2 | 15 | 15 | 0 | 0 | 0 | 0.05 s |
| 15 | `tests/unit/runtime/governance/test_gr3_canonical_inner_enforcement.py` | G2 | 1 | 10 | 10 | 0 | 0 | 0 | 0.02 s |
| 17 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py` | G2 | 3 | 8 | 8 | 0 | 0 | 0 | 0.01 s |
| 18 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py` | G3 | 3 | 58 | 58 | 0 | 0 | 0 | 3.27 s |
| 19 | `tests/qualification/tenant_x/test_tenant_x_r2_fast.py` | G3 | 1 | 11 | 11 | 0 | 0 | 0 | 0.29 s |
| 20 | `tests/qualification/tenant_x/test_tenant_x_r4_fast.py` | G3 | 1 | 14 | 14 | 0 | 0 | 0 | 47.24 s |
| 22 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py` | G2 | 2 | 30 | 30 | 0 | 0 | 0 | 0.06 s |
| 23 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py` | G2 | 2 | 22 | 22 | 0 | 0 | 0 | 0.06 s |
| 25 | `tests/qualification/tenant_x/test_tenant_x_final_fast.py` | G3 | 1 | 6 | 6 | 0 | 0 | 0 | 11.90 s |
| 26 | `tests/qualification/tenant_x/test_tenant_x_final_current_head.py` | G3 | 1 | 1 | 1 | 0 | 0 | 0 | 3.61 s |
| 27 | `tests/qualification/harness_01/test_harness_01_gates.py` | G3 | 0 | 41 | 41 | 0 | 0 | 0 | 158.06 s |
| 32 | `tests/qualification/trace_x/test_trace_x_p1_identity_causality.py` | G3 | 1 | 32 | 32 | 0 | 0 | 0 | 47.53 s |
| 33 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py` | G3 | 2 | 4 | 4 | 0 | 0 | 0 | 0.06 s |

## Mandatory nodes (21)

| # (B1) | Node | Outcome |
| --- | --- | --- |
| 4 | `tests/unit/runtime/governance/test_gr2_execution_admission_governance.py::test_gr2_pluggable_policy_port_allow_vs_deny_without_consumer_change` | passed |
| 5 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py::test_policy_allow_cannot_override_authority_deny` | passed |
| 6 | `tests/unit/runtime/governance/test_multi_agent_coordination_collaborative_authority.py::test_deny_has_zero_downstream_effects_with_collaborative_workspace` | passed |
| 8 | `tests/unit/runtime/governance/test_gr3_canonical_inner_enforcement.py::test_deny_and_require_human_execute_zero_effects` | passed |
| 10 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_resolve_rejects_blank_tenant_before_catalog_request[]` | passed |
| 11 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_qualified_material_request_rejects_blank_tenant_at_contract` | passed |
| 12 | `tests/unit/tools/test_qualified_tool_invocation_resolver.py::test_resolve_rejects_non_basemodel_material_before_catalog_request` | passed |
| 13 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_a02_authorization_deny_zero_downstream` | passed |
| 14 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_t04_strategy_output_tenant_widening_rejected` | passed |
| 15 | `tests/qualification/existing_capability_configuration/test_configuration_realization_certification.py::test_cert_p03_strategy_output_provider_mismatch_rejected` | passed |
| 16 | `tests/qualification/tenant_x/test_tenant_x_r2_fast.py::test_tx_r2_q05_adversarial_cross_tenant_credential_broker` | passed |
| 17 | `tests/qualification/tenant_x/test_tenant_x_r4_fast.py::test_tx_r4_q07_adversarial_background_identity` | passed |
| 19 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py::test_cpma_2_non_user_approver_rejected` | passed |
| 20 | `tests/unit/runtime/governance/test_control_plane_mutation_approval.py::test_cpma_4_wrong_tenant_approver_rejected` | passed |
| 21 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py::test_cp2_deny_preserved` | passed |
| 22 | `tests/unit/runtime/governance/test_control_plane_mutation_authorization.py::test_cp4_missing_principal_fail_closed` | passed |
| 25 | `tests/qualification/tenant_x/test_tenant_x_final_fast.py::test_tx_final_q03_adversarial_matrix_f1_f10_closed_world` | passed |
| 26 | `tests/qualification/tenant_x/test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` | passed |
| 34 | `tests/qualification/trace_x/test_trace_x_p1_identity_causality.py::test_txp1_q05_tenant_equality_enforced_on_causal_fact` | passed |
| 35 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py::test_txp4r1_q06_sequential_tenant_isolation` | passed |
| 36 | `tests/qualification/trace_x/test_trace_x_p4_r1_recorder_tenant.py::test_txp4r1_ten_l4_stale_tenant_cleared_without_recorder` | passed |
