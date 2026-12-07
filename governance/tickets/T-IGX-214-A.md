# T-IGX-214-A | ARCH-FREEZE: strict supply admission, EBH-5 touchpoint, typing ratchet

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- T-AF2-RW-SUPPLY-STRICT: the shared strict launcher refuses a lab package-trust composition; the production
  lifecycle launcher refuses activation without composed trust admission; the production opener composes the
  capability runtime from `application_composition` (also when a composition builder is given) over the durable
  stores.
- D15 (OD-EBH5-04): register `sqlite_execution_metrics_store.py` as a FIXED_SUBSTRATE SQLite touchpoint.
- D2: type six `object` annotations in frozen contracts, so the count is 352 again. The baseline JSON is unchanged.

## Test contract

- `uv run pytest tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py tests/unit/applications/test_rw_supply_trust_hook_before_persist.py tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py tests/unit/architecture/test_rw_gates_not_composed_raises.py`
- `uv run pytest tests/qualification/prod_q tests/qualification/ebh_5`
- `uv run python scripts/maintenance/check_frozen_contract_typ_ratchet.py`

## Write set

- `applications/governed_contractor_application/host/single_node_profile_v1_strict_startup.py`
- `governance/tickets/T-IGX-214-A.md`
- `intergrax/applications/_shared/deploy_activate_pipeline.py`
- `intergrax/applications/_shared/production_lifecycle.py`
- `intergrax/applications/_shared/production_process_composition.py`
- `intergrax/applications/_shared/production_process_lifecycle.py`
- `intergrax/applications/_shared/strict_production_serving_launcher.py`
- `intergrax/contracts/decision_requirement_policy.py`
- `intergrax/contracts/evaluation_contracts.py`
- `intergrax/contracts/predictive_analyzer_quality.py`
- `intergrax/contracts/preventive/actions/safety.py`
- `intergrax/contracts/self_healing/safety.py`
- `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py`
- `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py`
- `tests/unit/architecture/test_rw_typ_ratchet_new_object_fails.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim2_dim3_artifact_digest_and_serving_attestation.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim7_integrated_adversarial_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim8_cross_tenant_integrated_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim9_integrated_readiness_failure_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_package_b_operator_production_profiles_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_a_cross_tenant_strict.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_integration_gate.py`
- `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py`
- `tests/unit/applications/test_rw_supply_trust_hook_before_persist.py`

## Out of scope

- A shipped GCA command that activates with its own application composition: the shipped command serves
  reconciled ACTIVE state only and now cannot activate.
- Reference (non-production) lifecycle launchers, which keep the pass-through; merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 7d7a00716d5e34f9c42018ba1b08766b2e03a27e
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Reviewed PR: #1056 merged as c222d50fd27e166f683687914dbb2727d59c55e4
