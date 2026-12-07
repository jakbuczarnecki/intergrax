# T-IGX-228-A | ARCH-FREEZE: trust and revocation check on the strict GCA serving path

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- Gap found in review of T-IGX-214-A: the shipped strict path served a reconciled ACTIVE revision without a
  trust or revocation check (EX-D1-02).
- The strict launcher re-checks the ACTIVE revision before its serving unit is reconciled, through the composed
  admin service or else through operator-supplied package trust sources; with neither it refuses.
- The shipped Package B command requires `INTERGRAX_STRICT_PRODUCTION_PACKAGE_TRUST_FILE` (revocation state and
  maximum qualification age).
- Id note: 220 was used by merged PR #1016 and 223 by PR #1079; this package is 228.

## Test contract

- `uv run pytest tests/unit/applications/governed_contractor tests/unit/applications/test_wb_gca_hosted_strict_serving.py tests/unit/applications/test_prod_q_r1_r7_d2_production_process_lifecycle.py tests/unit/agent_distribution tests/qualification/pdc_x/d1_repair`
- `uv run pytest` on the `tests/qualification/prod_q` strict-launcher gates and the strict-launcher unit and architecture tests; failures are compared against the base commit.

## Write set

- `applications/governed_contractor_application/deploy/linux/single-node-production-profile-v1/intergrax-gca-strict-production.env.example`
- `applications/governed_contractor_application/host/package_b_strict_production_serving_command.py`
- `applications/governed_contractor_application/host/single_node_profile_v1_strict_startup.py`
- `applications/governed_contractor_application/host/strict_gca_production_process_composition.py`
- `governance/tickets/T-IGX-228-A.md`
- `intergrax/agent_distribution/admin_service.py`
- `intergrax/agent_distribution/revision_trust_admission.py`
- `intergrax/applications/_shared/production_process_lifecycle.py`
- `intergrax/applications/_shared/strict_production_serving_launcher.py`
- `intergrax/applications/_shared/strict_serving_package_trust.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim14_stale_physical_unit_fail_closed_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim8_cross_tenant_integrated_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_a_cross_tenant_strict.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_integration_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`
- `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py`
- `tests/unit/applications/test_wb_gca_hosted_strict_serving.py`

## Out of scope

- Re-checking revocation while a session is already serving (the check runs at open).
- The Docker local qualification environment example; marking EX-D1-02 closed; merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 0b160236e90042101887cf621392fe311dab8795
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Reviewed PR: #1113 merged as a675710476beb06e3a4066e8a14a88254f346ee4
