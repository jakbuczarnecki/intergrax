# ECS-S1-13 Authenticated strict GCA execution - evidence record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-13)
- Requirement: R08
- Base revision: da692d36ed924db9e38d56e30ba128d3d5282805 (development) plus this package; the revision and tree under test are the head of the pull request that adds this file.
- Platform: Windows, Python 3.12, `uv run pytest`, no xdist, no Docker.

## Serving entry point

`create_governed_contractor_strict_production_asgi_app`
(applications/governed_contractor_application/host/strict_production_serving.py) over a session from
`open_strict_production_serving_session`, driven in process through the ASGI lifespan (Starlette `TestClient`).
The product's default decision requirement policy is composed. The A4-040 serving command (`uvicorn.run`) is
owned by ARCH-FREEZE and was not exercised.

## Fakes at external ports (disclosed)

- External work provider: `DeterministicExternalWorkFake`.
- LLM: host LLM stub.
- OTLP export: qualification transport, exporter `export` returns success (no collector exists).
- Collaborative work repositories: seeded in-memory.
- Qualification manifest and environment patches; test API keys from the existing fixtures. No secrets.

## Product finding and correction

The post-run run record carried no policy bundle identity: `metadata` held only `configured_thresholds`.
`PostRunGovernanceBinding` now adds `policy_bundle_id`, `policy_bundle_version` and `policy_bundle_digest`,
read from the bundle-bound governance service that issues the verdict. The tenant is the record store key
and is not duplicated.

Red before the correction (new test, unchanged product code): exit code 1, 3 failed (the three smoke
cases, only on the missing bundle identity), 1 passed.

## Clause-to-test map

Short name `S1-13` = tests/qualification/enterprise_campaign/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py.

| Acceptance clause | Test |
|---|---|
| Health returns 200 | S1-13::test_authenticated_strict_smoke[1..3] |
| Agent listing contains the GCA agent and `external_contractor.adapt` | S1-13::test_authenticated_strict_smoke[1..3] |
| Smoke 3/3, completed authenticated `external_contractor.adapt` with a provider call | S1-13::test_authenticated_strict_smoke[1..3] (own host per case; `/run` response `state == "completed"`, `create_response_body` assertion) |
| STRICT posture witness | S1-13::test_authenticated_strict_smoke[1..3] (`execution_mode` STRICT and `wiring_fails_closed`) |
| Real bundle id and tenant in the run record | S1-13::test_authenticated_strict_smoke[1..3]; foreign tenant read refused |
| Post-run verdict | S1-13::test_authenticated_strict_smoke[1..3] (the host's own `evaluate` result, not BLOCK) |
| Admission (ECS-S1-03) | S1-13::test_authenticated_strict_smoke[1..3] (one in flight at the provider call, zero after) |
| Lease lifecycle (ECS-S1-04) | S1-13::test_authenticated_strict_smoke[1..3] (second writer refused while serving, reopen after shutdown); test_prod_q_r1_r6_strict_gca_lifecycle.py |
| Authorization | S1-13::test_authenticated_strict_smoke[1..3] (principal and tenant of the stored execution result) |
| Unauthenticated and wrong-tenant refused (401, 403, 400), no provider call, no run record | S1-13::test_unauthenticated_and_wrong_tenant_requests_are_refused |
| Injection regressions | test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py; test_strict_host_dependency_injection_identity.py; test_fc1_harness_strict_persistence_wiring.py |
| Strict launcher regressions | test_prod_q_r1_r7_d4_strict_production_gca_launcher.py; test_prod_q_r1_r5_strict_gca_startup.py; test_prod_q_r1_r6_strict_gca_lifecycle.py |

## Commands and results

Red (new test, unchanged product code):

```
uv run pytest tests/qualification/enterprise_campaign/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py -q
```

Exit code 1, 3 failed, 1 passed.

Green, run on revision 4deb64a5c6ed8c0f59b9dcb7d53250b257bdd0dc (tree 6355a184454777a4d8cedb22f3777ea0a063e4c8),
which includes origin/development. The commit that records these results changes this file only.
155 passed, 0 failed in total.

Injection regressions: exit code 0, 34 passed.

```
uv run pytest -q \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py \
  tests/unit/agents/external_contractor_adapter/test_strict_host_dependency_injection_identity.py \
  tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py
```

Strict launcher regressions: exit code 0, 35 passed.

```
uv run pytest -q \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r5_strict_gca_startup.py \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py
```

Acceptance and post-run governance files: exit code 0, 86 passed.

```
uv run pytest -q \
  tests/qualification/enterprise_campaign/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py \
  tests/qualification/enterprise_campaign/s1_12/test_ecs_s1_12_gca_host_governance_composition.py \
  tests/qualification/enterprise_campaign/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py \
  tests/qualification/prod_q/test_prod_q_ec05_strict_identity_agreement.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_uaep_path.py \
  tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py \
  tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py \
  tests/unit/runtime/governance/test_post_run_governance_binding.py \
  applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py
```

## Product files touched

- intergrax/runtime/governance/post_run_governance_binding.py
