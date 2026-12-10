# ECS-S1-04 Launcher lease lifecycle - evidence record (G-EVD)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-04)
- Requirement: R04 (4/4 lifecycle contracts with valid OTLP configuration; production refusal of a missing endpoint stays)
- Revision under test: a3ca484201a870039925a07d756c21c3fc34400a (development, clean worktree)
- Prior pass: EC-04 recorded at 73591e5d2 (ancestor of the revision under test)

## Diff since 73591e5d2

`git diff --name-only 73591e5d2 HEAD -- <launcher/serving files>` lists four changed product files:

- applications/governed_contractor_application/host/factory.py
- applications/governed_contractor_application/host/strict_production_serving.py
- intergrax/applications/_shared/production_execution_continuation_store.py
- intergrax/applications/_shared/production_process_lifecycle.py

The lifecycle test file changed by two lines (an import and `**strict_post_run_governance_settings_fields(tmp_path)` in the settings builder).

Result: the launcher/serving code and the lifecycle test are NOT unchanged. Reuse of the 73591e5d2 pass is not claimed. The contract tests were run fresh on the revision above.

## Command and exit code

```
uv run pytest -v --junitxml=.tmp/session/s1-04/junit.xml \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py \
  tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py \
  tests/unit/applications/test_fc2_otlp_composition_fail_closed.py
```

Exit code 0, 15 passed, 0 failed (one StarletteDeprecationWarning). One pytest run, no xdist, after `igx_goal test-claim` (answer: run); recorded with `test-record`.
The lifecycle tests configure a valid OTLP endpoint (`otlp_export_endpoint`, qualification transport).

## Element to test map

| Acceptance element | Test (file::name) |
|---|---|
| Lease released on failed startup | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_launcher_owned_startup_failure_releases_writer_lease |
| Lease released on failed attachment | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_launcher_owned_lifespan_attachment_failure_releases_writer_lease |
| Original and cleanup errors both preserved | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_launcher_owned_startup_failure_cleanup_failure_preserves_both_errors |
| Composition-owned store not closed by the launcher | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_factory_shutdown_does_not_close_composition_owned_store |
| Shutdown and reopen succeed | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_launcher_owned_normal_startup_serve_and_shutdown_releases_writer_lease |
| Strict non-durable setup fails | test_prod_q_r1_r6_strict_gca_lifecycle.py::test_strict_continuation_fail_closed_non_durable_unchanged |
| Missing OTLP endpoint refused in production | test_ec_v3_w02_otlp_fail_closed.py::test_product_otlp_without_endpoint_refuses_qualification_fallback; test_fc2_otlp_composition_fail_closed.py::test_product_otlp_without_endpoint_raises_configuration_error (strict-lab variants also pass) |

Every element maps to an existing passing test; no test was added. No product defect appeared; no product code was changed.
