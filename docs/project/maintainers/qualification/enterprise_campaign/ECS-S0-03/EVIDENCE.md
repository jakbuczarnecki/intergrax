# ECS-S0-03 - EQOA-A4-007 closure evidence

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S0-03 (gap class G-EVD, evidence V-PROD). ECS-S5-19 will link this record when it records the A4-007 disposition.

## Finding

EQOA-A4-007 (LOW, UNVERIFIED_HYPOTHESIS, matrix status `PARTIALLY_VERIFIED`, ticket T-IGX-051-I, PR 675): loaders that import a module named by serialized or configured data (seams b1, b2, b4, and the roster certification path) must refuse a module outside the registered package prefixes before any `importlib.import_module` call.

## Closure by negative test

New test: `tests/qualification/enterprise_campaign/s0_03/test_ecs_s0_03_a4007_import_guard.py`.

- An AST scanner flags any function in `intergrax/applications/_shared/*.py` that calls `import_module` with a non-literal module name and does not call `require_import_allowed`.
- Seeded violation: an unguarded loader is flagged (`test_scanner_fails_on_seeded_violation`); the guarded variant passes.
- Product: no offender in the shared loaders (`test_product_shared_loaders_guard_every_dynamic_import`).
- One reviewed exemption, pinned so it cannot go stale: `resolve_agent_contract_from_binding` imports `<package>.contract` of a class that `resolve_agent_type_from_binding` has already resolved under the allowlist.
- Behaviour: `load_callable` raises `ImportPathNotAllowedError` outside the allowlist and `ImportAllowlistRequiredError` when fail-closed without one.

Existing negative tests rerun with it: `tests/unit/applications/test_a4007_caller_import_refusal.py`, `test_a4007_certification_import_refusal.py`, `test_a4007_load_agent_class_refusal.py`.

## Scope note

Dynamic imports outside `intergrax/applications/_shared` (for example `intergrax/agents/readiness/scoreboard.py`, `intergrax/runtime/execution/context_engine_resolver.py`) are not A4-007 seams and are not covered by this test. No product code changed.
