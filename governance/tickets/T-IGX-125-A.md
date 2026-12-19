# T-IGX-125-A — Qualify the built-in SQLite memory providers for STRICT admission (ENT-A-PRD-01)

## Scope

Produce live, platform-owned qualification and durability evidence for `sqlite.user_profile`, `sqlite.session_storage` and `sqlite.organization_profile`, and feed it to the application production gate so `ENT-A-PRD-01` passes without relaxing STRICT/PRODUCT memory admission. Canonical plan: [`plans/PLAN_T-IGX-125-A.md`](plans/PLAN_T-IGX-125-A.md).

Write set:

- `intergrax/applications/_shared/environment_wiring.py`
- `intergrax/applications/_shared/memory_builtin_qualification.py`
- `intergrax/applications/_shared/package_wiring.py`
- `intergrax/applications/_shared/strict_product_manifest_ci_gates.py`
- `intergrax/applications/contracts/environment_profile/presets.py`
- `intergrax/memory/provider_qualification/durable_user_profile.py`
- `scripts/gates/check_application_production_gates.py`
- `scripts/maintenance/check_application_package.py`
- `tests/unit/applications/test_eqo_reference_host_policy_fragments.py`
- `tests/unit/applications/test_igx125_builtin_sqlite_memory_qualification.py`
- `tests/unit/applications/test_mem_audit5a_r3_durability_evidence_admission.py`
- `tests/unit/memory/durable_provider_qualification_harness.py`
- `tests/unit/memory/test_mem_ent13c_durable_provider_qualification.py`
- `governance/tickets/T-IGX-125-A.md`
- `governance/tickets/plans/PLAN_T-IGX-125-A.md`

## Plan digest

Plan digest: 8c485f51f8af54a083f72c07545a3d13458c4a6237f0fb7e88752eb3b77eb24a

Plan: governance/tickets/plans/PLAN_T-IGX-125-A.md

## Test contract

- Targeted unit tests listed in the plan (69 passed locally).
- `uv run python scripts/gates/check_application_production_gates.py`: `application production gates: OK`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Relaxing STRICT admission; non-SQLite providers; CI workflows; `pyproject.toml`, `uv.lock`.

## Approved

Approved: Operator in chat, 2026-12-04 (follow-up memory-qualification ticket named as the T-IGX-124-A residual; standing full-autonomy instruction).

## Lifecycle state

plan_approved
