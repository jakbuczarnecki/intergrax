# PLAN T-IGX-125-A — Qualify the built-in SQLite memory providers for STRICT admission

## 0. Basis

- Residual of T-IGX-124-A: `ENT-A-PRD-01` (`scripts/gates/check_application_production_gates.py`) stays red because STRICT/PRODUCT memory admission rejects `sqlite.user_profile` with `qualification_evidence_missing` for dispute_sim, legal, local_workspace and research.
- Admission must not be relaxed. The gate needs platform-owned, live qualification and durability evidence for the built-in durable SQLite stores.

## 1. Change

- Move the durable UserProfile qualification harness from `tests/unit/memory/` to `intergrax/memory/provider_qualification/durable_user_profile.py`; keep a test-facing re-export at the old path.
- New `intergrax/applications/_shared/memory_builtin_qualification.py`: `qualify_builtin_sqlite_memory_providers()` runs the canonical UserProfile suite plus restart-reopen proofs for `sqlite.user_profile`, `sqlite.session_storage` and `sqlite.organization_profile`, and returns an admission evidence context. Failed proofs yield NOT_DURABLE / unqualified evidence, so admission still fails closed.
- `wire_application_environment()` accepts an optional `memory_admission_evidence` context and passes its registries to memory wiring and the user-profile manager.
- `package_wiring.package_gate_memory_admission_evidence()` qualifies once per gate process in an owned temp root; the production gate, the package check and the strict manifest CI gate pass it to wiring.
- `presets.py`: products with the `legal` skill bundle merge the legal reference policy fragment, which STRICT wiring requires.
- Test fixes: the org-fail test enables org memory; the r3 durability test registers DURABLE session/org evidence; the ent13c test reads the harness from its new module.

## 2. Write set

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

## 3. Test contract

- `uv run pytest tests/unit/applications/test_igx125_builtin_sqlite_memory_qualification.py tests/unit/applications/test_mem_audit5a_r3_durability_evidence_admission.py tests/unit/memory/test_mem_ent13c_guards.py tests/unit/memory/test_mem_ent13c_durable_provider_qualification.py tests/unit/applications/test_mem_final_audit_5b_sqlite_production_restart_e2e.py tests/unit/applications/test_eqo_reference_host_policy_fragments.py tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py`.
- `uv run python scripts/gates/check_application_production_gates.py` prints `application production gates: OK`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Relaxing STRICT admission; non-SQLite providers; CI workflows; `pyproject.toml`, `uv.lock`.
