# WP-G row verdicts at M3 `ef79ae447d` (families SEC and TEN)

## 1. Header

- Item AFS-W7-05-P287. Package WP-G: SEC (10 rows, AFS-W7-19), TEN (12 rows, AFS-W7-06). Date: 2026-12-26.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- M3 = IMPLEMENTATION_SHA = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (register row OD-AF-78, delegate pin). Documents read at `development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`.
- Auditor: the same independent auditor as in the earlier rounds. I wrote none of the code, tests or documents audited. Earlier WP-G files are cited as context only.
- This file changes no row status.

## 2. Evidence sources and carry-forward

| label | what | SHA it ran at | inputs identical at M3 |
| --- | --- | --- | --- |
| CI | `ci full` run 51918289595, all shards success; selects `tests/unit`, marker `gate and not no_ci`; no JUnit kept | `b7606d2721b5095e81065c438832e1b0c5aab532` | `git diff --stat b7606d2721 ef79ae447d -- . ':!docs'` = one file, `tests/qualification/ebh_7/_constants.py`; no file under `tests/unit` imports it, so the difference is behaviour-neutral for these rows |
| R1 | own run, 29 files and `tests/qualification/tenant_x`: 651 passed, 0 skipped (`tenant_x` 238 of them) | tree of `524805e7c0` | `git diff --shortstat ef79ae447d 524805e7c0 -- . ':!docs'` = empty |
| R2 | own run, `tests/unit/applications/test_afs_w7_10_lab_run_tenant.py`: 13 passed, 0 skipped | same | same |
| R3 | own run, 16 FRZ-SEC-06 files: 201 passed, 0 skipped | same | same |
| R4 | own run, `tests/unit/runtime/vendor_knowledge/test_contribution_catalog.py`: 12 passed | same | same |

How CI is read: a node counts from CI only if it is collected at M3 under `gate and not no_ci` below `tests/unit` (checked with `--collect-only`). The job log does not name passed nodes. Nodes outside that selection were run in R1 to R4. R2 exists because one file holds an `importorskip` that CI may take.

Run form: `uv run --extra dev-ci --extra dev-unit-cert pytest <files> -q -rs -p no:randomly --junitxml=<file>`, Windows, one process at a time. JUnit sha256 (files not published): R1 `7a99933c610504f33d2b2a7c2e00f78ad430eab651ebee0cadf5105ea71895f2`, R2 `75a9a7a83a32fc77a3719eb643386382f0086af3c0b176c57fa25ccb9715415d`, R3 `bb6cd53d519819e01080f0f2a5360a016385386adf0b16424f284ea1b737e2e3`, R4 `1e71b956e016e06a4f717ed26df470dcf5eea19405302d102393e9b8807fb9b8`.

Static TENANT-X classification to M3 (not a test run): `build_delta_scoped_evidence(head_sha=ef79ae447d...)` with `classify_delta_paths(.., tenant_x_inventory())`: 2107 changed production paths, 944 with tenant text; 593 inventoried, 208 non-serving, 140 without a tenant surface, 3 removed; violations none.

Documents: `git diff --stat 9d91c8120c ef79ae447d -- "*SECURITY_ARCHITECTURE*.md" "*AFS_W3_23_SERVING_AND_RETENTION*"` = empty. `OBSERVABILITY.md` changed (15 lines each way); the redaction statement is present at M3 (section "Redaction and external sinks").

File names below are relative to `tests/`; `u/` means `unit/`, `q/` means `qualification/`.

## 3. Verdicts

| FRZ_ID | verdict | class | evidence at M3 | carry-forward | closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-SEC-01 tenant isolation | PASS (A) | - | R1 `u/api/fastapi_core/runs/test_runs_tenant_binding` (the `/runs` repair and its negatives), `u/runtime/qualification/test_ebh_4_b4_tenant_isolation`, `q/tenant_x`; CI `test_caller_metadata_ingress_refusal`, `test_afs_w7_10_shadow_manager_key`, `..orchestration_shadow_tenant`, `..orchestration_sandbox_tenant`, `..session_manager_key`; R1 `applications/legal_application/tests/host/test_legal_runs_tenant_binding` | section 2 | none; live sub-row (B) stays OPEN under PROD-Q (X-1) |
| FRZ-SEC-02 secrets references, late resolution | PASS | - | R1 `q/pdc_x/d6/test_d6_secrets`, `test_d6_signing_fail_closed`, `test_xd06_credential_revocation`, `test_d6_demo_seed_gate` | section 2 | none |
| FRZ-SEC-03 raw secrets do not cross layers | PASS | - | R1 `test_d6_secrets`, `u/tools/providers/test_platform_secret_tools_boundary`, `integration/runtime/test_tool_loop_integration`; limits of OD-AF-42 kept | section 2 | none |
| FRZ-SEC-04 production auth bypass = 0 | PASS (A) | - | R1 `test_fc3_inbound_verifier_fail_closed`, `test_hook_runtime_guard_error_timeout_durable`, `test_serving_defaults_tenant_fail_closed`; CI `u/architecture/test_rw_gates_production_only_bypass`, `test_tenant_residuals_fail_closed` | section 2 | none; live identity provider (B) stays OPEN (X-1) |
| FRZ-SEC-05 sandbox and isolation boundaries | NOT DETERMINABLE | E | Passed: CI `test_p0_safety_7_sandbox_isolation_fail_closed`, `u/runtime/sandbox/test_network_egress_contract` (logical deny-all), `test_afs_w7_05_sandbox_tenant_case_scope`, `test_afs_w7_10_lab_sandbox_tenant`; R1 `test_afs_w7_10_sandbox_run_tenant`. Missing: the AW-7C PHYSQ reference-substrate replay named by the row (checklist, per-row classification table) and OD-AF-41 ruling 7. No run at M3 or at a SHA that differs from M3 only under `docs/`; no workflow for it under `.github/` on `development` (section 6) | the only sandbox product change after `14db7353` removes the re-export `runtime/sandbox/network_egress.py` (same names, canonical `contracts.sandbox_network_egress`); it does not supply the replay | run `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py` once, as root, on a GitHub Ubuntu runner against M3 product and test content (proof branch = M3 plus the workflow file). Provider part: X-2 (OD-AF-18) |
| FRZ-SEC-06 provider and plugin trust | PASS | - | R3: `test_sec_06_entry_point_admission_step`, `test_sec_06_first_party_recognition`, `test_first_party_binding`, `test_plugin_discovery`, `u/runtime/security/test_sec_06_{decision,execution_policy,memory_rag,policy,tool}_entry_point_provenance`, `test_supply_host_helper_entry_point_provenance`, `test_rw_supply_host_strict_security_composition`, `test_rw_plg05_strict_composition_installed_digest`; R4 `test_sec_06_*` (vendor knowledge); R1 `test_rw_supply_defense_plugin_provenance_required`, `test_supply_catalog_entry_point_provenance`, `q/pdc_x/d6` plugin provenance and amendment 1, `q/pdc_x/d1`, `d1_repair`; CI `u/applications/test_sec_06_root_provenance_forwarding`, `test_package_attestation_verification` | section 2 | none. Limits in section 5. Provider part: X-2 (OD-AF-18) |
| FRZ-SEC-07 claim bounded by threat model | PASS | - | `SECURITY_ARCHITECTURE.md` limitations L1 to L5; D1-D8 satellite | documents unchanged since `9d91c812` (command in section 2) | none; this is not a statement that the SEC-05 replay ran |
| FRZ-SEC-08 sensitive data across boundaries explicit | PASS | - | R1 `test_d6_poisoning_default`, `test_d2_context_fidelity`, `test_xd06_provider_boundary`, `test_d6_tool_input_defense_path`, `q/pdc_x/d8/test_d8_governed_port`, `q/harness_01/test_harness_01_w3_r1_typed_contract_gates` | section 2 | none |
| FRZ-SEC-09 retention, deletion, redaction responsibility | PASS (A) | - | R1 `test_d8_retention`, `test_d2_memory_retention`; CI `u/architecture/test_afs_w3_23_serving_classification`; D1-D8 satellite "Retention and deletion"; `OBSERVABILITY.md` redaction. Accepted limitation OD-AF-47 ruling 2 unchanged: `register_memory_retention_sweep_task` has no caller at M3 | section 2 | none; live sub-row (B) stays OPEN (X-1) |
| FRZ-SEC-10 encryption, residency, provider exposure | PASS | - | `SECURITY_ARCHITECTURE_D1_D8.md` section 5 matrix (owners per concern) | document unchanged since `9d91c812` | none |
| FRZ-TEN-01 canonical identity | PASS | - | R1 `q/tenant_x`, `test_ebh_4_b4_tenant_isolation` | section 2 | none |
| FRZ-TEN-02 propagation | PASS | - | R1 `q/tenant_x`, `test_ebh_4_b4_tenant_isolation` | section 2 | none |
| FRZ-TEN-03 child scope is a subset | PASS | - | R1 `q/tenant_x`, `test_ebh_4_b4_tenant_isolation`; CI `test_caller_metadata_ingress_refusal` | section 2 | none |
| FRZ-TEN-04 cross-tenant state, cache, persistence, memory, index blocked | PASS | - | R1 `q/tenant_x`, `test_runs_tenant_binding`, `test_afs_w7_05_receipt_tenant_scope`; R2; CI shadow and sandbox files of FRZ-SEC-01, `test_afs_w7_05_sandbox_tenant_case_scope`, `test_afs_w7_10_lab_sandbox_tenant` | section 2 | none |
| FRZ-TEN-05 provider selection preserves tenant | PASS | - | R1 `q/tenant_x`; CI `test_afs_w7_10_lab_sandbox_tenant` | section 2 | none |
| FRZ-TEN-06 credential references not reusable across tenants | PASS | - | R1 `q/tenant_x`, `test_platform_secret_tools_boundary` | section 2 | none |
| FRZ-TEN-07 evidence and traces preserve tenant | PASS | - | R1 `q/tenant_x`, `test_afs_w7_05_receipt_tenant_scope`, `test_ebh_4_b4_tenant_isolation`; CI "Durable diagnostics deterministic gate" step (includes the tenant diagnostic isolation E2E) | section 2 | none |
| FRZ-TEN-08 checkpoint, retry, replay | PASS | - | R1 `q/tenant_x`; CI `test_afs_w7_05_pause_continuation_scope` | section 2 | none |
| FRZ-TEN-09 legal cross-tenant only typed, authorised, audited | PASS | - | R1 `q/tenant_x` | section 2 | none; denial side verified, as in earlier rounds |
| FRZ-TEN-10 missing tenant is not a default | PASS | - | R1 `test_serving_defaults_tenant_fail_closed`, `test_rw_tenant_mcp_client_asserted_tenant`, `q/tenant_x`; CI `u/architecture/test_nt_ten_10_3_default_tenant_detector`, `test_tenant_residuals_fail_closed` | section 2 | none |
| FRZ-TEN-11 extensions cannot mint or widen tenant | PASS | - | R1 `q/tenant_x`, `test_ebh_4_b4_tenant_isolation`, `test_rw_tenant_mcp_client_asserted_tenant` | section 2 | none |
| FRZ-TEN-12 executable adversarial tests | PASS | - | R1 `q/tenant_x`: 238 passed; static classification to M3 without violation | section 2 | none; see finding 1 |

## 4. Counters

| family | rows | PASS | of which PASS (A) | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SEC | 10 | 9 | 3 | 0 | 0 | 0 | 1 (FRZ-SEC-05, class E) |
| TEN | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| total | 22 | 21 | 3 | 0 | 0 | 0 | 1 |

Excluded parts inside rows, not excluded rows: X-1 (live sub-rows of SEC-01, SEC-04, SEC-09), X-2 (provider part of SEC-05, SEC-06).

AFS-W7-06 needs 12 of 12 TEN rows (N4): met. AFS-W7-19 (SEC): 9 of 10; FRZ-SEC-05 is open.

## 5. Limits

- FRZ-SEC-06, unchanged from the earlier reading and none of them a failure of the row: a host may supply a permissive plugin trust policy explicitly (DF-216; no shipped strict composition does, and the lab package trust composition is refused for non-lab); the exported helpers `load_entry_point_plugins`, `load_plugin_types`, `register_plugins` apply no admission and no platform, application or agent code at M3 calls them outside their own module (DF-187).
- Local runs are Windows only, one run each, on a tree that equals M3 outside `docs/`.
- Live provider, identity provider and multi-instance behaviour were not checked (X-1, X-2).

## 6. Owed by the Operator

- No new decision. The FRZ-SEC-05 replay is already authorised (OD-AF-41 ruling 7, one replay). Only if the runner does not grant the network privileges would a decision be needed (OD-AF-28 R11: the row stays OPEN).

FRZ-SEC-05 replay inventory (read-only, 2026-12-26):

- `development` (`524805e7c0`) holds no workflow that runs the replay.
- GitHub lists `arch-freeze-m3-evidence` from branch runs only. The inspected successful replay jobs are push-triggered pre-freeze trials: run 51265392647 (tested `1183937ce`; 80 tests, 0 failures, 0 errors, 0 skipped, causal proof passed), 51131810385 (`cc007acb7`), 50990194737 and 50984950345 (`026479a83`). The workflow labels them as not M3 evidence.
- None qualifies. For the latest one, `git diff --stat 1183937cef ef79ae447d -- . ':!docs'` reports 853 files. Of the 88 repository modules loaded by importing the replay package, 8 differ (`git diff --name-status` on those files), among them `runtime/sandbox/contracts.py`, `manager.py`, `session.py` and the replay test, backend and firewall.
- A `workflow_dispatch` version (input `qualification_sha`, job `physq-replay`, `ubuntu-24.04`) exists at commit `ab3f6b9b94` of the local branch `afs-w7-05-m3-evidence-wf`, which is on no remote branch. It cannot be dispatched as things stand.
- Owed under OD-AF-41 ruling 7: the ARCH-FREEZE campaign orchestrator publishes that workflow (with its held-path exception HPX-0001) and runs the replay once at `ef79ae447d20f71099aea0a045c25c93f777cbe8`; the Operator merges it if it goes into `development` (OD-AF-45 ruling 2). After it is on the default branch the command is `gh workflow run arch-freeze-m3-evidence.yml --ref development -f qualification_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8`. That workflow also holds jobs other than the replay, which the same dispatch would start.

## 7. Findings for the deferred register

1. `TENANT_X_DELTA_PIN_SHA` in `tests/qualification/tenant_x/_final_production_delta.py` is `ac333eac83a428f0db1f986fe63234cfb826320f`, so the TENANT-X delta gate does not classify the production changes between that pin and M3.
