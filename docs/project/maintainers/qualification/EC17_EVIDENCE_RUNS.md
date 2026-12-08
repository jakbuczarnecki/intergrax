# EC-17 evidence runs (mandate M-003)

Run date 2026-12-08, Windows 11, Python 3.12, `uv`. Code SHA for every run below:
`aff421fa99794b3dbfb7ef7f690b46252e958bb7` (development `d5cad3978` plus the A4-025 gate).
One pytest process at a time, no xdist. All pytest commands carry `-q --tb=line`.
This record closes no finding; closure stays with the independent reviewer.

Path prefixes: `Q/` = `tests/qualification/`, `S/` = `tests/unit/runtime/security/`.

## A4-025: ambient environment reads in `intergrax/runtime`

`Q/config_x/test_config_x_runtime_ambient_env_gate.py` fails on any unclassified or stale
`os.environ` / `os.getenv` access under `intergrax/runtime` (26 sites, 31 accesses:
FALLBACK, INJECTABLE, AMBIENT, PROOF). No production code changed. `interactions/factory.py`
is FALLBACK: the `surface` argument wins. AMBIENT entries are recorded, not remediated.
Existing CONFIG-X gates are unchanged.

## Evidence runs

| Finding | `uv run pytest` targets | Exit | Counts | Result |
|---------|-------------------------|------|--------|--------|
| A4-025 | `Q/config_x` | 0 | 195 passed | PASS |
| A2-047 | the 15 node ids below | 0 | 15 passed | PASS |
| A2-047 | `Q/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py` | 0 | 1 passed | PASS |
| A7-013 | `Q/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py` `..._p7_l3_invoke_security.py` | 2 | 2 collection errors | not run: `fastmcp` absent |
| A7-013 | same targets, `uv run --extra mcp pytest` | 0 | 41 passed | PASS |
| A2-024 | `Q/prod_q/test_prod_q_p0_current_head.py` `test_prod_q_p0_fast.py` `test_prod_q_p0_integrity.py` | 0 | 49 passed, 2 skipped (POSIX-only, job-object) | PASS on Windows; skips not evidenced |
| A2-024, A7-007 | WB11 command from `eqo_closure/runs/ec17/RESULTS.json` | 1 | 2 failed, 67 passed | FAIL |
| A3-019 | WB12 command from the same file | 0 | 33 passed, 1 skipped (needs `ENT_AUDIT_X_SEMANTIC=1`) | PASS for these targets only |
| A7-007 | `Q/ebh_6/test_ebh_6_hardcoding_register_integrity.py` `Q/ent_audit_x/acceptance/test_ent_a_vbn_core_hardcoding.py` `Q/dup_x/test_dup_x_mechanical_exit_gates.py` | 0 | 20 passed, 1 skipped (needs `ENT_AUDIT_X_SEMANTIC=1`) | gates pass; no new count of the registers was produced |

A3-019 asks for row-level EXE/GOV/CTL/REC/HRN evidence at the current head. WB12 is the
recorded probe; it is not that row-level replay, which remains owed.

The 15 A2-047 node ids (ADR-CTRL-X-001 section 22), all prefixed `test_`:

- `S/test_sec_planes_evol.py`: `encryption_denied_emits_platform_signal`, `defense_blocked_emits_platform_signal`
- `S/test_sec_ent.py`: `security_spine_counters_increment`, `resolve_encryptor_uses_valid_secrets_store`, `resolve_encryptor_fails_closed_on_resolution_error`, `resolve_encryptor_fails_closed_on_conformance_error`, `harness_envelope_encryptor_not_selected_by_resolver`, `defense_middleware_blocks_cross_tenant_scope`
- `S/test_p0_safety_8_retry_redelivery_authorization.py`: `side_effect_timeout_does_not_blind_retry`, `plugin_default_side_effect_retry_safety_is_single_attempt`, `idempotency_key_preserved_across_retry_attempts`, `fresh_sandbox_authorization_blocks_retry_when_unavailable`, `explicit_retry_safe_side_effect_retries_when_authorized`, `default_side_effect_tool_executes_once_despite_retry_policy`
- `S/test_p0_safety_7_sandbox_isolation_fail_closed.py`: `valid_sandbox_reaches_provider`

## A5-015: ENT-AUDIT FULL

**Result: BLOCKED. No certifying PASS and no evidence bundle exists.**

`uv run --extra mcp python scripts/enterprise_audit/run_enterprise_audit.py --mode FULL --output-dir .tmp/proof/ec17/ent --evidence-bundle`

Exit 1. 91 of 91 checks executed, 0 skipped, status `BLOCKED`, coverage label `PARTIAL`; the
bundle step raised `evidence bundle requires coverage_label FULL for FULL, got PARTIAL`.
9 findings: `BASELINE:MANIFEST_DIGEST` (BLOCKER, check manifest digest changed since the
accepted baseline) and 8 failed checks. This run overlapped an earlier start of the same
command (without `--extra mcp`, same exit and error, shared output directory) and a compat
report script, so the 8 failures were rerun separately with
`--mode FULL --non-certifying --check-id <id>`:

| Check | Separate rerun | Cause |
|-------|----------------|-------|
| `ENT-A-DOC-01` | exit 0 (`--extra mcp`) | failure not reproduced; cause not established |
| `ENT-A-PRD-01`, `ENT-A-PRD-02`, `ENT-A-REG-03` | exit 0 with `--extra vector-qdrant` | environment: `qdrant-client` absent |
| `VBN-REACHABILITY` | exit 0 with `--extra dev-ci` | environment: `duckdb` absent |
| `ENT-A-TEN-01` | FAIL | `test_tenant_x_final_current_head.py:16` current-head gate is false |
| `ENT-A-TEN-02`, `TEN-IDENTITY` | FAIL | `test_tenant_x_r1_current_head.py:23` discovered surface list differs from the recorded one |

A non-certifying subset ends `INCOMPLETE` (exit 2) by design and certifies nothing. A5-015
stays open: it needs the tenant failures resolved, an accepted baseline for the current check
manifest, and one FULL run in a fully provisioned environment.

## Negative-test map

Run as one `uv run pytest` over the six files: exit 1, 60 passed, 1 failed, 13 skipped.

| Finding | Negative test | Result |
|---------|---------------|--------|
| A4-042 | `tests/unit/globals/test_global_settings_neutral_defaults.py` | no failure |
| A5-002 | `Q/pdc_x/d3/test_d3_f01_stream_guard.py` | no failure; 13 cases skipped (`google.genai`, `langchain_core` absent), not evidenced |
| A3-027 | `tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py` | no failure |
| A4-020 | `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py` | FAIL |
| A7-021 | `tests/unit/architecture/test_bnd03b_product_manifest_registry_gate.py` | no failure |
| A4-031 | `tests/unit/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py` | no failure; composition level only |

## Red results

None is fixed here: each needs a product or qualification-inventory decision outside this
change, and widening a closed list would weaken the gate.

- `Q/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`:
  9 PDC-touched product modules map to no domain check (first listed:
  `agents/intergrax_assistant/tests/test_intergrax_assistant_agent.py`). PR #1279 changes the
  impact map this test reads; it was not run here against that change.
- `Q/compat_x/test_compat_x_persisted_r2_final_gates.py::test_cx_r2_final_gate_passes_on_current_head`:
  5 unclassified persisted-contract candidates, so closed-world discovery parity is false.
  Accepted-baseline drift is empty.
- `test_rw_bnd05_provider_switch_gate.py::test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list`
  (A4-020): `applications/research_application/host/environment_profile.py` imports a provider
  manifest and is not on the closed list of composition roots. The file was last changed by
  `c285aa398` (M-002 C-04).
- A7-013 first run: environment only (`fastmcp` is in the `mcp` extra); green with the extra.
