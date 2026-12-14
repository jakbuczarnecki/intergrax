# ECS-S5-12 - EQO-W2-11 verification (T-IGX-051-B)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-12). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change; failing tests are recorded as defects and not fixed.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-11): "Parts C-I merged; F-5 residue tracked".

## Product change location

All commits are ancestors of `origin/development` (exit 0). Landing: PR 676 (`37fd3e984`); amendment A1 (FRZ-SEC-06 OP-B, G-05) via `2bdda0194`.

| Part | Commit |
|---|---|
| Ticket and plan | `d18f3b141` |
| C: trust admission before the revision is persisted | `2cab58fc1` |
| D: installed-file digest check, defense-plugin provenance flag | `2cd836a0c` |
| E: hash-chained security audit trail | `459dfebc7` |
| F: RW-SUPPLY fail-open set | `24392fb31` |
| G: strict-config validator refuses weak settings | `d630edb5a` |
| H: static secret-literal gate, sandbox isolation gate | `d360e3290` |
| I: AUDIT_EVIDENCE producer, retention composition gate | `7fcfe5dbf` |
| A1 (G-05): provenance for STRICT application roots | `14fdf861f`, `51e31f587`, `d236a299e`, `2bdda0194` |
| Fail-closed audit chain reads | `67199b2e0`, `b4f0c4e33`, `2e04bf4c5`, `594117cba` |

F-5 residue tracking: Parts A/B of the supply work landed separately as T-IGX-051-N (`fb5b472e6`, `48d8c3117`, `1a500bb09`); strict-root residuals WL-K1-C-03..04 are named in `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_W2_TRAIN_VERIFICATION.md` (section 2, open batches W2-11/12). This record tracks them; it does not close them.

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest <12 files below> -q` |
| Exit | 1 |
| Counts | 98 passed, 8 failed, 0 skipped (73.5 s) |

Files: `tests/unit/applications/` `test_plugin_qualification_authority_wiring.py`, `test_rw_supply_strict_validator_refuses_weak.py`, `test_rw_supply_trust_hook_before_persist.py`, `test_security_plugin_adoption_wiring.py`, `test_tool_skill_bootstrap_evidence.py`; `tests/unit/core/plugins/test_rw_supply_installed_file_digest.py`; `tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py`; `tests/unit/runtime/security/` `test_rw_supply_audit_trail_tamper_evidence.py`, `test_rw_supply_defense_plugin_provenance_required.py`, `test_rw_supply_fail_open_set.py`; `tests/unit/scripts/test_rw_supply_static_secret_gate.py`; `tests/qualification/pdc_x/d6_repair/test_d6_f01_audit_trail_validating_port.py`.

All Part C-I tests (trust hook, digest, audit trail, fail-open set, strict validator, secret gate, retention, provenance) pass. The 8 failures are in host-wiring tests:

| Test | Error |
|---|---|
| `test_plugin_qualification_authority_wiring.py::test_environment_wiring_threads_qualification_bundle_to_policy_runtime` | `EmbeddingProviderConfigurationError: embedding provider binding is required for RAG in STRICT or PRODUCT posture` |
| `test_security_plugin_adoption_wiring.py::test_strict_wire_application_environment_allows_valid_security_plugin` | same |
| `test_security_plugin_adoption_wiring.py::test_wire_application_environment_discovery_disabled_security_evidence_empty` | same |
| `test_security_plugin_adoption_wiring.py::test_strict_wire_application_environment_fails_on_failed_memory_plugin_load` | same |
| `test_tool_skill_bootstrap_evidence.py::test_strict_wire_application_environment_fails_on_tool_load_failure` | same |
| `test_tool_skill_bootstrap_evidence.py::test_strict_wire_application_environment_fails_on_skill_load_failure` | same |
| `test_tool_skill_bootstrap_evidence.py::test_rejected_invalid_skill_target_not_registered` | `SkillResolutionError: Unknown skill_id: stage10.skill.invalid.would-be` |
| `test_tool_skill_bootstrap_evidence.py::test_rejected_skill_plugin_remains_non_active` | `SkillResolutionError: Unknown skill_id: stage10.skill.collision.beta` |

## Dispositions

- Routed findings: none (`-`).
- Defect D-1 (recorded, not fixed): six host-wiring tests fail on a RAG embedding-binding guard, a change outside T-IGX-051-B. Not reachable from this ticket's diff; to be reported to the owner of the embedding binding guard.
- Defect D-2 (recorded, not fixed): two skill-resolution failures in `test_tool_skill_bootstrap_evidence.py`; cause not established here (not verified whether it is order dependent).
- F-5 strict-root residue: tracked, open (see above).

## Result

Located and Part C-I tests pass; the acceptance "a test exercising it passes" is met by the 98 passing tests. The 8 failing wiring tests are recorded as pre-existing defects D-1, D-2 and are not claimed green.

## Correction (2026-12-10)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, ECS-S5-12. Revision re-checked: `origin/development` @ `aac3246c6`. No product change; test-only record.

Root cause. The guard `EmbeddingProviderConfigurationError: embedding provider binding is required for RAG in STRICT or PRODUCT posture` (`intergrax/applications/_shared/environment_wiring.py`) was introduced by FC-3 Part A (`1ac145981`, `66664e2bf`, 2026-11-21) and is correct fail-closed behaviour; it was not weakened. Both defects were stale test fixtures, not product defects, and were already corrected by `e0707da88` (AFS-W3-04, PR #1477; record `docs/project/maintainers/qualification/AFS_W3_04_STRICT_WIRING_RECORD.md`), which landed after the revision `0dbba5ac5` this record was measured on.

- D-1 (6 tests): the STRICT fixtures enabled RAG without an embedding binding (and without tenant and sandbox root). `_strict_env` now disables RAG, websearch and tenant-scoped memory, and the two full-wiring tests pass `tenant_id` and `INTERGRAX_SANDBOX_ROOT`. No assertion changed.
- D-2 (2 tests): not order dependent. The tests enabled skill ids that no plugin registers (`stage10.skill.invalid.would-be`, `stage10.skill.collision.beta`); enabling an unknown skill id fails closed with `SkillResolutionError`. They no longer enable the unregistered ids, and a non-vacuous unfiltered-catalog scan keeps the "not registered" assertion.

RED (this record, at `0dbba5ac5`): the 8 tests listed above. GREEN (at `aac3246c6`, one file per run, no `-n`):

| Command | Result |
|---|---|
| `uv run pytest tests/unit/applications/test_plugin_qualification_authority_wiring.py -q` | 7 passed |
| `uv run pytest tests/unit/applications/test_security_plugin_adoption_wiring.py -q` | 11 passed |
| `uv run pytest tests/unit/applications/test_tool_skill_bootstrap_evidence.py -q` | 14 passed |
| `uv run pytest tests/unit/rag/embedding/test_fc3_embedding_selector_fail_closed.py -q` | 6 passed (guard still rejects a missing binding) |

Updated acceptance: the product change is located on an identified revision, tests exercising it pass (98 earlier plus the 8 wiring tests, now green), the routed findings are none, and D-1 and D-2 are closed with fix commit `e0707da88`. F-5 strict-root residue stays tracked, open (unchanged).

## 2026-12-13 - red controls for ECS-S5-05 and ECS-S5-11, A5-002 extras (V5-R5-6; producer evidence)

This section is producer evidence (ECS-S5-42-P5). It is not an independent verdict, changes no disposition or qualification status and grants no `PASS`. Base: `origin/development` @ `088ea0d7a7c6892a67a06d781c5af62dfb494bd6`; each mutation was made on a committed tree, a single line, and restored with `git checkout` (the tree was clean afterwards).

| Item | Test file | Guard broken (one line, temporary) | Green before | Red | Restored |
| --- | --- | --- | --- | --- | --- |
| ECS-S5-05 | `tests/unit/skills/test_skill_execution_pinning_durability_guard.py` | `intergrax/skills/execution_pinning_durability.py`: `if not production_mode:` replaced by `if True:` (the strict-mode durability check never runs) | exit 0, 12 passed | exit 1, 9 failed, 3 passed (`DID NOT RAISE SkillResolutionError`) | exit 0, 12 passed |
| ECS-S5-11 | `tests/unit/applications/test_a4007_caller_import_refusal.py` | `intergrax/applications/_shared/import_allowlist.py`: `if not allowlist.permits(path):` replaced by `if False:` (the allowlist never refuses) | exit 0, 13 passed | exit 1 (run with `-x`: first failure `test_nt_a7c_01_...refuses_unregistered_import_path`, `['zz_synth_t2.agent'] == []`) | exit 0, 13 passed |

Extras run for A5-002 (`tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line -rs`): not repeated with the extras. Here: exit 0, 25 passed, 13 skipped (`google.genai` absent 7, `langchain_core` absent 6), the same as DW3. The 38-passed run with `llm-gemini` and `llm-langchain-ollama` still rests on `ECS-S5-20/V_AUD_INDEPENDENT_VERIFICATION.md` alone. Missing: an environment with the lock-resolved extras `llm-gemini` and `llm-langchain-ollama`; installing them is a new install, which this package may not do. Open for the owner of that environment: the same file once, with those extras.
