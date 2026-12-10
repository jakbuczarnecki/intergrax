# AFS W3-01, W3-02, W3-10 red-at-prefix record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-01, AFS-W3-02, AFS-W3-10)

Scope: the red-at-prefix evidence that `docs/project/maintainers/qualification/AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md` named as missing for T-IGX-043-G, T-IGX-043-H and T-IGX-051-D. Every run below was executed in this session; nothing is copied from earlier records. Earlier GA2R measurements (`continuation/RED_FIRST_GA2R_RESULT.json`) are used only to locate fix commits.

## Method

- Fix commits were taken from `arch_freeze_program/RW_PLAN.md` and `git log --grep=<ticket>` on `origin/development`.
- For each fix, a scratch worktree (`D:/Projekty/_wt/intergrax/w3red-p<n>`, detached) was created at the prefix SHA. The prefix is the parent of the fix commit; where the ticket has several fix commits for one mechanism it is the ticket base (named in the row).
- The test file as it is at current head was copied over the prefix tree, and run with `python -m pytest <file>` from the scratch worktree (interpreter `.venv` of the main checkout; the scratch tree is first on `sys.path`, checked with `intergrax.__file__`). Failures were read for their cause: only behavioural assertion failures count as RED.
- GREEN runs were made once, in one process, in the delivery worktree. Its HEAD is `eb232633060000328c00f6ab1450682079e8807d`; `git diff HEAD origin/development -- tests scripts intergrax agents applications` is empty for `origin/development` `b1eac1bef7977975ae23fb06dbd4eee38db40ac9`, so the code under test equals current `origin/development`. The delivery branch adds only the files listed under Fix.
- Scratch worktrees were removed afterwards (`git worktree remove --force`).
- No xdist, no broad runs. The `igx_goal test-claim` step was not used: no goal was open in this session.

Environment note: the main-checkout `.venv` has no `langchain_core`. Failures caused by it are environment-only, are not counted as RED, and are named where they occur.

## W3-01 (T-IGX-043-G)

Fix commit `a40e7291a66f5eb806da8f34d70da43a82cdbbe1` (PR #642). Prefix `e79f17f8ab4a7b64e7cca349c813b2a70037c725`.

| Row | Prefix SHA | RED evidence (prefix) | GREEN evidence (current head) | Verdict |
|---|---|---|---|---|
| NT-BND-04-1 `tests/unit/architecture/test_wa_integrations_shared_leakage.py::test_nt_rw_wa_01_production_modules_do_not_import_integrations_shared` | `e79f17f8a` | `python -m pytest tests/unit/architecture/test_wa_integrations_shared_leakage.py -q`: exit 1, `1 failed in 18.69s`; `assert violations == []` failed with two violations, first `applications/local_workspace_application/host/factory.py:135` ("Left contains 2 more items") | node PASSED in the GREEN run (see GREEN run section) | MET |
| Scan coverage of `scripts/maintenance/check_intergrax_no_applications_imports.py` | `e79f17f8a` (the script is byte-identical there: blob `b0497a29f7f9`) | New test `tests/unit/scripts/test_check_intergrax_no_applications_imports.py` overlaid on the unchanged script: `8 failed, 6 passed`; the 8 failures are the seeded `import applications.x` and `from applications.x import y` in `intergrax/memory`, `intergrax/hosting`, `intergrax/platform/nested` and `intergrax/brand_new_subpackage`, where the old script exits 0 instead of 1 | after the fix: `14 passed in 18.59s`; `python scripts/maintenance/check_intergrax_no_applications_imports.py` exit 0 (`intergrax tier-3 applications import audit: OK`) | MET |

Finding on the scan: the script scanned `agents/` and seven `intergrax/` subpackages (`agents`, `runtime`, `contracts`, `rag`, `tools`, `skills`, `llm_adapters`) of 53 top-level `intergrax/` directories. This was a latent hole, not a live one: an AST walk over all production modules under `intergrax/` (imports and `importlib.import_module` string literals) found zero imports of the top-level `applications` package at current head. A new violation in any other subpackage (for example `memory`, `hosting`, `platform`) would have passed. Fix: the script now also bans `import applications` / `from applications` in every production module under `intergrax/` (fail-closed, new subpackages are covered without being listed). `intergrax.applications` stays allowed outside the seven named roots, since it is the Tier-1 composition package and `intergrax/cli`, `intergrax/harness` and `intergrax/debug` import it by design.

## W3-02 (T-IGX-043-H)

Fix commits: `9d0e7c7283f6bc5fac075de5c34dc0971e38f396` (Tier-2 RuntimeContext construction), `1919cc7ad28e515134b4e9b7978105fe9101a0f9` (queue worker provider boundary), `5c15b55cd0292211cf3e228521c9ff55fbbda4be` (Part A, one host LLM resolver), `923c80addf8e330cf8d9e0a3aa2e370e94a54c2c` (Part D, hosted serving), `c6c428a151b95c889968215c4abbd259a41b6c27` (#1351, legal and research serving).

| Row | Prefix SHA | RED evidence (prefix) | GREEN evidence (current head) | Verdict |
|---|---|---|---|---|
| NT-BND-05-1 `test_rw_bnd05_runtime_context_construction.py::test_scan_flags_a_rogue_agent` | `77774cbd5daa66d599e9ab9ef8d98d5ed70f4f86` (parent of `9d0e7c728`) | `pytest tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py -q`: `1 failed, 2 passed`; four `unauthorized RuntimeContext.build call` sites: `agents/boundary_demo/boundary_demo_agent.py:96`, `agents/external_contractor_adapter/external_contractor_adapter_agent.py:112`, `agents/organization_worker/organization_worker_agent.py:118`, `intergrax/agents/authoring/acp_stub_reflex.py:69` | node PASSED in the GREEN run | MET |
| NT-BND-05-2 `test_rw_bnd05_provider_switch_gate.py::test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list` | `89f0aed35ae7cbc199f981d329daf38cd61c136e` (parent of `1919cc7ad`) | `pytest tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py -q`: `1 failed, 7 passed in 101.66s`; "provider package imports outside the closed list of composition roots: intergrax/applications/_shared/queue_worker_wiring.py". At the ticket base `51aa23c8a` the node PASSED (the closed list was built from that state), so the red exists only at the later prefix | node PASSED in the GREEN run | MET |
| NT-OWN-03-1 `test_nt_ent_iso_red_first_probes.py::test_nt_own_03_one_sanctioned_llm_adapter_composition_owner` | `51aa23c8a30ec793b8df2645d55b97e40b12ccd7` (ticket base, parent of Part B; `5c15b55cd` is two commits later) | `pytest` over five files at that prefix (provider switch gate, own05, ent_iso probes, prd probes, serving bind defaults): `14 failed, 15 passed in 270.62s`; the node is among the 14 failures | node PASSED in the GREEN run | MET |
| NT-OWN-05-1 `test_rw_own05_duplicate_mechanisms.py::test_nt_own_05_1_one_host_llm_resolver` | `51aa23c8a` | same run: node failed (also `test_facade_must_not_construct_adapters`) | node PASSED in the GREEN run | MET |
| NT-PRD-05-1 `test_nt_prd_red_first_probes.py::test_nt_prd_05_entrypoint_uses_hosting_lifecycle_engine` | `e2989979cae333fad7bb827bd9dce3f326177772` (parent of Part D `923c80add`) | `pytest` over `test_nt_prd_red_first_probes.py` and `test_wb_serving_bind_defaults.py`: `AssertionError: NT-PRD-05 missing hosting lifecycle entry: run_governed_contractor_hosted_strict_production_application`. Also red at `51aa23c8a` (same 14-failure run) | node PASSED in the GREEN run | MET |
| NT-PRD-05-2 `test_wb_serving_bind_defaults.py::test_nt_wb_15_lkw_reference_production_has_no_uvicorn_run` | `e2989979c` | same run: `assert not True` over the uvicorn.run census; also red at `51aa23c8a` (14-failure run). Same run also red: `AttributeError: ... has no attribute 'run_local_workspace_hosted_application'`, `assert '0.0.0.0' == '127.0.0.1'` | node PASSED in the GREEN run | MET |
| Follow-on PRD-05 rows `test_nt_prd_05b_legal_research_reference_production_serves_via_hosted_runtime[legal_application,research_application]` and `test_nt_wb_25_uvicorn_run_site_count_record` | `a6de11ff3b7ed52450c1e24f5a6c9e23326d2191` (parent of #1351) | `3 failed, 6 passed in 81.41s`: legal and research entrypoints lack `run_hosted_asgi_application`; the uvicorn census has the extra sites `applications/legal_application/host/main.py` and `applications/research_application/host/main.py` | all PASSED in the GREEN run | MET |
| Ownership check, own command `python scripts/maintenance/check_application_ownership.py` | none (not run at a prefix) | not claimed. The check is a manifest ownership gate; no RED run was made | exit 0, `application ownership gate: OK` | MET for exit 0; RED not applicable and not claimed |
| Dependency ownership check, own command `python scripts/maintenance/check_dependency_ownership.py` | none | not claimed | exit 0, `dependency governance: OK`, 17 core direct dependencies, 133 optional declarations | MET for exit 0; RED not claimed |

The duplicate-owner seed (`test_non_mirror_module_with_adapter_factory_would_fail_gate`, `test_scan_flags_a_rogue_agent`) is covered by the `NT-BND-05-1` and `NT-OWN` rows above and by the earlier verification record.

## W3-10 (T-IGX-051-D)

Fix commit `6af8e015c79fb366e4a635c806329061325c3094` (`feat(llm): T-IGX-051-D runtime resilience, typed provider errors v1, timeout forwarding, served model`). Prefix `db9c9cd9ab1067d9c42a0f270d50d7ad0342b536` (its parent; the negative tests landed in `a27671e78` and were red at base `b9e12130a`).

Command at the prefix: `pytest` over the six `tests/unit/llm_adapters/test_rw_runtime_*.py` files at head plus the vendor-ban test described below, `--continue-on-collection-errors`: `133 failed, 105 passed, 23 skipped in 185.25s`, exit 1. Failures by file: parity 4, refusal matrix 2, served model 12, stream-open breaker 6, timeout enforced 40, typed error contract 65, vendor ban 4. No collection error in those files. Causes seen include `typed provider-error contract v1 (contracts/provider_error.py) is missing` (64), `'NativeOllamaAdapter' object has no attribute 'supports_call_timeout'` (also Bedrock, LangChain Ollama) and `assert None == 'served-model-2026-01-01'`. Three failures are `ModuleNotFoundError: No module named 'langchain_core'` (environment only, not counted).

| Row | Prefix SHA | RED evidence (prefix) | GREEN evidence (current head) | Verdict |
|---|---|---|---|---|
| NT-CTR-01-1 `test_rw_runtime_capability_flag_parity.py::test_streaming_flag_matches_the_stream_messages_method` | `db9c9cd9a` | FAILED `[groq (openai-compatible family)]` | PASSED in the GREEN run | MET |
| NT-CTR-01-2 `...::test_tool_streaming_flag_matches_the_stream_with_tools_method` | `db9c9cd9a` | FAILED `[groq (openai-compatible family)]` and `[native-ollama]` | PASSED in the GREEN run | MET |
| NT-CTR-02-1 and NT-CTR-06-1 `test_rw_runtime_no_vendor_sdk_outside_providers.py` | `db9c9cd9a` | The head file cannot be collected at that prefix (`ModuleNotFoundError: intergrax.llm_adapters.contracts.image_captioning`, a module added later by #1044), and a collection error is not RED. The landing-commit version of the file (`git show a27671e78:<path>`) was run instead: `test_no_module_outside_the_provider_package_imports_the_ollama_sdk` FAILED (4 failed in that file, including the image-loader and vision-bridge tests) | head file: node `test_no_module_outside_the_provider_packages_imports_a_vendor_llm_sdk` PASSED in the GREEN run | MET on the landing-commit version; the head version of the node has no red-at-prefix run |
| NT-RW-RUN-01..07 (typed error contract, refusal matrix, served model, stream-open breaker, timeout, flag parity, vendor ban) | `db9c9cd9a` | counts above | see GREEN run section | MET |
| Contract manifest drift check, own command `python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | none | cannot be red: the check prints `INACTIVE: G2 is NOT SET and no final manifests are published` and exits 0 by design; no RED run was made and none is claimed | exit 0 (INACTIVE) | exit 0 only; RED not claimable until G2 |
| Contract schema versions, own command `python scripts/maintenance/check_contract_schema_versions.py` | none | not run at a prefix; not claimed | exit 0, `Contract schema versions: OK` | exit 0 only |

## GREEN run (current head)

One process, main-checkout `.venv` (no `langchain_core`), in the delivery worktree, over all 15 files named in the rows above (the 14 test files of the rows plus the new script test): `python -m pytest <15 files> -q -rfE`: `5 failed, 288 passed, 23 skipped in 102.84s`, exit 1. The 5 failures are all in `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py` (`langchain-ollama` cells) and all `ModuleNotFoundError: No module named 'langchain_core'`, an environment-only failure. That file was re-run once with the extras the earlier record names: `uv run --extra dev-ci --extra dev-ci-rag pytest tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py -q -rfE` via `igx_bounded` (exit 0): `59 passed, 6 skipped in 32.60s`. No other file had a failure, so every node named in the rows passed (a per-node PASSED list was not printed; the evidence is the absence of FAILED lines in the files). The skips are SDK-optional adapter cells.

## Boundary script acceptance (W3-01)

The five scripts wired in `.github/workflows/boundary-gates.yml`, each run once at the branch head with the workflow command `uv run --frozen python scripts/maintenance/<script>.py`:

| Script | Exit | Output |
|---|---|---|
| `check_intergrax_no_applications_imports.py` | 0 | `intergrax tier-3 applications import audit: OK` |
| `check_agents_no_tier3_imports.py` | 0 | `agents tier-3 import audit: OK` |
| `check_agents_vendor_imports.py` | 0 | `agents/ vendor import audit: OK` |
| `check_agent_registry_bypass.py` | 0 | `check_agent_registry_bypass: OK` |
| `check_integration_vendor_imports.py` | 0 | `OK: no vendor imports outside approved boundary modules.` |

Limitation: the widened import scan detects static import statements only; a dynamic `importlib.import_module("applications...")` is not detected (an AST walk at head found none).

## Fix on the delivery branch

- `scripts/maintenance/check_intergrax_no_applications_imports.py`: adds the Tier-0-wide ban on the top-level `applications` import; keeps the named-root check; exposes `collect_violations`.
- `tests/unit/scripts/test_check_intergrax_no_applications_imports.py`: new, 14 tests, subprocess run of the script in a synthetic tree (clean tree, seeded import in five locations and two import forms, `intergrax.applications` allowed outside and banned inside the named roots, `tests/` skipped).

## Verdicts

- AFS-W3-01: MET for NT-BND-04 red-at-prefix and the five-script boundary acceptance, with the scan hole closed. The earlier named gap (red-at-prefix for NT-BND-04) is closed.
- AFS-W3-02: MET for the red-at-prefix rows, with the ownership check exit 0 recorded as its own commands (two scripts, since the ticket text does not name one). No RED is claimed for the two ownership scripts.
- AFS-W3-10: MET for the test rows; the manifest drift check is INACTIVE until G2 and cannot show RED. The vendor-ban row is red only in its landing-commit version.
