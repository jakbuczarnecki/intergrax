# ECS-S5-19 (WB05) - V-AUD independent verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-15 .. ECS-S5-26 block, instance ECS-S5-19 = WB05, stage AUD).

The auditor did not produce the run. Producer PR 1488 (head `85a61a4411e54677f021f9f049251dfc485d6a4d`) was not merged into `origin/development` at audit time; its dossier was read from that commit.

## 1. Preregistration integrity

| Check | Result |
|---|---|
| sha256 of `PREREGISTRATION.md` at PR head | `d40fd1159a8c4dae10c8ec7f854b463ea0281186d8c319862880b1ada1290fcd` (equals the recorded value) |
| sha256 of the same file at DES commit `40e3ec1fb2ca3f469cc61402a2768ce87b5f4fb7` | identical: the file was not changed after DES |
| Ordering by commit time | DES `40e3ec1fb` 2026-12-10T18:38:06+01:00; run merge `8151506f6` 18:39:13; EXE/EVD/DIS `85a61a441` 18:46:47. DES predates the run and the EXE/log commit. (Commit timestamps only; push time before the run is asserted by the producer and not independently verifiable.) |

## 2. Re-run

Revision: `8151506f650e3488a08d9a7ffbac46564ed23b4e` (detached, own worktree; fresh `uv` environment). Windows 11, CPython 3.12.11. One pytest process at a time, no `-n`.

| Probe | Command | Exit | Result vs manifest |
|---|---|---|---|
| S-A2009 | `git grep -n "integrations\._shared" -- agents applications` | 0 | 85 lines, all in `tests/` paths (`grep -v tests` empty); matches manifest |
| S-A3011 | `git grep -n "hasattr" -- intergrax/rag` | 1 | no output; matches |
| S-A7021 | `git grep -nE "^\s*(from\|import)\s+(agents\|applications)(\.\|\s\|$)" -- intergrax` | 1 | no output; matches |
| S-A4007 | `git grep -n "import_module" -- intergrax/applications/_shared` | 0 | 7 lines (agent_resolution 2, import_allowlist 1 docstring, mcp_import_guard 2, migration_wiring 1, wiring 1); matches |
| P-T as preregistered (with `-p no:cacheprovider`) | the preregistered pytest command | 4 | `ERROR: Unknown config option: cache_dir`, 92 collected, no test ran. Reproduces the producer's attempt 1. |
| P-T without `-p no:cacheprovider` | same 14 files, same order, `-v --tb=short` | 0 | 92 passed in 171.52 s (producer: 92 passed in 217.47 s) |

Per-file passed counts (audit run): ebh_5 rpl_g 5; s0_03 a4007 import guard 5; caller_import_refusal 13; certification_import_refusal 3; import_policy_derivation 5; load_agent_class_refusal 5; agent_certification_gate 7; bnd03 upward edges 7; bnd03b manifest registry 2; ebh_3 dependency ownership 20; g01 loader prefix 8; rw_bnd05 provider switch 8; context tier0 boundary 1; a4007 migration gate allowlist 3. Total 92, no failure, error or skip.

Supplementary, NOT preregistered: `uv run pytest tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py -q`: 7 passed.

Supplementary static and runtime checks, NOT preregistered (used only for the scope judgements below): `git grep` of `import_module(`, `__import__(`, `spec_from_file_location` in `intergrax/` outside `_shared`; `git grep` for string-based provider imports; one in-process call of `load_context_engine("json.JSONDecoder", registry=None)`.

### Producer record defects found

- The EXE per-file counts sum to 87, not 92: `test_ebh_3_dependency_ownership_gate` is recorded as 15 and is 20 in both the audit run and the 92 total. Cosmetic; the 92 total and all oracles are unaffected, but the EXE line should be corrected in COR.

## 3. Deviation: dropped `-p no:cacheprovider`

Judged benign and properly recorded. Reproduced independently: the preregistered command exits 4 with `Unknown config option: cache_dir` (pyproject sets `cache_dir`) before any test runs, so it cannot be a valid evidence run. The producer kept attempt 1 as an explicitly invalid artifact, did not edit the preregistration, kept the 14 files, order and `-v --tb=short`, and the oracles do not depend on the flag. The flag only controls the pytest cache; it does not alter test selection or outcome. Both recorded in EXE ("Deviation") and the manifest (`valid: false`). One minor point: attempt 1 also duplicated `-v --tb=short` (runner defect, disclosed). Accept.

## 4. Per-finding verdicts

| Finding | Verdict | Basis |
|---|---|---|
| EQOA-A2-009 | CONFIRMED | See below |
| EQOA-A4-007 | CONFIRMED_SCOPED | See below |
| EQOA-A4-020 | CONFIRMED_SCOPED | See below |
| EQOA-A3-011 | CONFIRMED | See below |
| EQOA-A7-021 | CONFIRMED | See below |

### EQOA-A2-009 - CONFIRMED (disposition: remediated; EBH-3 gate now covers `agents/` and `applications/`)

- The finding's claim concerns "production modules" (baseline: 8 non-test files, 1 in `agents/`, 7 in `applications/`; the EBH-3 rule covers all production modules outside `integrations/**`). Now zero non-test files import `intergrax.integrations._shared` (S-A2009 all `tests/` paths; also re-checked on `origin/development` `e693f17f`; no `import_module`-string, `import ... _shared` or path forms found).
- Test-only imports (85 files, all `applications/*/tests/**`, import of `InMemoryDocumentStore`) are acceptable against the finding's text: the finding counted only non-test files and its remedy is the gate scope. They are not production composition. Residual note (not a defect of this finding): tests depend on a private package; a public test-support export would be tidier, outside WB05.
- The gate scope disagreement is closed: `test_ebh_3_dependency_ownership_gate.py` has `_EBH3_R1_SCAN_ROOTS = ("intergrax", "agents", "applications")`, excludes only co-located tests and `docker/runtime-context` mirrors, and has seeded-violation tests for `agents` and `applications` (20 passed).

### EQOA-A4-007 - CONFIRMED_SCOPED

Confirmed: all eight named files pass (agent_resolution, migration_wiring, wiring and mcp seams guarded; only the single pinned exemption `agent_resolution.resolve_agent_contract_from_binding`; `scoreboard._load_agent_instance` guarded by `_require_inventoried_module`, covered by `test_g01_import_loader_prefix_check.py`, whose scan roots are `intergrax/applications` and `intergrax/agents/readiness`). The finding's four named sites are covered: `agent_resolution`, `migration_wiring`, `agents/readiness/scoreboard.py` (g01) and `agents/authoring/__init__.py` (literal `TYPE_CHECKING` table through `lazy_export.export_from_import_path`; no `agents.*`/`applications.*` target).

Scope gap (the probe S-A4007 and both scanners cover only `intergrax/applications/_shared` and `intergrax/agents/readiness`). Exact residual, config- or data-driven loaders in `intergrax/` outside both scan roots, not inventoried by the run:

| Site | Observation |
|---|---|
| `intergrax/runtime/execution/context_engine_resolver.py:29` `importlib.import_module(module_path)` | No allowlist or prefix guard. Reached from `application_environment_context_composition.resolve_context_engine_from_environment` when `spec.engine_preset == "custom"` and `spec.engine_ref` is set. Audit probe: `load_context_engine("json.JSONDecoder", registry=None)` imported `json` and called the class (`TypeError ... unexpected keyword 'registry'`), i.e. an arbitrary importable module path is imported and invoked. Strongest residual candidate for the finding's claim. |
| `intergrax/dev_support/agent_registry_bootstrap.py:61` `_load_agent_class(module_name, ...)` | Docstring says lab/test bootstrap; call sites seen use the literal `echo.echo_agent`. Candidate, low. |
| `intergrax/model_inference/registry/vision_adapter_registry.py:62`, `intergrax/speech_adapters/registry/speech_adapter_registry.py:43`, `intergrax/integrations/_shared/p4/factories.py:28` | Registry or factory dynamic imports, not examined for their input source. |
| `intergrax/rag/graph/soak/prod_slo.py:42`, `intergrax/rag/vectorstore/soak/prod_slo.py:70` | Fixed `intergrax.integrations.providers.<kind>.{slug}.manifest` prefix; only the slug varies. Low. |
| `intergrax/applications/_shared/venv_bundle_runtime_agent_factory_resolver.py` | Uses `builtins.__import__` replacement, meta-path finder and `spec_from_file_location` for artifact-scoped loading; not an `import_module` call, so absent from S-A4007 and the S0-03 scanner (which only flags non-literal `import_module`). Likewise `intergrax/agent_distribution/venv_bundle_colocated_runtime_resource.py:48`. Candidate: needs a reviewed statement that artifact scoping bounds the import targets. |

The A4-007 disposition holds for the seams the finding names and for `_shared`; it does not establish that no other config-driven loader in `intergrax/` can reach Tier-2/3 modules. The `context_engine_resolver` site is a candidate defect; this audit did not establish a Tier-2/3 import path through it, only that no guard exists.

### EQOA-A4-020 - CONFIRMED_SCOPED

`test_rw_bnd05_provider_switch_gate.py` passes (8). The gate (`_SCAN_ROOTS = intergrax/runtime, intergrax/applications, applications, agents`; AST import scan of `intergrax.integrations.providers*` and `intergrax.integrations._shared*`; tests and `docker/runtime-context` mirrors excluded) asserts provider imports occur only in the closed list `CLOSED_PROVIDER_ROOTS` of 59 modules (ROOT 19, CONST 22, IMPL 3, DEMO_PROOF 9, SHARED_DEMO 6; class counts and uniqueness pinned). All six finding-named sites are in the list: `runtime/notifications/factory.py`, `runtime/transport/bootstrap.py`, `runtime/capacity/production_adapters.py`, `host/message_bus_wiring.py`, `host/background_worker_constructor.py`, `connected_source_discovery_atlassian.py`. No `import_module(...integrations...)` string imports exist in `intergrax`, `agents`, `applications`.

Scope of what is confirmed: provider imports are confined to a closed, ratified list (the "imported ... in Tier-1/Tier-3" half). Not shown: that enum/string provider switches inside those 59 modules are driven only by `IntegrationProfile`; the gate checks imports, not switching logic, and it does not scan `intergrax/` outside `runtime` and `applications` or relative/dynamic imports. The closed list is a ratification (W-B classification), not an elimination of the switches.

### EQOA-A3-011 - CONFIRMED

S-A3011 exit 1, empty (no `hasattr` under `intergrax/rag`; the finding's three sites no longer contain it, also none on `origin/development`). No `getattr(`, `callable(getattr`, `inspect.signature` or `.__dict__.get` in `intergrax/rag/vectorstore` either. Supplementary `test_frz_typ04_vectorstore_reflection_gate.py`: 7 passed (AST gate forbidding `hasattr` under `intergrax/rag/vectorstore` plus behavioral contracts for the previously probing sites: `list_collections`, lexical hybrid, beta soak). Not preregistered; used as corroboration only.

### EQOA-A7-021 - CONFIRMED

S-A7021 exit 1, empty; `test_bnd03_tier0_upward_edges_gate` 7, `test_bnd03b_product_manifest_registry_gate` 2, `test_context_tier0_import_boundary` 1, `test_ebh_5_rpl_g_regression_gates` 5, all passed. Static `agents`/`applications` imports from `intergrax/` are zero (also on `origin/development`). The finding's concern was static reproducibility; dynamic Tier-0 to Tier-2 reach is the A4-007 question, so the A4-007 residual above is the only open edge. The finding's own cited file (`product_manifest_registry.py`) is now covered by the bnd03b gate.

## 5. Overall verdict

CONFIRMED_SCOPED. Three of five dispositions are CONFIRMED (A2-009, A3-011, A7-021); A4-007 and A4-020 are CONFIRMED_SCOPED with the residuals above. Re-derived results match the manifest (static probes identical; P-T 92 passed, exit 0). The `-p no:cacheprovider` deviation is benign and recorded. No finding is REFUTED.

## 6. Needs for the next stages

- COR: (a) correct the EXE per-file count for `test_ebh_3_dependency_ownership_gate` (20, not 15); (b) in DIS, reword A4-007 and A4-020 as scoped as above, or close the residuals; (c) decide on the A4-007 residual: guard `context_engine_resolver.load_context_engine` with the import allowlist (product change, needs its own task and tests) or record an accepted-risk decision by the owner; extend the S0-03/g01 scan roots (or add a repository-wide `import_module` inventory test) to `intergrax/` as a whole, with a reviewed exemption list; state the artifact-scoping argument for the `venv_bundle_*` loaders; (d) optionally note that A4-020's gate does not verify the switch driver.
- DRV: `git diff --stat 8151506f650e3488a08d9a7ffbac46564ed23b4e origin/development` (`e693f17fe19d11742966769e6bf3fdb77e10414d`, 2026-12-10) over `agents applications intergrax` and the probed test directories shows 10 files, 346 insertions, 30 deletions: `intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/.../golden_dataset_admission.py`, `intergrax/runtime/events/schema_guard.py`, `task_control_product_host_test_support.py`, `test_plugin_qualification_authority_wiring.py`, `test_security_plugin_adoption_wiring.py`, `test_tool_skill_bootstrap_evidence.py`, `test_rw_gates_eval_run_consumes_admitted_asset.py`, `test_rw_gates_trace_bridge_schema.py`. None is a probed seam or one of the 14 probe files. The four static probes re-run on `origin/development` give the same results (S-A3011 empty, S-A7021 empty, non-test A2-009 empty, S-A4007 inventory unchanged). DRV must repeat the diff against the then-current `origin/development` and re-run P-T if any probed path appears.
- CLS: may close A2-009, A3-011, A7-021. A4-007 and A4-020 close only as scoped (or after COR(c)); the closure text must name the residual list in section 4 instead of "no unguarded loader".
