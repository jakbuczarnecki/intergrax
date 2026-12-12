# ECS-S5-19 (WB05) - COR, DRV, CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-15 .. ECS-S5-26 block, instance ECS-S5-19 = WB05; stages COR, DRV, CLS).

Run revision: `8151506f650e3488a08d9a7ffbac46564ed23b4e`. Audit: `V_AUD_INDEPENDENT_VERIFICATION.md` (overall CONFIRMED_SCOPED, bound to that revision). This record was produced at `origin/development` `6867e97183bcb43a2c03e7de399e1389fc86aa10`. No product code is changed here.

## COR

### COR-a: EXE per-file count correction

`EXE_RECORD.md` lists `test_ebh_3_dependency_ownership_gate` as 15; the correct count is 20, so the per-file counts sum to 92 (the recorded sum was 87). The total 92, the run result and all oracles are unaffected. `EXE_RECORD.md` is left as written (the producer record is evidence); this record is the correction.

Verified with one `uv run pytest <the 14 preregistered files> --collect-only -q` process (92 tests collected). The collection ran at `origin/development` `6867e9718`, not in a worktree at `8151506f6`. The 14 files are unchanged between the two revisions (`git diff --name-only 8151506f6 origin/development` lists none of them; see DRV), so the counts hold for the run revision; the auditor's own run at `8151506f6` also gave 20.

| Test file | Collected |
|---|---|
| `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` | 7 |
| `tests/unit/architecture/test_bnd03b_product_manifest_registry_gate.py` | 2 |
| `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py` | 8 |
| `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py` | **20** (EXE said 15) |
| `tests/unit/architecture/test_g01_import_loader_prefix_check.py` | 8 |
| `tests/unit/context/test_context_tier0_import_boundary.py` | 1 |
| `tests/qualification/ebh_5/test_ebh_5_rpl_g_regression_gates.py` | 5 |
| `tests/unit/applications/test_a4007_caller_import_refusal.py` | 13 |
| `tests/unit/applications/test_a4007_certification_import_refusal.py` | 3 |
| `tests/unit/applications/test_a4007_load_agent_class_refusal.py` | 5 |
| `tests/unit/applications/test_a4007_import_policy_derivation.py` | 5 |
| `tests/unit/applications/test_agent_certification_gate.py` | 7 |
| `tests/unit/scripts/test_a4007_migration_gate_allowlist.py` | 3 |
| `tests/qualification/enterprise_campaign/s0_03/test_ecs_s0_03_a4007_import_guard.py` | 5 |
| Total | 92 |

### COR-b: scoped dispositions for A4-007 and A4-020

These replace the DIS wording `ALREADY_CORRECTED_VERIFIED` for the two findings.

- **EQOA-A4-007 - ALREADY_CORRECTED_VERIFIED, scoped.** Holds for the dynamic-import loaders under `intergrax/applications/_shared/*.py` (AST scan with one pinned exemption, `resolve_agent_contract_from_binding`: `tests/qualification/enterprise_campaign/s0_03/test_ecs_s0_03_a4007_import_guard.py`) and under `intergrax/applications` plus `intergrax/agents/readiness` (`tests/unit/architecture/test_g01_import_loader_prefix_check.py`, which covers `scoreboard._load_agent_instance`). The four sites named by the finding are covered (`agent_resolution`, `migration_wiring`, `scoreboard`, and `agents/authoring/__init__.py` through a literal table). Refusal behaviour: `test_a4007_caller_import_refusal.py`, `test_a4007_certification_import_refusal.py`, `test_a4007_load_agent_class_refusal.py`, `test_a4007_import_policy_derivation.py`, `test_agent_certification_gate.py`, `test_a4007_migration_gate_allowlist.py`. It does NOT establish that no other config- or data-driven loader in `intergrax/` outside those scan roots can reach Tier-2/3 modules. The residual loaders are listed in `V_AUD_INDEPENDENT_VERIFICATION.md` section 4 (A4-007) and routed in COR-c.
- **EQOA-A4-020 - ALREADY_CORRECTED_VERIFIED, scoped.** Holds for static imports of `intergrax.integrations.providers*` and `intergrax.integrations._shared*`, scanned by `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py` over `intergrax/runtime`, `intergrax/applications`, `applications`, `agents`: they occur only in the closed list `CLOSED_PROVIDER_ROOTS` (59 modules, ratified; class counts pinned by `test_closed_list_has_the_ratified_class_counts`; membership by `test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list`). It does NOT establish that enum or string provider switches inside those modules are driven only by `IntegrationProfile` (the gate checks imports, not switching logic), nor does it scan `intergrax/` outside `runtime` and `applications`, relative imports or dynamic imports. The closed list ratifies the switches; it does not eliminate them. Whether that is acceptable is an owner decision (Integrations owner EBH-2F / ARCH-FREEZE); it is not taken here.

### COR-c: new routed candidate finding (not in the original finding text)

| Field | Value |
|---|---|
| Id | ECS-S5-19-C01 (candidate; related to EQOA-A4-007 and A7-021, not part of them) |
| Location | `intergrax/runtime/execution/context_engine_resolver.py:29`, `importlib.import_module(module_path)` in `load_context_engine(engine_ref, *, registry)`. Caller: `intergrax/runtime/execution/application_environment_context_composition.py:64-65` (`preset == "custom" and engine_ref`). |
| Observation | No allowlist or prefix guard. `engine_ref` is split at the last dot, the module is imported, the attribute must be a class, and it is instantiated with `registry=`. |
| Reproduction (re-run in this stage, read-only) | `uv run python -c "from intergrax.runtime.execution.context_engine_resolver import load_context_engine; load_context_engine('json.JSONDecoder', registry=None)"` imports `json` and calls the class: `TypeError: JSONDecoder.__init__() got an unexpected keyword argument 'registry'`. An arbitrary importable module path is imported and its class invoked. Whether `engine_ref` can come from untrusted input, and whether a Tier-2/3 import path results, is not established. |
| Option 1 | Guard `load_context_engine` with the import allowlist / prefix check used by the `_shared` loaders (product change, own task, with a negative test) and extend the S0-03/g01 scan roots to cover `intergrax/runtime/execution`. |
| Option 2 | Accepted-risk record by the owner, stating who can set `engine_ref` and why the exposure is acceptable. |
| Other candidates (lower risk, listed by the auditor, not routed as findings) | `intergrax/dev_support/agent_registry_bootstrap.py:61`; `intergrax/model_inference/registry/vision_adapter_registry.py:62`; `intergrax/speech_adapters/registry/speech_adapter_registry.py:43`; `intergrax/integrations/_shared/p4/factories.py:28`; `intergrax/rag/graph/soak/prod_slo.py:42`; `intergrax/rag/vectorstore/soak/prod_slo.py:70`; `venv_bundle_runtime_agent_factory_resolver.py` and `intergrax/agent_distribution/venv_bundle_colocated_runtime_resource.py:48` (artifact-scoped loading, needs a reviewed statement). A repository-wide `import_module` inventory test with a reviewed exemption list would cover them. |
| Disposition | `ROUTED_BLOCKED` |
| Exact blocker | Choosing option 1 or option 2 is a security decision, reserved to the Operator (`intergrax-core.md`, Delivery: reserved decisions). Owner: Operator (security). Until then no product change is made and no risk is accepted by this stage. |

### COR-d: corrected defects and negative tests

WB05 has no defect corrected during this run: all five findings were already corrected before it. For each, the test that would fail if the defect returned:

| Finding | Negative or gate test | Note |
|---|---|---|
| EQOA-A2-009 | `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py::test_ebh_3_tier23_r1_detects_forbidden_shared_import` (seeded violation, parametrized over `agents` and `applications`); scope: `::test_ebh_3_tier23_r1_scan_roots_cover_agents_and_applications`; real tree: `::test_ebh_3_production_must_not_import_integrations_shared` | seeded negative test exists |
| EQOA-A3-011 | `tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py::test_vectorstore_package_has_no_hasattr_dispatch` (real-tree AST gate) plus behavioural contracts for the former sites | real-tree gate, no seeded fixture; 7 passed in the audit (not preregistered) |
| EQOA-A7-021 | `test_bnd03_tier0_upward_edges_gate.py::test_negative_control_static_upward_import_detected` and `::test_negative_control_dynamic_upward_import_outside_cli_detected`; `test_bnd03b_product_manifest_registry_gate.py::test_negative_control_tier3_literal_detected` | seeded negative tests exist |
| EQOA-A4-007 | `test_ecs_s0_03_a4007_import_guard.py::test_scanner_fails_on_seeded_violation`; `test_g01_import_loader_prefix_check.py::test_seeded_unguarded_loader_is_reported` and `::test_seeded_guard_in_a_same_named_function_does_not_count` | seeded negative tests exist (scoped as in COR-b) |
| EQOA-A4-020 | none seeded: `test_rw_bnd05_provider_switch_gate.py` has no seeded-violation test; `test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list` fails if a real module outside the closed list imports a provider | no negative control; the real-tree gate is the only guard |

A correction of ECS-S5-19-C01, if option 1 is chosen, needs its own negative test; none exists today.

## DRV

`git diff --name-only 8151506f6 origin/development -- agents applications intergrax tests` (origin/development `6867e9718`): 19 files.

- Under `intergrax/`: `contracts/evaluation_contracts.py`, `llm_adapters/providers/ollama_adapter.py`, `runtime/architecture/golden_dataset_admission.py`, `runtime/events/schema_guard.py`.
- Under `tests/`: compat_x fixtures and tests (5), `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py`, `tests/unit/applications/` (4 files), `tests/unit/architecture/test_rw_gates_*` (2), `tests/unit/contracts/test_eval_scenario_steps_deprecation.py`, `tests/unit/hosting/shutdown/test_drain_negative_real_controller.py`, `tests/unit/runtime/capacity/test_ecp_depth_gate.py`.
- None is one of the 14 probe files, `context_engine_resolver.py`, or a probed loader seam (`agent_resolution`, `migration_wiring`, `wiring`, `mcp_import_guard`, `scoreboard`). The trigger for a pytest re-run (a probe file or probed seam changed) is not met, so no test was re-run. Only `--collect-only` was run (COR-a).

Static probes re-run once at `origin/development` `6867e9718`:

| Probe | Result | Compared with the run |
|---|---|---|
| S-A2009 `git grep -n "integrations\._shared" -- agents applications` | 85 lines; 0 outside a `tests` path | same |
| S-A3011 `git grep -n "hasattr" -- intergrax/rag` | empty | same |
| S-A7021 `git grep -nE "^\s*(from\|import)\s+(agents\|applications)(\.\|\s\|$)" -- intergrax` | empty | same |
| S-A4007 `git grep -n "import_module" -- intergrax/applications/_shared` | 7 lines (`agent_resolution.py:62,130`, `import_allowlist.py:8` docstring, `mcp_import_guard.py:74,76`, `migration_wiring.py:349`, `wiring.py:84`) | same inventory |

DRV result: no drift at the probed seams; the findings hold at `6867e9718`.

## CLS

### Per-finding final disposition

| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A2-009 | CLOSED, ALREADY_CORRECTED_VERIFIED (audit CONFIRMED) | `DIS_RECORD.md`, `V_AUD_INDEPENDENT_VERIFICATION.md` (A2-009), COR-d |
| EQOA-A3-011 | CLOSED, ALREADY_CORRECTED_VERIFIED (audit CONFIRMED) | `V_AUD_INDEPENDENT_VERIFICATION.md` (A3-011), COR-d |
| EQOA-A7-021 | CLOSED, ALREADY_CORRECTED_VERIFIED / NOT_REPRODUCIBLE_AT_REVISION (audit CONFIRMED) | `V_AUD_INDEPENDENT_VERIFICATION.md` (A7-021), COR-d |
| EQOA-A4-007 | CLOSED AS SCOPED (COR-b); residual routed as ECS-S5-19-C01 | COR-b, COR-c, audit section 4 |
| EQOA-A4-020 | CLOSED AS SCOPED (COR-b); the closed list is an owner ratification; no seeded negative test | COR-b, COR-d |
| ECS-S5-19-C01 (new candidate) | OPEN, `ROUTED_BLOCKED`; blocker: Operator security decision between option 1 and option 2 | COR-c |

### Eight-stage table

| Stage | Task id | State | Evidence |
|---|---|---|---|
| DES | EQO-W3-WB05-DES | done | `PREREGISTRATION.md`, `PREREGISTRATION.sha256` (`d40fd115...290fcd`); commit `40e3ec1fb` predates run merge `8151506f6` (audit section 1) |
| EXE | EQO-W3-WB05-EXE | done (count corrected, COR-a) | `EXE_RECORD.md` |
| EVD | EQO-W3-WB05-EVD | done | `EVD_MANIFEST.json` |
| DIS | EQO-W3-WB05-DIS | done (producer; A4-007 and A4-020 reworded in COR-b) | `DIS_RECORD.md` |
| AUD | EQO-W3-WB05-AUD | done, CONFIRMED_SCOPED, bound to `8151506f6` | `V_AUD_INDEPENDENT_VERIFICATION.md` |
| COR | EQO-W3-WB05-COR | done | this record, COR-a..d |
| DRV | EQO-W3-WB05-DRV | done | this record, DRV |
| CLS | EQO-W3-WB05-CLS | done | this record, CLS |

### Instance acceptance

- All eight stages recorded: yes.
- Preregistration hash predates the run: yes, by commit timestamps (audit section 1); push time before the run is producer-asserted and not independently verifiable.
- Every routed finding has a disposition or an exact blocker: yes (five dispositions; C01 has its exact blocker).
- Independent verdict bound to the run revision: yes (`8151506f6`).
- Negative tests for each corrected defect: WB05 corrected no defect during the run. Of the five already-corrected findings, four have a named negative or gate test; A4-020 has no seeded one (COR-d).

Acceptance of the instance: **met**. Open items outside the criteria: ECS-S5-19-C01 (Operator security decision) and the missing seeded negative control for A4-020.
