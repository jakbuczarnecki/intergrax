# AFS W3-07 RED/GREEN record: FRZ-PLG-02, FRZ-PLG-07, FRZ-PRD-08

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-07)

Scope: the "RED/GREEN per row" acceptance for the three rows that `arch_freeze_program/RW_PLAN.md` carries as `RED_FIRST_OUT`. Their earlier probes were green at the historical prefix, so no historical replay is claimed here. The red evidence below is mutation red: the production mechanism (or the fix) is removed on current code and the witness node is run. Every run was executed in this session; nothing is copied from earlier records.

Not changed: the `RED_FIRST_OUT` dispositions in `RW_PLAN.md` (they concern historical prefix replay), any `FRZ` status, and the live-environment part of `FRZ-PRD-08` (stays `OPEN` under `PROD-Q`). No independent PASS is claimed.

## Method

- Code under test: `origin/development` `7e4a202e3c387b30f939d97b9b77f218dea5ec64`, in an own worktree.
- One mutation at a time, exactly one witness node per mutation (`python -m pytest <node> -q -rfE --tb=short`), then the original file bytes restored. The tree was clean after the runs.
- Only a behavioural failure counts: an assertion, a missing expected refusal, or the mechanism's own runtime error. No import or collection error occurred.
- The `igx_goal test-claim` step was not used: no goal was handed to this work item.

## RED

| Mutation | Row and node | Mutation | Result |
|---|---|---|---|
| M1 | `FRZ-PLG-02` NT-PLG-02-P `test_nt_plg_red_first_probes.py::test_nt_plg_02_external_structural_plugin_registers_without_core_patch` | `intergrax/core/plugins/discovery.py`, `load_plugin_types`: the loop that adds the `explicit` classes is removed | exit 1: `register_plugins must accept an explicit external plugin class`, `assert 0 == 1` |
| M2 | `FRZ-PLG-02` NT-PLG-02-1 `test_rag_plugin_discovery.py::test_external_chunker_entry_point_uses_normal_splitter_and_profile` | `intergrax/rag/bootstrap/entry_point_load.py`, `register_rag_chunker_entry_points`: `discover_entry_points=False` | exit 1: `RuntimeError: Chunking strategy not registered: external_chunker` |
| M3 | `FRZ-PLG-02` NT-PLG-02-2 `test_rw_gates_plugin_contracts.py::test_nt_plg_02_2_no_provider_registration_path_outside_llm_adapter_registry` | `intergrax/core/plugins/discovery.py`: a provider plugin group `intergrax.llm_providers` is added outside the registry owner | exit 1: finding `intergrax/core/plugins/discovery.py:25 provider plugin group 'intergrax.llm_providers'` |
| M4 | `FRZ-PLG-07` NT-PLG-07-P `test_nt_plg_red_first_probes.py::test_nt_plg_07_capability_payload_must_not_exceed_declared_contract_after_policy` | `intergrax/runtime/nexus/tools/tool_access_policy.py`, `apply`: the `is_tool_allowed` filter is removed | exit 1: `runtime.self.granted.extra` is kept in the bounded plan |
| M5 | `FRZ-PLG-07` NT-PLG-07-1 `test_rw_gates_plugin_contracts.py::test_nt_plg_07_1_capability_beyond_manifest_is_refused` | `intergrax/tools/registry/factory.py`, `_register_within_manifest`: returns before the refusal (removes the fix of `387eba244`) | exit 1: `DID NOT RAISE ToolBundleManifestViolation` |
| M6 | `FRZ-PRD-08` NT-PRD-08-1 `test_rw_gates_production_only_bypass.py::test_nt_prd_08_1_no_production_only_control_bypass` | `intergrax/applications/_shared/context_wiring.py`, `validate_context_plugin_ids`: production mode warns and returns again (restores the code before `abe959f43`) | exit 1: finding `intergrax/applications/_shared/context_wiring.py::validate_context_plugin_ids` |
| M7 | `FRZ-PRD-08` NT-PRD-08-2 `test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` | `scripts/qualification/pis_create_provenance_inventory.py`: the inventory returns no unbound id (removes the detection added by `599715f2d`) | exit 1: `assert 0 == 1` on the inventory exit code |

Notes on what each red shows:

- `FRZ-PLG-02` had no product fix: the property already held when the witnesses were written. M1 and M2 prove the witnesses fail when the extension mechanism is removed; M3 proves the gate fails on a real bypass in the product tree. None is a historical red.
- At the parent of the inventory commit the script did not exist, so a prefix run of NT-PRD-08-2 would be an import error and is not used.

## GREEN

Same SHA, unmutated. The nodes M1 to M7 all PASSED, together with the rest of `test_nt_plg_red_first_probes.py`, `test_rw_gates_plugin_contracts.py` and `test_rw_gates_production_only_bypass.py`: `23 passed, 3 skipped in 12.40s`.

- The 3 skips are `tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_01.py` to `_03.py` (`ENT_AUDIT_X_SEMANTIC=1` not set). `RW_PLAN.md` states the existing acceptance file is not red-first evidence for the bypass gate; no result is claimed for them.
- A run that also named the whole `tests/unit/rag/test_rag_plugin_discovery.py` gave `27 passed, 3 skipped, 2 failed`. The failures are `test_external_chunker_entry_point_flows_through_ingest_and_retrieval` (`EmbeddingProviderConfigurationError: INTERGRAX_EMBEDDING_PROVIDER is unset`) and `test_rag_entry_point_discovery_is_opt_in`, on the unchanged base. Neither is a row witness (NT-PLG-02-1 names the splitter-and-profile node); they are not repaired here.

## Verdicts

- `FRZ-PLG-02`: RED/GREEN recorded (M1, M2, M3), as mutation evidence.
- `FRZ-PLG-07`: RED/GREEN recorded (M4, M5), as mutation evidence.
- `FRZ-PRD-08` (architecture part only): RED/GREEN recorded (M6, M7), as mutation evidence.
