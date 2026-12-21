# AFS NOT_COMPOSED reachability record (AFS-W2-03, residual of AFS-W3-14)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Condition under test. DS-EXC set eight residual rows to ACCEPTABLE_SCOPED_WITH_EVIDENCE only with "a non-composition gate that fails closed and a NOT_COMPOSED mark". The only earlier gate (`scripts/gates/check_not_composed_reachability.py --probe`) exercises trust admission only. This record covers the closed-world gate added next to it. No capability was composed or deleted and no row or freeze status changed.

## What was built

- Mark: reused. The eight ids carry `mark: NOT_COMPOSED` in `arch_freeze_program/manifests/composition_manifest.draft.json` (`not_composed`, produced by `scripts/maintenance/check_arch_freeze_manifest_drift.py`). The manifest is generated, so it is not edited; the gate reads it and fails when a declared id has no mark.
- Declarations: `scripts/gates/not_composed_declarations.py` (entry symbols and definition sites per EX id; not a second mark registry).
- Analyzer: `scripts/gates/not_composed_closed_world.py` (stdlib `ast`, nothing imported or executed).
- CLI: `python -m scripts.gates.check_not_composed_reachability --closed-world [--root <tree>]`. `--probe` is unchanged and can be combined.
- Rule: for each declared entry symbol there is no production reference (`intergrax/`, `agents/`, `applications/`, tests excluded) outside its declared definition sites. A new reference fails with `path:line`. A declared symbol that is no longer defined at its site fails as stale. A declared id missing its manifest mark fails.
- Entry kinds: `symbol` (module-level function or class: imports with aliases, relative imports, wildcard imports, attribute chains over module aliases, `"module.symbol"` string targets), `method` (attribute name or `getattr` string, matched by name), `call_keyword` (keyword argument at a call to a named callee, aliases followed), `attr_assign` (assignment or `setattr` to a named field).

## Wiring

`check_not_composed_reachability` is called by no workflow and by no chain; the only caller is `tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py`, as in AFS-W3-14. `.github` was not edited. The new test file `tests/unit/architecture/test_afs_not_composed_closed_world.py` runs the real-tree check inside the unit suite, which is the place where the existing gate is already exercised. PR-time CI for the script stays the Operator item in `AFS_W3_14_GATES_RECORD.md` ("What stays open").

## What static analysis cannot see

- Dynamic dispatch and reflection on computed names (`getattr(obj, name)`, `importlib.import_module(var)`), plugin catalogs and entry points loaded from packaging metadata, string-keyed registries.
- Calls through `**kwargs` expansion (a keyword supplied only inside a dict).
- Method and keyword entries are matched by name, not by receiver type: a same-named method on another class is a false positive (fails closed), never a hidden reference.
- Non-Python composition (YAML or JSON configuration naming a symbol), and code outside `intergrax/`, `agents/`, `applications/`.
- A symbol referenced only by a test is not a production composition and is not flagged; that is the intended boundary.
- Absence of a caller is a static fact at this commit; it does not prove the capability is correct when later composed.

## Per-row evidence

Node ids are in `tests/unit/architecture/test_afs_not_composed_closed_world.py`: real tree `test_real_tree_closed_world_holds`, CLI `test_cli_closed_world_passes_on_real_tree`; seeded failures `test_seeded_composition_fails_with_file_and_line` (symbol, wildcard, module alias, method, getattr, keyword, attr_assign, string target), `test_alias_import_fails`, `test_from_import_alias_fails_at_import_line`, `test_relative_import_alias_fails`, stale `test_stale_symbol_fails`, `test_missing_definition_file_is_stale`, mark `test_declared_capability_without_manifest_mark_fails`.

| EX id | Declared entry symbols (definition site) | Evidence at this commit | Remaining limits |
|---|---|---|---|
| EX-D1-03 | method `AgentPlatformAdminService.respond_to_emergency_revocation`, function `scan_active_security_revocation_impacts` (`agent_distribution/admin_service.py`, `agent_distribution/emergency_revocation_response.py`) | no production reference outside the sites; `AgentEmergencyRevocationService` is built inside `admin_service.py` itself, so it is not declared | the trigger (publication of a revocation calling the response) is a runtime event wiring that a name check cannot see; the operator procedure condition of the row is separate and not covered here |
| EX-D1-05 | method `AgentRegistry.mark_retired` (`runtime/registry/agent_registry.py`) | no `.mark_retired` attribute access in production | name-based; a retire path built by reflection is invisible |
| EX-D1-06 | class `SkillHostLifecycleService`; methods `disable_skill`, `remove_skill`, `upgrade_skill` (`skills/host_lifecycle.py`) | no import of the class and no method access in production | F-D1-09/10 (LOW debt on the same row) are not covered |
| EX-D2-03 | function `register_memory_retention_sweep_task` (`memory/retention_sweep.py`); function `register_reindex_queue_hook` (`rag/governance/embedding_version_policy.py`, re-export `rag/governance/__init__.py`); keyword `source_observer` on `RetrievalService` (`rag/retrieval/retrieval_service.py`) | none referenced in production; `RetrievalService.__init__` is keyword-only so every construction must name the keyword | `source_freshness.py` itself is composed (`rag/ingest/ingest_pipeline.py` stamps and observes files, `retrieval_service.py` assesses): only the observer injection is dormant. The F-D2-11 tenant part is another ticket |
| EX-D3-02 | keyword `required_llm_features` on both `resolve_llm_adapter` functions (`applications/_shared/llm_resolver.py`, `runtime/wiring/llm_resolver.py`); keyword `llm_profile_source` on `AgentPlatformAdminService` (`agent_distribution/admin_service.py`) | no production call passes either keyword; the adapter-level fail-closed raise stays the backstop | other callee spellings (a new wrapper that forwards `**kwargs`) are not seen |
| EX-D5-02 | functions `build_eval_run_evidence_report`, `read_eval_run_evidence` (`runtime/evidence/eval_evidence_contracts.py`) | no production reference | `execute_eval_run` and `compare_eval_runs` are NOT marked: they have production callers (see "Found composed") |
| EX-D7-02 | keyword `retry_policy` on `DocumentStoreTaskWorker` (`queueing/providers/document_store/colocated_worker.py`) | the three production constructions (`runtime/vendor_knowledge/sync_runtime.py:373`, `applications/local_workspace_application/workspaces/sync_runtime.py:205` and `:240`) pass no `retry_policy` | the row's anchor `intergrax/background_tasks/wiring.py` does not exist at this commit; recurrence and dead-letter have no declared symbol, so they are not gated. The separate Celery path (`runtime/execution/worker_host_task_execution_composition.py`, which takes a `retry_policy`) is a different worker and is not in scope of this entry |
| EX-D8-02 | class `ArtifactReferenceResolver` (`runtime/nexus/artifacts/context_reference.py`); method `GovernedArtifactReadPort.issue_download_url` (`.../governed_access.py`); `RuntimeContext(artifact_store=...)` and `<x>.artifact_store = ...` (`runtime/execution/agent_runtime_context.py`) | none referenced or assigned in production | `ToolOutputSpiller` is NOT marked: `runtime/nexus/tools/plan_context_invocation.py:69` constructs it (inert while `artifact_store` is `None`); the attribute check is name-based, so an unrelated `.artifact_store =` would fail closed |

## Found composed (reported, not marked)

- `execute_eval_run`: imported at `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py:19` (called at :174) and `intergrax/runtime/architecture/golden_dataset_admission.py:82`.
- `compare_eval_runs`: imported at `candidate_evaluator.py:17`, `agent_design_search/candidate_selection.py:20`, `agent_design_search/contracts.py:41`.
- `ToolOutputSpiller`: `runtime/nexus/tools/plan_context_invocation.py:12` and `:69`.

So the EX-D5-02 statement "the typed eval pipeline is used only by tests" and the EX-D8-02 "spill" part no longer hold in full. The Operator or the row owner decides the row text; this record changes no status.

## Verification

- `uv run pytest tests/unit/architecture/test_afs_not_composed_closed_world.py tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py -q`, run once at the PR head; result in the PR description.
- The manifest drift test file was not run because the manifest and its generator were not changed.

## Correction of fact (AFS-W7-10, 2026-12-21, facts at M3 `026479a835588a281517cf302e390e6770b725bc`)

This correction changes no status. Status moves await the Operator.

- EX-D7-02 row: the anchor `runtime/vendor_knowledge/sync_runtime.py:288` is now `:373` (edited in place; the three production `DocumentStoreTaskWorker` constructions are `:373`, and `applications/local_workspace_application/workspaces/sync_runtime.py:205` and `:240`, none passes `retry_policy`). The row's note that "recurrence ... has no declared symbol" stays true of the gate, but recurrence is reachable by explicit host configuration (`recurrence_rules` or `INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE`, T-IGX-180-A, `intergrax/runtime/long_running/wiring.py:84`); no shipped host sets it.
- EX-D8-02 row: unchanged in substance. `ArtifactReferenceResolver` has no non-test caller; spill is constructed at `intergrax/runtime/nexus/tools/plan_context_invocation.py:69`, inert while `artifact_store` is `None`. The worker retention sweep is composed in the legal and local_workspace hosts (not covered by this entry).
