# ECS-S5-22 (WB08) independent V-AUD verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-22 (WB08), stage AUD only.
Auditor: independent of the producer run (merge `9279d2474`, PR 1515). No product code, preregistration or producer record is changed; the only edit outside this file is the AUD pointer in `DISPOSITION_RECORD.md` (pending-stages table). No Operator decision is taken.

## Overall verdict (bound to run revision `304ed8bb2d6249375f4818154d8a60c694e5df06`)

`PARTIAL_REACHABILITY` is **CONFIRMED_SCOPED**.

- Proven: the preregistration is intact; the static probe re-run at the run revision is byte-identical to the producer artifact (173 of 197 scope modules reachable, 24 unreachable); the 24-module blocker list is exact; 10 of the 24 and 5 of the 173 were traced by hand and agree.
- Not proven: that any of the 24 is dormant. The probe is a static import graph. I checked the repo for dynamic loading of the 24 (below) and found none, but "dormant, dynamically loaded, or test-only" stays an owner judgement, as the DIS says. "173 reachable" is an upper bound, not a production-use claim (see C6).
- Not re-run by the auditor: `PT22` (44 passed). Verified only from the producer's digests and junit file.

## 1. Preregistration and ordering

| Check | Result |
|---|---|
| `sha256sum PREREGISTRATION.md` = `095a0475a4ceacbbbd8796eadc3a2581836d01763beff0391ccf4878e20a107b`, equals `PREREGISTRATION.sha256` line 1 | MATCH |
| `probes.py` = `be2fa2b3fca9ba5abc17d197a9c58400621dcae55c4fa53eea64e47d498df94a`, `_s5_probe_lib.py` = `b4f844b123dbec7d9faada0914fa7dee147b3559c965e577b3133d917997b92c`, both equal to the hash file | MATCH |
| DES commit `304ed8bb2` (2026-12-10 19:01:41 +0100) adds PREREGISTRATION, hash file and probes; manifest `head` = `304ed8bb2` = run revision; junit timestamp 19:02:13, manifest run 1 start 18:02:10 UTC (= 19:02:10 +0100) | DES equals the run revision; oracle and probes were fixed in the commit that was run. PASS |
| Pushed before EXE | Not verifiable from git history: `304ed8bb2` reached `development` only through PR 1515 (19:38). The manifest states the push; I cannot confirm it. Scoped. |
| Product tree vs development at run time | manifest `product_tree_diff_vs_origin_development` = empty; consistent with merge commit `a534e298b` directly below the DES commit. Not re-derived. |

## 2. Re-run of the reachability probe

Detached worktree of `304ed8bb2` in the auditor area, `python -I .../ECS-S5-22/probes.py <out>`, once (the first attempt wrote to a shared path that another process overwrote with an ECS-S5-21 record; I discarded it and re-ran once to a unique path).

| Item | Producer | Auditor |
|---|---|---|
| head in output | `304ed8bb2...` | `304ed8bb2...` |
| roots / scope / reachable / unreachable | 670 / 197 / 173 / 24 | 670 / 197 / 173 / 24 |
| per prefix (modules/unreachable) | memory 124/18, context 61/2, runtime.context 3/3, runtime.context_lifecycle 9/1 | identical |
| `static_results.json` sha256 | `327c5cb8661dd4b33fdc20dc6e0e7dcbfd1a73f9524f896a814675e186261c6a` | `327c5cb8661dd4b33fdc20dc6e0e7dcbfd1a73f9524f896a814675e186261c6a` (byte-identical) |
| verdict label | `PARTIAL_UNREACHABLE` | `PARTIAL_UNREACHABLE` (= preregistered `PARTIAL_REACHABILITY`) |

Evidence digests in `EVIDENCE.md` re-checked: `cmd1.log` `52c401ba...6b69`, `cmd2.log` `327c5cb8...6c`, `junit.xml` `3e9e6551...de66` all match; junit shows `tests="44" failures="0" errors="0" skipped="0"`.

## 3. Static spot checks (independent tracer)

I wrote a separate AST import tracer (no implicit parent-package edges, so stricter than the probe) and ran it on the detached tree. It reaches 160 scope modules; the 13 the probe reaches and I do not are 7 package `__init__` modules plus 6 modules pulled in by a package `__init__` (for example `intergrax/memory/__init__.py:5` imports `summary_compressor`; `intergrax/runtime/context_lifecycle/__init__.py:41,44` import `in_memory_repository` and `sqlite_repository`). Importing a submodule runs the parent `__init__`, so that edge is real Python semantics.

Reachable (5 of 173; chain from production root, each edge an AST import):

1. `intergrax.context.assembly_runtime` <- `intergrax.context.contracts` <- `intergrax.context.session_history` <- `applications.local_workspace_application.workspaces.conversation_context_memory` (import at line 14).
2. `intergrax.memory.memory_specialized_disclosure_governance` <- `intergrax.memory.entity_temporal_memory_service` <- `intergrax.applications._shared.entity_graph_wiring` <- `intergrax.applications._shared.memory_wiring` <- `applications.governed_contractor_application.host.strict_external_work_authoritative_factory_injection` (memory_wiring import at line 18).
3. `intergrax.memory.contracts.memory_recall` <- `intergrax.memory.contracts.memory_control` <- `intergrax.applications._shared.memory_wiring` <- the same governed_contractor host module.
4. `intergrax.memory.stores.in_memory_entity_temporal_memory_plugin` <- `intergrax.applications._shared.memory_wiring` (line 99) <- the same host module.
5. `intergrax.context.budget.compaction_validation` <- `compaction_apply` <- `intergrax.runtime.nexus.context.context_engine` <- `intergrax.runtime.execution.application_environment_context_composition` (import at `worker_bootstrap.py:49`) <- `intergrax.runtime.task.worker_bootstrap` (import at `applications/local_workspace_application/host/artifact_retention.py:32`).

Unreachable (10 of 24; importers searched over `intergrax/`, `agents/`, `applications/`, `tests/`, `scripts/`, dotted-string and `import_module` forms):

| Module | Product importer | Tests/scripts importer |
|---|---|---|
| `intergrax.context.dedup` | none | `tests/unit/context/test_ce_s6_s12_modules.py` |
| `intergrax.context.providers.legacy_bridge` | none | `tests/unit/context/test_legacy_bridge_providers.py`, compat inventories |
| `intergrax.memory.entity_graph_service` | none | none |
| `intergrax.memory.retention_sweep` | none (`worker_bootstrap.py:77` and `task_artifacts.py:30` hold only the string "intergrax.artifacts.retention_sweep", an unrelated task name) | `tests/qualification/pdc_x/d2/test_d2_memory_retention.py` |
| `intergrax.memory.workspace_index_spike` | none | `tests/unit/memory/test_mem_depth_modules.py` |
| `intergrax.memory.stores.in_memory_conversational_store` | none | `tests/unit/memory/test_in_memory_conversational_store.py` |
| `intergrax.runtime.context.citation_chain` | none | `tests/unit/runtime/architecture/test_ideal_harness_l3_w2_depth_gate.py` |
| `intergrax.runtime.context.context_drift_monitor` | none | `scripts/maintenance/check_context_drift_monitoring.py` |
| `intergrax.memory.user_profile_dedup` | none | `tests/unit/memory/test_mem_depth_modules.py` |
| `intergrax.memory.canonical_memory_governance_source_authority` | only `intergrax/applications/_shared/canonical_memory_governance_wiring.py`, which nothing imports | `tests/unit/memory/test_mem_ent10b_specialized_mutation_governance.py` |

Dynamic-loading check for all 24: no `import_module`, `__import__` or `importlib` in the four scope packages; no dotted-name string reference in product code; the only entry point in scope (`pyproject.toml:164-165`, group `intergrax.context`) targets `intergrax.context.providers.builtin`, which is reachable. Full 24-module scan (all product, tests, scripts): 3 modules have no reference anywhere (`entity_graph_service`, `entity_temporal_noop`, `procedural_memory_noop`); 4 have a product importer that is itself unreachable (`canonical_memory_governance_source_authority`, `memory_reference_read` via `collaborative_work.context_view_source_*`, `conversational_memory_persistence` and `conversational_store` via the sqlite store); the rest are referenced only by tests or maintenance scripts. This is evidence for the owners, not a dormancy ruling.

## 4. Per-finding table

No finding is routed to WB08 (spec line 775). The table covers each producer claim.

| ID | Claim | Verdict | Evidence |
|---|---|---|---|
| C1 | Preregistration hash matches | CONFIRMED | section 1, three hashes equal |
| C2 | Probes and oracle fixed before EXE; DES <= run | CONFIRMED_SCOPED | DES commit equals the run revision (`304ed8bb2`); fixed content proven; the earlier push is a producer statement, not provable from git |
| C3 | `PT22` 44 passed, exit 0 | CONFIRMED_SCOPED | `junit.xml` and `cmd1.log` digests and counts match (20+14+4+6); not re-run |
| C4 | 173 of 197 reachable, 24 unreachable | CONFIRMED | auditor re-run byte-identical (`327c5cb8...`) |
| C5 | The 24 are statically unreachable | CONFIRMED | 10 hand-traced plus full scan; no dynamic loading found |
| C6 | The 173 are reachable | CONFIRMED_SCOPED | 5 chains confirmed. Upper bound only: every module under `applications/` and `agents/` is a root (`probes.py:19,69`), TYPE_CHECKING and function-local imports count (`ast.walk`, `probes.py:47`), parent-package edges count (`probes.py:65`). Reachable means "imported by some root module", not "executed in production". |
| C7 | Blocker lists the 24 exactly, with owner | CONFIRMED_SCOPED | the 24 names in `DISPOSITION_RECORD.md` equal `static_results.json` (set difference empty). The owner is a group (module owners), not a named person. DIS says per-module judgement is "judged in the AUD stage"; this audit did not and cannot decide dormancy, so that input remains open for the owners. |
| C8 | Verdict `PARTIAL_REACHABILITY` | CONFIRMED | `PT22` exit 0 and unreachable > 0 gives this label under the preregistered oracle |

## 5. Drift check and DRV list

`git diff --stat 304ed8bb2 origin/development -- intergrax agents applications pyproject.toml` (origin/development = `9279d2474`): 7 files, 300 insertions, 16 deletions. No path under `intergrax/memory`, `intergrax/context`, `intergrax/runtime/context`, `intergrax/runtime/context_lifecycle`, `intergrax/harness`, `intergrax/hosting`, `intergrax/cli`, `agents/`, `applications/` changed. The four `PT22` test files and `tests/qualification/pdc_x/d2` are unchanged. The added imports in the changed files point at `long_running` and `execution_terminal` modules, none in scope. I re-ran the probe on the `9279d2474` tree: 670 / 197 / 173 / 24, same 24 modules.

DRV must re-run `ST22` (the static probe) at its own head, and `PT22` if a path below or a scope or root path changes by then. Changed paths since the run:

- `intergrax/integrations/providers/llm_guardrail/_factory.py`
- `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py`
- `intergrax/runtime/long_running/scheduler.py`
- `intergrax/runtime/long_running/store.py`
- `intergrax/runtime/long_running/uncertain_reconciler.py`
- `intergrax/runtime/long_running/uncertain_store_support.py`
- `intergrax/runtime/long_running/wiring.py`

Plus any COR change to the 24 modules (wire, retire or document), which needs negative tests and a new probe run.
