# ECS-S5-22 (WB08) COR, DRV and CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-22 (WB08, memory and context). Stages in this record: COR, DRV, CLS. Inputs: `DISPOSITION_RECORD.md` (DIS), `V_AUD_INDEPENDENT_VERIFICATION.md` (AUD, verdict `PARTIAL_REACHABILITY` CONFIRMED_SCOPED, bound to run revision `304ed8bb2d6249375f4818154d8a60c694e5df06`). Append-only: producer and audit rows are not rewritten; `PREREGISTRATION.md` is untouched.

## 1. COR

No finding is routed to WB08, and the audit confirmed no defect. No product code is changed, nothing is deleted, and no module is declared dormant: that judgement belongs to the owners. No defect is corrected, so no negative test is due.

### 1a. Scoped claims, corrected wording

| ID | Producer claim (unchanged) | Corrected wording carried into the final record |
|---|---|---|
| C2 | Probes and oracle fixed before EXE, pushed before the run | Fixed before the run: proven (DES commit `304ed8bb2` is the run revision and contains the three hashed files; hashes re-verified here, section 2). That the push preceded the run is a producer statement that git cannot prove: `304ed8bb2` reached `development` only through PR 1515. What git proves is commit order, not push time. |
| C3 | `PT22` 44 passed, exit 0 | At the run revision this rested on the producer's log and digests only. It is now also an observed re-run at a later head (DRV, section 2b): 44 passed, exit 0. The run-revision result itself stays a producer observation. |
| C6 | 173 scope modules reachable | 173 is an upper bound on production use. Every module under `applications/` and `agents/` counts as a root (`probes.py:19,69`), function-local and TYPE_CHECKING imports count (`ast.walk`), and parent-package edges count (`probes.py:65`). Reachable means "imported by some root module", not "executed in production". |
| C7 | Blocker lists the 24 exactly, with owner | The 24 are exact (set equal to `static_results.json`, and again equal at the DRV head). The owner was named only as a group; per-module owner roles are in 1b. Dormancy of each module is not decided and cannot be by this record. |

Unscoped claims C1, C4, C5, C8 stand as CONFIRMED in the audit.

### 1b. The 24-module blocker: owner role and missing input

Owner role derivation: the repository has no `CODEOWNERS` file. Path ownership comes from the domain table in `docs/project/maintainers/audits/ENTERPRISE_CROSS_LAYER_RESPONSIBILITY_OWNERSHIP_MATRIX_EAC1.md`: EAC-DOM-015 MEMORY (`intergrax/memory/`, `memory_reference_read.py` named there), EAC-DOM-016 CONTEXT_ENGINEERING (`intergrax/context/`), EAC-DOM-017 UNIFIED_CONTEXT_LIFECYCLE. `intergrax/runtime/context/` is not named in the matrix (it names `intergrax/runtime/nexus/context/`, a different path); it is assigned to CONTEXT_ENGINEERING by tier (Tier-1 runtime) and package name, marked "inferred". The roles are domain owner roles, not named people.

Missing input for every row: one recorded decision per module, one of `dormant-retire`, `dormant-keep-documented`, `wire-into-production`, or `dynamic-or-test-only-by-design`. The "Evidence" column is the static reference scan at `ad1e0d872` (product, `tests/`, `scripts/`; dotted-name and `from pkg import mod` forms); it informs the owner and is not a ruling.

| # | Module | Owner role (matrix row) | Evidence at DRV head | Missing input |
|---|---|---|---|---|
| 1 | `intergrax.context.dedup` | CONTEXT_ENGINEERING (EAC-DOM-016) | tests only | per-module decision |
| 2 | `intergrax.context.providers.legacy_bridge` | CONTEXT_ENGINEERING (EAC-DOM-016) | tests only (3 files, compat inventories) | per-module decision |
| 3 | `intergrax.memory.canonical_memory_governance_source_authority` | MEMORY (EAC-DOM-015) | product importer `intergrax/applications/_shared/canonical_memory_governance_wiring.py`, itself unimported; tests | per-module decision |
| 4 | `intergrax.memory.cognitive_store_mapping` | MEMORY (EAC-DOM-015) | tests only | per-module decision |
| 5 | `intergrax.memory.contracts.memory_reference_read` | MEMORY (EAC-DOM-015, MEMORY_REFERENCE_READ_AUTHORITY) | product importers `intergrax/collaborative_work/context_view_source_*`, themselves unreachable; tests | per-module decision |
| 6 | `intergrax.memory.conversational_memory_persistence` | MEMORY (EAC-DOM-015) | product importer is the unreachable sqlite store; tests | per-module decision |
| 7 | `intergrax.memory.conversational_store` | MEMORY (EAC-DOM-015) | product importers are the unreachable in-memory and sqlite stores; no tests | per-module decision |
| 8 | `intergrax.memory.default_memory_reference_reader` | MEMORY (EAC-DOM-015, MEMORY_REFERENCE_READ_AUTHORITY) | tests only (3 files) | per-module decision |
| 9 | `intergrax.memory.entity_graph_service` | MEMORY (EAC-DOM-015) | no reference anywhere (section 1c) | per-module decision |
| 10 | `intergrax.memory.entity_temporal_noop` | MEMORY (EAC-DOM-015) | no reference anywhere (section 1c) | per-module decision |
| 11 | `intergrax.memory.org_memory_maturity` | MEMORY (EAC-DOM-015) | tests only | per-module decision |
| 12 | `intergrax.memory.procedural_memory_indexing` | MEMORY (EAC-DOM-015) | tests only (3 files) | per-module decision |
| 13 | `intergrax.memory.procedural_memory_noop` | MEMORY (EAC-DOM-015) | no reference anywhere (section 1c) | per-module decision |
| 14 | `intergrax.memory.retention_sweep` | MEMORY (EAC-DOM-015) | tests only (3 files); the string `intergrax.artifacts.retention_sweep` in runtime code is an unrelated task name | per-module decision |
| 15 | `intergrax.memory.stores.in_memory_conversational_store` | MEMORY (EAC-DOM-015) | tests only | per-module decision |
| 16 | `intergrax.memory.stores.in_memory_session_turn_index_store` | MEMORY (EAC-DOM-015) | tests only (2 files) | per-module decision |
| 17 | `intergrax.memory.stores.postgres_memory_backend_rfc` | MEMORY (EAC-DOM-015) | tests only | per-module decision |
| 18 | `intergrax.memory.stores.sqlite_conversational_memory_store` | MEMORY (EAC-DOM-015) | tests only (qualification proofs) | per-module decision |
| 19 | `intergrax.memory.user_profile_dedup` | MEMORY (EAC-DOM-015) | tests only (2 files) | per-module decision |
| 20 | `intergrax.memory.workspace_index_spike` | MEMORY (EAC-DOM-015) | tests only; name marks a spike | per-module decision |
| 21 | `intergrax.runtime.context.citation_chain` | CONTEXT_ENGINEERING (EAC-DOM-016, inferred by tier) | tests only | per-module decision |
| 22 | `intergrax.runtime.context.context_drift_monitor` | CONTEXT_ENGINEERING (EAC-DOM-016, inferred by tier) | tests and `scripts/maintenance/check_context_drift_monitoring.py` | per-module decision |
| 23 | `intergrax.runtime.context.context_golden_harness` | CONTEXT_ENGINEERING (EAC-DOM-016, inferred by tier) | tests only | per-module decision |
| 24 | `intergrax.runtime.context_lifecycle.default_ucl_reference_reader` | UNIFIED_CONTEXT_LIFECYCLE (EAC-DOM-017) | tests only (4 files) | per-module decision |

Summary by owner role: MEMORY 18 modules, CONTEXT_ENGINEERING 5, UNIFIED_CONTEXT_LIFECYCLE 1. Dynamic loading was checked by the audit (no `import_module`, `__import__`, `importlib` in the four packages; the one entry point targets a reachable module).

### 1c. The 3 fully unreferenced modules

`intergrax.memory.entity_graph_service`, `intergrax.memory.entity_temporal_noop`, `intergrax.memory.procedural_memory_noop` have no reference in product code, `tests/`, `scripts/`, strings or entry points (audit scan, repeated at the DRV head: zero product, test and script references). They are the strongest retire-or-wire candidates, but the decision is still the MEMORY owner's; this record makes none. The two `*_noop` names suggest null-object defaults that a wiring path may have meant to select; that is a hypothesis for the owner, not a finding.

Open items (all owner decisions): 24 per-module decisions, 3 of them with zero references. COR code changes: none made.

## 2. DRV

Head: `ad1e0d8722fc0c0c035181b1a036f4de0a97f272` (origin/development, "ECS-S5-26 (WB12): COR, DRV and CLS record (#1521)"). Preregistration re-checked first: `PREREGISTRATION.md` `095a0475...107b`, `probes.py` `be2fa2b3...f94a`, `_s5_probe_lib.py` `b4f844b1...b92c`; all three equal `PREREGISTRATION.sha256`. Artifacts: `evidence/drv/`. Each command was run once, to a unique path.

### 2a. Static probe `ST22`

`uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-22/probes.py .tmp/proof/ECS-S5-22/drv-ad1e0d872/static_results.json`, exit 0.

| Item | Run `304ed8bb2` | DRV `ad1e0d872` | Change |
|---|---|---|---|
| roots / scope / reachable / unreachable | 670 / 197 / 173 / 24 | 670 / 197 / 173 / 24 | none |
| per prefix (modules/unreachable) | memory 124/18, context 61/2, runtime.context 3/3, runtime.context_lifecycle 9/1 | identical | none |
| unreachable list | 24 modules | list equal to the run's (checked programmatically) | none |
| label | `PARTIAL_UNREACHABLE` | `PARTIAL_UNREACHABLE` (= `PARTIAL_REACHABILITY`) | none |
| `static_results.json` sha256 | `327c5cb8...261c6a` | `f47be31d3d8fa76b9589ed31c5ee5c2f116e6750ce56030707015f9daeadcf5f` | differs only by the `head` field; the observed block is the same |

Source changes in the four scope packages and in the roots between the run and this head: none (`git diff --stat 304ed8bb2 HEAD -- intergrax agents applications pyproject.toml`: the same 7 `long_running` / `llm_guardrail` files the audit listed, none in scope or in the root directories).

### 2b. Pytest probe `PT22` (closes C3)

`uv run pytest <4 files, one invocation, no xdist> -q --tb=line --junitxml=.tmp/proof/ECS-S5-22/drv-ad1e0d872/junit.xml`, exit 0, `44 passed in 10.77s`; junit `tests=44 failures=0 errors=0 skipped=0`. By package: `tests.integration.context` 20, `tests.qualification.pdc_x.d2` 18 (14 + 4), `tests.qualification.pdc_x.xd` 6; same split as the run (20+14+4+6). `cmd1.log` sha256 `b4b7968b6ab410e05e065222a36c9ecff8f802591873b5b1ebd9525c7c235207`, `junit.xml` `c70469c95e3b9244115e538324b5b74dc02a33a9e069d270feb82b3ddbeb46d4`.

Result: no change against the run. The C3 gap (never re-observed independently of the producer's log) is closed by this observation at head `ad1e0d872`.

## 3. CLS

### 3a. Final disposition per claim

| ID | Final disposition | Links |
|---|---|---|
| C1 | CONFIRMED (closed) | AUD section 1; DRV hashes re-matched, section 2 |
| C2 | CONFIRMED_SCOPED, closed with corrected wording: fixed-before-run proven, push timing is a producer statement | 1a; AUD section 1 |
| C3 | CONFIRMED, upgraded from scoped: re-observed at `ad1e0d872` (44 passed) | 2b; `evidence/drv/cmd1.log`, `junit.xml` |
| C4 | CONFIRMED (closed) | AUD section 2; DRV 2a (173/197, 24) |
| C5 | CONFIRMED (closed); static unreachability only, not dormancy | AUD section 3 |
| C6 | CONFIRMED_SCOPED, closed as an upper bound | 1a |
| C7 | CONFIRMED_SCOPED, closed: list exact; per-module owner roles and the missing input recorded; decisions open | 1b, 1c |
| C8 | CONFIRMED (closed); label `PARTIAL_REACHABILITY` unchanged at the DRV head | DRV 2a, 2b |

### 3b. Eight-stage table

| Stage | State | Artifact |
|---|---|---|
| DES | done | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py` (commit `304ed8bb2`) |
| EXE | done | run at `304ed8bb2`; `evidence/manifest.json`, `cmd1.log`, `cmd2.log` |
| EVD | done | `EVIDENCE.md` |
| DIS | done | `DISPOSITION_RECORD.md` |
| AUD | done | `V_AUD_INDEPENDENT_VERIFICATION.md` |
| COR | done, no code change | section 1 of this file |
| DRV | done | section 2; `evidence/drv/` |
| CLS | done | this section |

### 3c. Acceptance statement

| Acceptance criterion (spec) | Status |
|---|---|
| All eight stages DES/EXE/EVD/DIS/AUD/COR/DRV/CLS recorded | met (3b) |
| Preregistration hash predates the run | met for content and commit order (the three hashes match and are part of `304ed8bb2`, the run revision); the pre-run push time is not provable from git (C2, scoped) |
| Every routed finding has a disposition or an exact blocker | met: 0 findings routed; the one blocker (24 modules) is exact, now with per-module owner role and the missing input |
| Independent verdict bound to the run revision | met (`304ed8bb2d6249375f4818154d8a60c694e5df06`) |
| Negative tests for each corrected defect | met vacuously: 0 defects corrected, so none due |

Verdict closed: `PARTIAL_REACHABILITY`, unchanged at `ad1e0d872`. The instance closes as a reachability verdict with one open owner decision set (24 modules, 3 unreferenced); it does not claim any of them is dormant, and it makes no production-use claim for the 173.
