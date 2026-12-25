# Preparation read at the candidate head of repair package 2 (not a verdict)

Item AFS-W7-05-P162, work package J, independent row auditor. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Head read: S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317, not merged, not pinned). G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`. Nothing here is a verdict; it counts for nothing until a verdict is stated at a pinned M3. No row status, register or manifest was changed. The generated manifests and their README at S were not counted (the pin step regenerates them).

Abbreviations: `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `GUIDE` = `docs/project/technical/guides`.

## Point 2: facts named at G2 (second leg of the preparation read)

| Row | Fact | Still true at S | File and line at S | Smallest closing action | Held path |
|---|---|---|---|---|---|
| FRZ-DOC-01 | F1 manifest README SHA | not counted | pin step corrects it | confirm after the pin | no |
| FRZ-DOC-01 | F2a retired Critic path as implementation | yes, one place | `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:577` (`eval.judge` via `L1Gateway`; no such class) | name the surface that runs `eval.judge` | no |
| FRZ-DOC-01 | F2b Critic configuration and tools | no | - | - | - |
| FRZ-DOC-01 | F2c developer guide Critic section | no | - | - | - |
| FRZ-DOC-01 | F4a context providers | yes, one place | `ARCH/UNIFIED_CONTEXT_LIFECYCLE.md:348` (`DegradationLadder`; the module has functions, no such class); the provider names are gone | name `apply_degradation_ladder` | no |
| FRZ-DOC-01 | F4b lifecycle data model | no (marked as target names, line 905) | - | - | - |
| FRZ-DOC-01 | F4c decision architecture classes | no | - | - | - |
| FRZ-DOC-01 | F4d absent execution paths | yes, `QueuedNexusExecutionAdapter` | `GUIDE/APPLICATION_CREATION_GUIDE.md:37` (imports the absent module `intergrax.queueing.nexus_task_worker`); `GUIDE/AGENT_CREATION_GUIDE.md:829`; `SAT/ORCHESTRATION_production_gates.md:579,857,915`. The BG-01 gate lists the name as a legacy token | name the current worker bootstrap (`create_nexus_celery_worker_app`) and task path; remove the import | no |
| FRZ-DOC-01 | F4e memory names | no | - | - | - |
| FRZ-DOC-01 | F4f governance, reliability, tool names | yes, one place | `SAT/TOOLS_runtime_config_reference.md:12` (type `IdempotentToolInvoker`; no such class) | name the existing invoker type | no |
| FRZ-DOC-01 | F4g extension and integration contracts | yes, one place | `ARCH/INTEGRATIONS.md:652` (`ElasticsearchVectorStoreIntegration`; there is no such class and no elasticsearch vector store provider). The telemetry contracts are now marked target | use an existing pair of integrations or mark the example | no |
| FRZ-DOC-01 | F5 absent paths | no | - | - | - |
| FRZ-DOC-02 | Critic given Decision System authority | no | `ARCH/CODE_CRAFT.md:290-298`, `ARCH/RELIABILITY_FAILURE_AND_HITL.md:57,428`, `ARCH/REASONING_AND_COGNITION.md:422` name the Decision System | - | - |
| FRZ-DOC-03 | F3 retired Critic as owner | no | same places | - | - |
| FRZ-DOC-03 | F6 owners naming absent code | no | - | - | - |

## FRZ-DOC-01 at S: all facts that would by themselves fail the row

The five residues above (F2a, F4a, F4d, F4f, F4g), and one fact that my earlier legs did not report (it is in the same text at G2):

| Fact | File and line | Cause key | Smallest closing action | Held path |
|---|---|---|---|---|
| Documented code imports `IntegrationCategory`, `IntegrationProfile` and `register_default_integrations` from `intergrax.integrations`; the package exports none of them (checked by import at S; its docstring says to use the leaf modules) | `GUIDE/AGENT_CREATION_GUIDE.md:952,968`; `SAT/PLATFORM_FOUNDATION_extended_depth.md:245` | DOC01-BROKEN-IMPORT | import from the leaf modules, as `SAT/INTEGRATIONS_provider_catalog.md:254-257` does | no |

Cause keys of the residues: DOC01-RETIRED-CRITIC (F2a), DOC01-NONEXISTENT-SYMBOL (F4a, F4d, F4f, F4g). Severity I would give: MEDIUM, because of the developer guides whose code cannot run.

Borderline, not counted: `ARCH/APPLICATION_HOSTING.md:188,498` (`InstanceGuard` as a short name of the hosted instance guard); `ARCH/AGENT_DISTRIBUTION.md:56` (`AgentPackageTrust` as a concept beside the `AgentPackageTrust*` classes); `SAT/OBSERVABILITY_extended_depth.md:633` (flow line above the section that marks the telemetry contracts as target); `SAT/TOOLS_selection_and_plugins.md:614,862,863` (`prometheus` as backend of the metrics tools, the shipped provider).

Completeness: within the bounds below I found no further fact; the list is not proven complete. Bounds: canonical set as in the second leg (`ARCH`, capability architecture, `GUIDE`, README, `AGENTS.md`, the documentation map, two maintainers architecture documents); compared were backticked class names, repository paths, module paths, `from intergrax... import` statements and `python -m` commands; sections that declare themselves target, proposed or historical were not counted. Unread: other code inside fenced blocks and diagrams, most snake_case names, whether behaviour and status claims are true, documents outside the set.

## FRZ-DOC-02 and FRZ-DOC-03 at S

No fact found that would by itself fail either row. For DOC-03 the ownership lines returned by the symbol sweep are prohibitions, targets or the two borderline names above. The manifest part of DOC-03 is to be confirmed after the pin. Completeness: bounded by the same sweep; ownership prose that names no code symbol was read only at the places of my earlier findings.

## Point 3: the other rows

| Row | At G2 | At S | Places read at S | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DOC-04 | WOULD PASS | WOULD PASS | regenerated layer manifest (into a temporary directory), tier gates | 0 forbidden edges in every unit; closed-world, not-composed, upward-import and applications-import gates exit 0 | Published manifests after the pin; drift check |
| FRZ-DOC-05 | WOULD PASS | WOULD PASS | changed contracts; `test_d4_public_api_manifest.py` | 7 passed at S. The published contract manifest is stale by design until the pin | Regenerated contract manifest; drift check |
| FRZ-DOC-06 | not read | NOT DETERMINABLE (class O) | - | With the Operator, no answer | Operator answer |
| FRZ-OWN-01 | WOULD PASS | WOULD PASS | new contracts `document_parser_settings.py`, `search_provider.py`; redrive binding move; capacity renames | Each new contract has one defining place; the redrive bindings moved from contracts to runtime without a copy | Ownership gate and ownership manifest |
| FRZ-OWN-02 | WOULD PASS | WOULD PASS | same; removed symbols searched | `DoclingMode` is replaced by `DocumentParserMode`, not duplicated; no use of a removed capacity name remains outside tests and records. The judgement on the media transcriber stands | PDC-X D8 dedupe tests and contract census |
| FRZ-OWN-03 | WOULD PASS | WOULD PASS | `web_search_resolution.py`, document parser settings resolution, capacity wiring | Construction moved behind the integration registry; capacity composition unchanged in owner; not-composed gate exit 0 | Construction ownership gate |
| FRZ-OWN-04 | WOULD PASS | WOULD PASS | new resolution modules | They resolve through the existing catalog and keep no registry of their own; registry bypass gate exit 0 | Named nodes of my verdict |
| FRZ-OWN-05 | WOULD PASS | WOULD PASS | same | No second mechanism: capacity and observability changes are renames; search goes through the one catalog | PDC-X discovery and dedupe tests |
| FRZ-PLG-01 | WOULD PASS | WOULD PASS | `search_provider.py`, `document_parser_settings.py` | Consumers read Protocol contracts | EBH-5 factory pass |
| FRZ-PLG-02 | WOULD PASS | WOULD PASS | `websearch_executor.py`, rag loader changes | Providers can still be injected; no core patch needed; the excluded layer is unchanged | External structural implementation tests |
| FRZ-PLG-03 | WOULD PASS | WOULD PASS | resolution modules; raw `entry_points(` search | `discovery.py` unchanged; no new discovery mechanism | PDC-X discovery owner nodes |
| FRZ-PLG-04 | WOULD PASS | WOULD PASS | `websearch_executor.py`, `web_search_resolution.py` | The direct construction named at G2 is gone; selection of the defaults is owned by the registry resolution (slugs `google_cse`, `bing`; resolution of the first checked with a dummy key) | Named nodes; websearch tests |
| FRZ-PLG-05 | WOULD PASS | untouched: admission and pre-load files are not in the delta | - | - | As at G2 |
| FRZ-PLG-06 | WOULD PASS | untouched: no new package and no first-party recognition file in the delta | - | - | Package inventory gate |
| FRZ-PLG-07 | WOULD PASS | WOULD PASS | contract and capacity diffs | The delta adds no capability grant; capacity mutations keep the governed path | Named nodes of my verdict |
| FRZ-PLG-08 | not read | NOT DETERMINABLE (class O) | - | With the Operator, no answer | Operator answer |

## Fingerprint pins

None of my results rests on a fingerprint pin under `tests/qualification`. Pins that name changed production files (replay-X, EBH-7) were not run or checked.

## Limits

Static reading of `f8085e40..S` in my own detached worktree. Runs there: `test_d4_public_api_manifest.py` (7 passed), manifest generation into `.tmp/`, the reachability, registry and import gates named above (exit 0), an import check of the documented names and a resolution check with dummy keys. CI at S was not awaited or read. The implementers' notes were used as pointers only. `FRZ-DOC-06` and `FRZ-PLG-08` were not read.
