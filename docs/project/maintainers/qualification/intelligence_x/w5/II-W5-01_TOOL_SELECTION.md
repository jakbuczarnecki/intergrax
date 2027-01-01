# II-W5-01 (IIS-W5-01) Tool selection quality

State: candidate prepared in phase A. Tests are written, not run. No accuracy figure is claimed. Base: `c8bf02a520` (`ii-integration`).

## What changed

Paths are under `intergrax/runtime/nexus/tools/`. No new public type, planner, registry or service.

| Topic | Change | Symbol |
|---|---|---|
| Permitted first | Ranking runs over bound tools inside the plan restriction and modality profile, before top-k | `tool_selection.py` `_permitted_tool_ids` |
| Relevance | Keyword and hierarchical modes drop tools with no goal term; surrounding punctuation is stripped from terms. A query without terms keeps id order. The hierarchical LLM category pass is not filtered | `RetrievalTopKSelectionStrategy`, `HierarchicalToolSelectionStrategy` |
| Modality | New context field; wrong modality is refused in every mode, using `filter_tool_ids_by_modality_profile` | `ToolSelectionContext.modality_profile` |
| Never executable | Under a plan or modality constraint the result holds only bound, permitted ids | `_constrain_selection` |
| Evidence | Chosen and rejected candidates with eligibility, reason, rank, score, version, namespace, activation provenance, `admission: not_evaluated`, ranking dependency, abstention reason | `ToolSelectionContext.decision_sink`, `CatalogToolPlanner.decision_sink` |
| Abstention | Reasons are a private `StrEnum` | `_Abstention` |
| No wasted call | `plan_tools` returns an empty plan without a model call when no allowed id is bound | `CatalogToolPlanner.plan_tools` |

Admission is not done here: ToolRuntime admits each invocation. The record never claims a tool was admitted.

## Wired and not wired

| Item | State |
|---|---|
| Permitted-first ranking, lexical abstention, result filtering | On the existing host path (`plan_context_invocation.py:429`) |
| `plan_tools` abstention | On the existing path (`patterns/single_pass.py:40`, `patterns/parallel_batch.py:40`) |
| `modality_profile` | Wired: `plan_context_invocation.py` passes `RuntimeConfig.modality_profile` to the selection |
| Selection `decision_sink` | Wired: the record becomes `ToolSelectionDiagV1` with `run_id`, eligibility, reason, admission and abstention |
| Planner `decision_sink` | Wired for the bootstrap planner: `planner_bootstrap.py` logs the record (carries `run_id`); it is not a run trace event. A host that sets its own planner gets none |
| Empty allow-list | `rank_categories` treats `()` as nothing allowed, `None` as no filter |
| Disallowed native calls | Left out of `materialized_tool_calls`; named in the planner record as `proposed_outside_planner_allow_list` |
| Behaviour | Not proven: tests written, not run |

Effect to check in phase B: `filter_tool_ids_by_modality_profile` with non-empty `allowed_planes` drops every tool
without a plane prefix (`rag.`, `vision.`, `ml.`, `speech.`, `websearch.`). `tool_runtime.py:214` already filters the
plan this way; the planner allow-list now follows the same rule, so a host with such a profile offers no other tools.

Needed changes outside this task's write scope:

| File | Change |
|---|---|
| `intergrax/tools/core/contracts.py` | A declared vendor dependency on `ToolContract`. Today a built-in vendor tool (for example `openai.vector_store.*`) shows it only through `namespace`; `provider_release: null` does not mean vendor independent |
| Run trace owner | Goal and plan ids on the record, and a run trace event for planner decisions (the shared planner has no run state) |

## Existing callers

| Caller | Effect |
|---|---|
| `plan_context_invocation.py:403-435` | Keyword and hierarchical modes can now return `()` for an irrelevant query; with `tools_mode="required"` this ends in `ToolsRequiredError`. Ranked order replaces plan order. Unbound plan ids are no longer returned. Trace candidates follow the new result |
| `adaptive_tool_mode_resolver.py` (selects hierarchical or keyword) | Same effect as above |
| `patterns/parallel_semantic_batch.py:45` | Semantic top-k is taken among permitted tools; calls follow similarity order, not plan order |
| `patterns/single_pass.py`, `patterns/parallel_batch.py` | Empty or fully unbound allow-list: no model call, same empty-plan result |
| `context/iterative_tool_context_assembly.py:161` | A disallowed call no longer reaches the transcript; before, it made `validate_native_tool_plan_alignment` raise on a count mismatch |
| Entry-point and override strategies (`tool_selection_registry.py`) | Contract unchanged; under a plan or modality constraint their ids are filtered |
| Static (default), full catalog, skill pack | Not goal-ranked; only the plan and modality filters and the record apply |
| `llm_routing_runtime_bridge.py`, `routing_snapshot_sync.py` | Unaffected |

## Seams for later tasks

| Task | Seam |
|---|---|
| IIS-W5-02 | A composed step should take its tool ids from `resolve_planner_allowed_tool_ids` with the step's plan restriction; whether chain specs do so was not examined |
| IIS-W5-03 | An alternative after a failed result should be chosen among candidates with `eligibility: eligible`, and admitted again |

## Phase B must run

| Item | Detail |
|---|---|
| New tests | `tests/unit/runtime/nexus/tools/test_tool_selection_quality.py` |
| Regression | `test_tool_selection_strategy.py`, `test_tool_selection_registry.py`, `test_hierarchical_tool_selector.py`, `test_tool_catalog_embedder.py`, `test_tool_runtime_authority_closure.py`, `test_parallel_batch_pattern.py` (same folder); `tests/unit/runtime/tools/test_catalog_tool_planner.py`, `test_tool_engine_bootstrap.py`; `tests/unit/skills/test_skill_x_*` that build `ToolSelectionContext`; `tests/unit/llm_adapters/routing/test_secondary_evaluating_wrap.py`; `tests/unit/runtime/security/test_sec_06_tool_entry_point_provenance.py` |
| Adjudicated trials | Distractors, refusals, abstentions against a locked rubric; thresholds are not set |
| False abstention | Matching is substring-based: common words can match, and a query in another language than the tool metadata abstains |
| Host proof | Selection record correlated with the actual admission trace (after the wiring above); model and tool call counts (II-OPR-03.11) |

Update 2027-01-01: `tests/unit/llm_adapters/test_iis_w5_06_no_vendor_in_selection.py` asserts that tool selection names no vendor.
