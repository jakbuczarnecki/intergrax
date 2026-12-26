# II-W1-07 Package disposition and dispatch order (phase A candidate)

Base: `6583821a16` (`ii-integration`). Table: [`II-W1-07_PACKAGES.csv`](II-W1-07_PACKAGES.csv). Thresholds: [`II-W1-07_THRESHOLDS.md`](II-W1-07_THRESHOLDS.md).
State: candidate prepared in phase A. Nothing here is accepted or qualified.

## 1. Method and limits

- The 69 packages are the Appendix B rows of the Delivery Specification. It has 86 task blocks; the other 17 are gates, wave runs and records outside the table.
- Inputs: II-W1-01 to II-W1-05 and targeted source checks. `REUSE_VERIFIED` means "source verified at SHA" only. Nobody has verified behaviour in phase A.
- No pytest, no baseline run, no live call. Test paths marked `+` are to be written by the task.
- Write sets are a dispatch forecast. A task that needs a file outside its row reports `BLOCKED` and the orchestrator re-checks collisions.
- `prerequisites` are functional only (an API or type the other task creates). `phase_a_executable = after:<ids>` lists them even when a candidate for them already exists.
- `overlaps_write_set` is computed over all code rows, including the test files.
- `NOT_CODE` is used where the deliverable is a document, a decision or a run.

Check command and output (run from the repository root; the script is a session artifact, not committed):

```text
python .tmp/session/ii-w1-07/build.py
tasks_in_spec=86 rows=69 unique=69 missing_paths=0 overlaps_symmetric=yes graph=acyclic
counts {'EXTENSION_REQUIRED': 20, 'NEW_REQUIRED': 5, 'NOT_CODE': 20, 'REUSE_VERIFIED': 1, 'WIRING_REQUIRED': 23}
```

## 2. Candidates that already exist (do not dispatch again)

| Tasks | Where |
|---|---|
| W3-01, W3-02, W5-05, W8-02 | integrated on `ii-integration` at the base SHA |
| W2-01 | `ii-w2-01-goal-contract` `437e0adf0c` |
| W4-01 | `ii-w4-01-agent-selection` `1792bf970f` |
| W5-01 | `ii-w5-01-tool-selection` `06db8e0fce` |
| W1-05, W1-06 | `ii-w1-06-runner` `c016054163` |
| W7-07 (not a package) | dossier on `ii-integration`; DEC-07 is open |

Integrate W2-01 before wave 1: W2-02, W2-04 and W4-03 need its types. W4-01 and W5-01 have no file in common with each other or with W2-01.

## 3. Differences from the expected class (28)

| Rows | Expected to here | Reason |
|---|---|---|
| W0-01..04, W1-01..04, W1-07, W8-08, W9-01..08 | REUSE_VERIFIED to NOT_CODE | The deliverable is a document, audit, measurement run or record. No product code is planned. |
| W0-05, W0-06 | EXTENSION_REQUIRED to NOT_CODE | The extension is of registers and proposals, not of code. |
| W1-05 | REUSE_VERIFIED to NEW_REQUIRED | No Intelligence workload suite existed; see section 4. |
| W1-06 | REUSE_VERIFIED to WIRING_REQUIRED | The runner binds the suite to the existing runtime; it is new code under `benchmarks/`, not reuse alone. |
| W2-01, W2-06, W3-06, W4-04 | WIRING or EXTENSION to NEW_REQUIRED | No existing type covers the need; see section 4. |
| W7-03 | EXTENSION_REQUIRED to WIRING_REQUIRED | `intergrax/memory/trusted_experience_service.py` and its contracts and SQLite store exist. The missing part is host and planner use. A review by the Memory owner can raise this back to EXTENSION. |
| W7-05 | REUSE_VERIFIED to WIRING_REQUIRED | `SQLiteStageApprovalStore` (`intergrax/runtime/governance/sqlite_stage_approval_store.py:57`) exists, but no construction was found in `applications/` or `intergrax/applications/`, and `PolicyLearningApprovalStore` has only the in-memory implementation (`intergrax/runtime/adaptive/policy_learning_approval.py:29`). |

## 4. NEW_REQUIRED rows and why nothing existing covers them

Searches at the base SHA over `intergrax/ agents/ applications/` unless stated. An empty result shows absence of the name, not of every possible equivalent; the W1-04 matrix is the semantic check.

| Task | Proof | Nearest existing, and why it is not enough |
|---|---|---|
| W1-05 | `benchmarks/intelligence_x/` absent at base; II-W1-05 section 1 records the reuse review | Other benchmarks have no Intelligence families, oracles or custody split. |
| W2-01 | `git grep -nE 'class [A-Za-z]*(AcceptedGoal\|AcceptanceCriteri\|SuccessCriteri\|GoalCriterion)'`: 0 hits | `WorkerGoal` (`intergrax/contracts/autonomous_work/goal.py:47`) is the AW goal; plan `validation_criteria` is a `list[str]` (`intergrax/runtime/nexus/planning/task_planner.py:38`). Neither gives an immutable accepted revision (O-26). |
| W2-06 | `git grep -nE 'ConsumptionContract\|GoalConsum\|GoalOutcome\|TypedNonSuccess'`: 0 hits | II-W1-02 section 5(6): the consumption contract exists only in documents. W2-06 creates `+intergrax/contracts/goal_consumption.py`; W8-07 then only wires it. |
| W3-06 | `git grep -nE 'class [A-Za-z]*(Stagnation\|NonProgress\|ProgressFingerprint)'`: 0 hits | `max_same_plan_repeats` (`intergrax/runtime/nexus/planning/plan_loop_models.py:29`) has no reader; the tool recovery stall check is per operation. |
| W4-04 | `git grep -nE 'class (AgentQuestion\|AgentAnswer\|AgentCritique\|AgentMessage)'`: 0 hits | `AgentHandoff` (`intergrax/contracts/agent_handoff.py:18`) transfers responsibility; it has no question, answer or critique kind. W1-04 section 2 (II-INV-05) places the message contract next to it. |

Each new type stays inside the owner named in W1-04: no second goal lifecycle, plan store, message bus or orchestrator (W1-04 section 4).

## 5. Dispatch waves (W2 to W8, at most 8 at once, disjoint write sets)

Computed by the script: candidates of section 2 count as done, longest dependent chain first.

| Wave | Tasks | Check before dispatch |
|---|---|---|
| 1 | W2-02, W2-04, W3-03, W3-05, W4-03, W4-07, W5-03, W7-05 | W2-01 integrated; W3-05 starts with a source review (W1-04 marks it unknown); W7-05 needs the Adaptive Harness owner |
| 2 | W2-03, W2-05, W3-06, W4-04, W4-05, W5-02, W6-06, W8-01 | W2-05 needs EVOL-X classification; W8-01 stays in-process until DEC-07 |
| 3 | W3-04, W4-02, W5-04, W5-06, W5-07, W6-01, W6-07, W8-03 | W5-06 needs the AHI owner |
| 4 | W2-06, W4-06, W6-02, W7-01 | |
| 5 | W6-03, W6-04, W7-02, W7-04, W8-06 | |
| 6 | W6-05, W6-08, W7-03, W7-06 | |
| 7 | W8-04 | |
| 8 | W8-05, W8-07 | |

A wave is not a gate. A task can start as soon as its `prerequisites` are on the integration branch and no running task appears in its `overlaps_write_set`.

Hot files that serialize work: `nexus/execution/graph_executor.py`, `nexus/planning/nexus_llm_plan_builder.py`, `nexus/orchestration/planning_runner.py`, `applications/_shared/harness_host_runtime.py`, `applications/_shared/adaptive_wiring.py`, `nexus/context/context_manager.py`.

## 6. Prerequisite graph and W2

- The script's depth-first check finds no cycle.
- Functional W2 prerequisites are all inside W2: W2-02, 03, 04 need W2-01; W2-05 needs 01, 02, 04; W2-06 needs 02 to 05. W2-01 exists as a candidate, not integrated at the base SHA.
- Acceptance prerequisites (FOUNDATION-ACCEPTED, ENV-QUALIFIED, GATE-II-ARCH, acceptance of this package per DEC-13) are not available. They do not block phase A (specification 1.8b). They do block claiming any W2 task VERIFIED or ACCEPTED.

## 7. Open gaps and owner task

| Gap (source) | Owner task | Note |
|---|---|---|
| Permissive root admission in LKW; side-effect rule only for `rag.ingest_document` (W1-03 section 3) | W2-03 | product policy change |
| Fabricated workspace id (W1-03 section 3) | W2-02 | |
| No live caller of `commit_authoritative_outcome`; finalization store without codecs (W1-03 section 3) | W2-06 | |
| Run budget persistence, deadline resolver, child ingress are `None` (W1-03 section 3) | W5-07 | |
| Recovery and capacity admission are `None` (W1-03 section 3) | W6-02, W8-01 | may need `execution/nexus_host_execution.py`, held by W2-02 and W2-03 |
| `post_run_governance` not bound (W1-03 section 3) | unassigned | orchestrator to assign |
| Bypass candidates (W1-03 section 4) | unassigned | orchestrator to assign or defer |
| Agents use `PrefixStubLLMAdapter` (W1-03 section 3) | W5-06 and phase B providers | |
| `PlanDelta` not applied (O-13) | W3-04 | |
| Council deliberation has no host call (O-18) | W4-05 | |
| `dispatch_recovery` has no implementation (W1-02 section 5) | W8-06 | |
| Self-Healing and ERI advisory not wired (W1-02 section 5) | W6-02 | |
| Process-local topology, approval and evidence stores (W1-02 section 5) | W7-05, W8-03 | AHI owner for AHI stores |

## 8. Phase B still has to

1. Independently review this table, the classes and the write sets.
2. Run the targeted tests of every candidate and verify behaviour of every reused surface.
3. Record the DEC-04, 05, 06, 13, 15, 18 decisions and accept the thresholds.
4. Run the baseline on the post-freeze SHA and derive the baseline-dependent thresholds.
