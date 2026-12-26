# IIS-W2-03 - Goal authorization and budget (phase A candidate)

State: candidate prepared in phase A. No test was executed; nothing here is accepted or qualified.
Base: `379e8404b3` (W2-02 `478a071e1d` plus `ii-bundle-03` and `ii-w5-07-budget`). Prefix `rx/` = `intergrax/runtime/execution/`.

## Changed

| Gap | Change | Where |
| --- | --- | --- |
| Internal root entry skipped the goal check | `execute_root_task` applies the goal check, binds `goal_ref`, records admission evidence; optional `accepted_goal_source` | `rx/orchestration.py`, `rx/authority/goal_admission.py` |
| Child policy could widen | every resolution is checked against the immediate parent and its own delegation evidence, before mint and grant | `rx/authority/narrowing.py`, `rx/child.py` |
| Ports dropped the configured policy | `authority_policy` accepted by the three work ports and their factories | `rx/execution_work_port.py`, `rx/catalog_tool_child_work_port.py` |
| Goal root without a workspace | refused (`workspace_unavailable`); goal-less roots unchanged | `rx/authority/goal_admission.py`, `rx/nexus_host_execution.py`, `rx/orchestration.py` |
| Reservation could leak after grant | everything after the grant is guarded; a failed release is attached as a note to the original error | `rx/child.py` |
| No way to compose the goal source | optional `accepted_goal_source` on the harness host; STRICT refuses it without the strict serving tenant binding | `intergrax/applications/_shared/harness_host_runtime.py`, `rx/authority/goal_source_composition.py` |

Elevated path `rx/authority/policy.py`: not changed. The bound lives in the new `rx/authority/narrowing.py`.
No ADR or contract found that permits widening; `ADR-AW-001.md:145` states authority may never self-expand.

## Behaviour notes

- A child that requests no budget shares the parent pool (`DefaultSharedPoolBudgetPolicy`, mode SHARED); it gets no reservation of its own.
- Adapted test: `test_child_runner_uses_injected_custom_policy` relied on widening (`plugin-scope` under `read, write, delete`); the custom policy now returns `read`.
- No goal store exists (W2-05): without a source every goal-bound task stays refused.

## Open - outside the write scope

| Item | Needed edit |
| --- | --- |
| Restore bypasses root authority admission (`rx/host_task.py:819`) | run the restore branch through `RootExecutionAuthorityAdmissionPort` |
| Duplicate goal check (`rx/host_task.py:512`, `:527`, `:673`) | delegate to `rx/authority/goal_admission.py` and delete the three copies |
| Admission request has no goal field | add `goal_ref` to `RootExecutionAuthorityAdmissionRequest` (contracts) and `default_root_execution_launcher.py` |
| Port callers pass no configured policy | `production_catalog_tool_child_execution_wiring.py:59`, `production_delegated_subtask_child_execution_wiring.py:57` and their callers (`mcp_server_engine.py`, `production_agent_capability_runtime.py`); until then they use the strict default, not a configured stricter policy |
| LKW STRICT host composes no strict tenant binding | it has no `ServingRuntimeHandoff`; composing one needs a product decision on its caller principal for background work |

## Proposals only (side-effect rules for user principals; no LKW file changed)

- No allow rule was added to `product.yaml` or `indexing_governance.py`: any such rule grants what is refused today.
- Tightening candidates, each able to refuse work that runs today: guarded execution for the background worker (`background_worker_factory.py`); Execution admission for managed-workspace purge (`knowledge_materialization_purge.py`); moving ask model calls and live connector reads inside Execution (`ask_service.py`, `hybrid_ask_service.py`, `hybrid_ask_execution.py`).

## Phase B

- Run `tests/unit/runtime/execution/authority/`, `tests/unit/runtime/execution/test_goal_execution_binding.py`, the EE-B3 child authority gates, the UE-8P2 composition tests and the host governance admission gates.
- Type check; architecture gates for the new modules.
