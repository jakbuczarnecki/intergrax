Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W2-02 Goal-to-Execution binding (candidate, phase A)

Code is written and statically checked; no test was run. Behaviour is not proven. Line numbers refer to the
commit that adds this note (base `4d509c0c1b`). `rt/` = `intergrax/runtime/`.

## 1. Binding

| Point | Where | Note |
|---|---|---|
| Carrier | `rt/task/task.py:78` `Task.accepted_goal_ref: GoalRevisionRef \| None` | survives checkpoint `Task` snapshots; no goal-run id, no new identity |
| Admission check | `rt/execution/host_task.py:673-700`, called at `:739-742` | before revision admission, capacity, registry and launcher; covers launch and restore paths |
| Admitted tenant | `rt/execution/host_task.py:839`, `:867` | admitted governance tenant must equal the Task tenant |
| Root binding | `rt/execution/runtime.py:379-387` | value captured at admission, passed per task (`host_task.py:670`) |
| Child inheritance | `rt/execution/child.py:153`, `:281-294` | `ChildExecutionRunner.execute` has no goal or parent parameter |
| Module | `rt/execution/authority/goal_binding.py` | refusal enum, `AcceptedGoalSource` port, context binding |

Accessor for other tasks: `peek_active_goal_ref()` (reference) and `peek_active_goal_binding()`
(`goal_ref`, `execution_id`, `parent_execution_id`) from
`intergrax.runtime.execution.authority.goal_binding`. Outside an execution use `Task.accepted_goal_ref`.

`ExecutionRequest` is unchanged: it is defined in `intergrax/contracts/execution_request.py` (frozen
contract, outside scope); `rt/execution/request.py` only re-exports it.

## 2. Typed refusals (`GoalAdmissionRefusal`)

| Reason | When |
|---|---|
| `accepted_goal_unavailable` | no source composed, or the source returns no goal |
| `tenant_mismatch` | goal tenant or admitted tenant differs from the Task tenant |
| `goal_identity_mismatch` | source returned another goal |
| `stale_revision` / `unknown_revision` | reference older / newer than the current revision |
| `digest_mismatch` | same revision, other content |
| `goal_reference_mismatch` | resume drops or replaces the checkpointed reference; nested root names another one |
| `competing_execution_identity` | second root claims the already bound reference |
| `parent_identity_mismatch` | active execution id differs from the id the goal is bound to |

Host refusal returns a FAILED `TaskResult` with `metadata["goal_admission_refusal"]`; the runtime and child
checks raise `GoalAdmissionRefusedError(reason)`. A goal revised during an execution is not re-checked for
its children; resume after a revision is refused as stale.

## 3. Child authority checkpoint

| Claim | Code path |
|---|---|
| Resolution is causal | `child.py:155-161` -> `child.py:264` (`authority=child_authority`) -> `rt/execution/boundary.py:114` binds it -> next child reads it at `child.py:151` |
| Immediate parent | the parent of a grandchild is the child's bound authority (same path) |
| `None` vs empty | `authority/policy.py:57` `None` inherits unchanged; `()` delegates and yields no scopes |
| Default | `child.py:131` `DefaultStrictAuthorityPolicy`; unchanged |

Gaps, recorded, not changed:

1. **Configured policy does not reach all child paths.** Graph nodes get it
   (`rt/nexus/execution/graph_executor.py:297-304`); `rt/execution/execution_work_port.py:79-85` and `:150`
   and `rt/execution/catalog_tool_child_work_port.py:100-106` build `ChildExecutionRunner` without
   `authority_policy`, so they apply the default even when `RuntimeConfig` configures another one.
   Outside write scope. Fix: pass the resolved policy through those three constructors.
2. **A custom policy may widen authority.** `child.py` does not compare the resolution with the parent, and
   `tests/unit/runtime/execution/authority/test_child_execution_authority_policy.py` relies on a policy
   granting a scope the parent lacks. The spec negative oracle "forged resolution" is therefore not met.
   Proposal: decide whether a policy may only narrow; if so reject a wider resolution at `child.py:161`.

## 4. W1-03 authority gaps and what they mean here

- Root authority admission is permissive even in STRICT (`AllowingRuntimeExecutionPolicyAdmission`), and the
  restore path calls `Execution` without the launcher admission (`host_task.py:841`). The binding therefore
  proves which goal revision an execution works for, not that the principal may pursue it.
- Workspace identity is fabricated from the tenant when metadata has no `workspace_id`. `AcceptedGoal` has
  no workspace field, so the binding adds no workspace isolation.
- Proposal (for W2-03, needs a frozen-contract decision): add `goal_ref` to
  `RootExecutionAuthorityAdmissionRequest` so Governance decides on `policy_refs` and `budget_ref`; require
  STRICT hosts to compose `strict_production_serving_execution_tenant_binding` and refuse a goal-bound root
  without a real `workspace_id`; route restore through the same admission. Nothing is tightened now.

## 5. Trace and remaining wiring

| Need | State | Owner |
|---|---|---|
| Root trace | `TaskResult.metadata["goal_admission"]`: goal id, revision, digest, execution id, parent `None` | done here; on the result, not a durable event |
| Child trace | only the live binding; lineage records hold execution and parent ids without the goal | see below |
| Events | `TaskLifecyclePayloadV1` (`rt/events/payloads/canonical.py:275`) needs `goal_id`, `goal_revision`, `goal_digest`; stamp from `peek_active_goal_binding()` | W4-04 (payloads) |
| Lineage | `ExecutionLineageAdmissionRecord` (`intergrax/contracts/execution_lineage.py:99`) needs an optional goal reference | contract decision |
| Goal source | `rt/execution/nexus_host_execution.py:58` composes none, so every host refuses a goal-bound Task (fail closed) | host composition task |
| Other root entry | `rt/execution/orchestration.py:286-315` ignores `Task.accepted_goal_ref`: no check, no binding | must reuse the same check |
| Envelope intake | `Task.to_envelope` / `from_envelope` do not carry the reference | contract decision |

A nested root without a goal (compensation) runs unbound: it is not a child and does not inherit the goal.

## 6. Phase B

Run `tests/unit/runtime/execution/test_goal_execution_binding.py` and
`tests/unit/runtime/execution/authority/`, host task and child execution suites, and confirm: restore with
and without a goal, checkpoint `Task` schema compatibility, and the arch-freeze manifest check, which already
fails on base `4d509c0c1b` for `layer_manifest.json` and `contract_manifest.json`. mypy is not installed.

## Boundary tests (local, diagnostic only)

`tests/unit/runtime/execution/test_iis_w2_02_no_direct_child_path.py` (source gate: no child path around `ChildExecutionRunner`) and `authority/test_iis_w2_03_admission_boundary.py` (admitted child carries the resolution; child without admitted authority refused).

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w4_02_hosted_delegation.py` reads the lineage of a run of the shipped host: one admitted root, two distinct children of it. Graph node children are siblings under the root, not under the declaring node.
