# II-W4-02 Delegation and responsibility hierarchy

Status: candidate prepared in phase A. Base: `ii-bundle-06` plus merge of `14674816bf` (`a42f31ef6c`). Tests have since been run locally as diagnostics on the integration branch, which is not acceptance.

## Mapping (one request model, one admission)

| Element | Where | State |
|---------|-------|-------|
| Delegation request | `contracts/delegation.py` `DelegationSpec` on `PlanStep`/`ExecutionNode` | wired (existing) |
| Topology check: declared parent node is a dependency, parent run is the active one, child agent is the node agent | `delegation_topology_error` | code exists, not wired |
| Admission of every graph child | `runtime/execution/child.py` `ChildExecutionRunner.execute` | wired (existing) |
| Authority policy before admission; default `DefaultStrictAuthorityPolicy`; unusable instance refused, unknown configured id fails in `resolve_execution_authority_policy` | `child.py`, `authority/registry.py` | wired |
| Narrowing against the active parent execution | `authority/narrowing.py` `require_narrowing_resolution` | wired (W2-03) |
| Resolution bound to this request and parent: evidence required for an explicit request, same requested scopes, same parent scopes, no scope beyond the request; no evidence without a request | `child.py` `_require_resolution_of_this_request` | wired |
| Parent identity taken only from the active execution; no caller parameter | `child.py` | wired (existing) |
| Budget: reservation from the delegation, including `max_cost_micros` | `DelegationSpec.requested_budget` | code exists, host passes calls only |
| Cancelled child: `close_execution`, then release | `child.py` | wired |

`requested_permission_scopes=None` (not stated) inherits the parent without evidence; `()` grants nothing. `DelegationSpec.permission_scopes` defaults to `()`, so a declared delegation that names no scope grants none; this is unchanged.

## Calls needed in `runtime/nexus/execution/graph_executor.py` (owned by another task)

- In the block that builds `requested_budget` before `self._child_runner.execute`: `requested_budget = node.delegation.requested_budget()` (today `max_cost_micros` is not passed).
- In `_validate_delegation_constraints`, after the `node.delegation is None` return: `if error := delegation_topology_error(delegation, node_id=node.node_id, node_agent_id=node.agent_id, depends_on=tuple(node.depends_on), run_id=str(self._require_run_id())): return error`. `tests/integration/runtime/test_graph_executor_delegation.py` declares `parent_run_id="parent-run"` and has to use the active run id then.

## Delegation graph and denied cases from existing records

| Fact | Source | Durable |
|------|--------|---------|
| Parent and child execution ids of admitted children | execution lineage persistence, execution tree in the checkpoint | only with a durable lineage or checkpoint store |
| Planned delegation edges | plan steps and graph nodes | with the checkpoint |
| Granted scopes | node metadata `effective_delegation_authority`, delegation-granted runtime event | event: with a durable event store |
| Denied by authority | failed node result `errors` | only as long as the result |
| Denied by depth or budget check | node result from `graph_executor.py` | same |

Not recorded anywhere: the policy identity, the request and the resolution of a denied case, and a denial event or lineage row (the refusal precedes admission).

## Limits

- Graph nodes are sibling children of the graph execution. Authority is narrowed against that execution, not against the dependency node that declares the delegation; `resolve_parent_execution_authority_for_node` has no caller.
- The catalog-tool and delegated-subtask production ports take `authority_policy=None` unless the composition passes one, so a policy configured in `RuntimeConfig` is not shown to reach them.
- `subtask_contract.py` `to_delegation_spec` does not carry a cost limit (outside this write scope).
- Governance decisions are untouched and stay separate.

## Phase B

Run `tests/unit/runtime/nexus/execution/test_iis_w4_02_delegation.py`, `tests/unit/runtime/execution/authority/`, `tests/unit/runtime/architecture/test_ue_8p2r1_authority_policy_composition.py`, `tests/unit/runtime/execution/budget/`, `tests/integration/runtime/test_graph_executor_delegation.py`, and tests of delegated execution (custom policies without evidence are now refused for explicit requests). No composed-host trace exists.

## Boundary tests (local, diagnostic only)

`tests/unit/runtime/nexus/execution/test_iis_w4_02_delegated_child_record.py` (lineage record and carried resolution of a delegated graph node), `execution/test_iis_w2_02_no_direct_child_path.py` and `execution/authority/test_iis_w2_03_admission_boundary.py`.

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w4_02_hosted_delegation.py`: a real delegate of the shipped host holds only what its delegation grants. This is a composed-host trace of the graph path only.
