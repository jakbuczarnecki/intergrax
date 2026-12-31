Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-HW-A - LKW goal host (phase A candidate)

State: IMPLEMENTED for the durable accepted-goal source and its LKW wiring. Not qualified.
**LKW still cannot run a goal**: the product host is STRICT and composes no strict serving tenant binding.

## 1. What changes

| Part | Mechanism |
| --- | --- |
| Entry | `app.state.submit_goal(request, payload)` replaces `app.state.consume_goal`; no HTTP route is added |
| Boundary | `host/goal_submission.py`: `GoalConsumerAdapter` over `LocalWorkspaceTaskExecutor` (readiness, LKW task defaults, source-scope guard) |
| Actor | the user and tenant the request authentication verified; no local principal, header or payload value |
| `requires_human_submission` | `True`: no decision permits an automated producer to submit an LKW goal; relaxing it is a product decision |
| Seam | `create_local_workspace_backend_app(accepted_goal_source=, goal_criterion_recipes=)`, both empty by default |

A request without a goal takes the same path as before. `harness_host_runtime.py` is unchanged.

## 2. Accepted-goal source

`runtime/long_running/accepted_goal_store.py` (`DocumentAcceptedGoalStore`) keeps every revision in the existing
conditional document store, one record per tenant and goal, written by compare-and-set. It accepts only a human
submission of the goal's tenant; a repeated digest changes nothing; a stale or competing revision and a corrupt
record are refused. `LOCAL_WORKSPACE_ACCEPTED_GOALS_ENABLED` (default off) composes it in the host factory for the
host tenant, and the admitted `submit_goal` records the revision before the run. No criterion recipes are
composed: see section 3.

## 3. Receipts: not wired

`CitedReceiptProvider` needs an extractor of cited (reference, digest) pairs from the candidate result of the
verified agent. `ReceiptDigestResolver` needs an authoritative record read by reference, with tenant and
execution lineage, returning its digest. No implementation of `digest_of` exists in the repository, and the
LKW conversation-event and document-index receipts are not keyed by execution lineage. A criterion that needs
a receipt therefore stays unmet and the goal `incomplete`.

## 4. Limits

1. Every authenticated API-key principal counts as a user; the host cannot tell a person's key from a script's.
2. `human_submission_ref` is required but neither issued nor resolved by LKW.
3. A host without HTTP authentication cannot submit goals.
4. `workspace_id` is not checked against the managed workspace repository; reads stay tenant scoped.
5. With the setting on, the STRICT LKW host refuses to start (the guard in `harness_host_runtime.py` is
   unchanged). `StrictProductionServingExecutionTenantBinding` cannot be composed from LKW authorities:
   `authoritative_execution_tenant_id` has no `ServingRuntimeHandoff` to come from, and
   `control_plane_environment_tenant_id` has no production control-plane governance in the serving composition.
   The strict serving caller principal is also not bound by LKW HTTP. Reserved product decision.
6. The background worker composes no goal path.

## 5. Strict GCA host

`governed_contractor_application/host/factory.py` composes the same store, adapter and recorder over its
resolved serving binding (`GOVERNED_CONTRACTOR_ACCEPTED_GOALS_ENABLED`, default off, `app.state.submit_goal`,
no HTTP route). The tenant comes from the binding; startup refuses the setting without one. The
never-verified-without-a-receipt-owner case is checked on this host: the agent runs and the criterion is refused
`no_verifier`.

A goal run on this host does not end completed:

- `runtime/nexus/nexus_loop.py` passes `agent_id=task.agent_id or ""` to post-run governance; a goal task names
  no agent, so `runtime/governance/post_run_governance_binding.py` fails the run (`blank agent_id`), and the
  refusal reason is replaced by that error. Which agent a goal run is judged under is a contract decision.
- The only agent requires `external_work.*` task metadata, which the goal contract does not carry.

## 6. Open

| Item | State |
| --- | --- |
| Strict serving tenant binding for LKW | reserved decision |
| Agent identity of a goal run for post-run governance | decision |
| Receipt owner, real oracle-backed adoption run | not done |

Rollback: turn the setting off or revert; accepted-goal records stay in the document store.
