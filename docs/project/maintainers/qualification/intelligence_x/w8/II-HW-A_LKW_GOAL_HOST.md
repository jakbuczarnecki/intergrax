Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-HW-A - LKW goal host (phase A candidate)

State: candidate prepared in phase A on `fa1985a4ca` plus IIS-W8-07 (`ddc4ed816d`). No test was run.
**LKW still cannot verify a goal**: it has no accepted-goal source. Not qualified.

## 1. What changes

| Part | Mechanism |
| --- | --- |
| Entry | `app.state.submit_goal(request, payload)` replaces `app.state.consume_goal`; no HTTP route is added |
| Boundary | `host/goal_submission.py`: `GoalConsumerAdapter` over `LocalWorkspaceTaskExecutor` (readiness, LKW task defaults, source-scope guard) |
| Actor | the user and tenant the request authentication verified; no local principal, header or payload value |
| `requires_human_submission` | `True`: no decision permits an automated producer to submit an LKW goal; relaxing it is a product decision |
| Seam | `create_local_workspace_backend_app(accepted_goal_source=, goal_criterion_recipes=)`, both empty by default |

A request without a goal takes the same path as before. `harness_host_runtime.py` is unchanged.

## 2. Accepted-goal source: missing

No durable source fits. `CheckpointAcceptedGoalSource` is bound to one tenant task and reads a goal that
`record_accepted_goal` attaches to an existing checkpoint of that task, so it cannot answer for a goal before
its first run, and there is no lookup by goal id. **Missing: a durable owner that records an accepted revision
and answers `load_current_accepted_goal(tenant_id, goal_id)`.** No store is added here. Without it admission
refuses with `accepted_goal_unavailable`.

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
5. A STRICT host that is given a goal source fails at build: it composes no strict serving tenant binding
   (reserved product decision, unchanged).
6. The background worker composes no goal path.

## 5. Phase B

| Run or confirm | Note |
| --- | --- |
| `tests/unit/applications/local_workspace_application/test_iis_hw_a_lkw_goal_host.py` | written, never run |
| LKW host and factory test files | factory signature and app state changed |
| Goal owner, receipt owner, real oracle-backed adoption run | not done |

Rollback: revert the commit; no stored data or schema changes.
