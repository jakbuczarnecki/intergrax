# ADR-DECISION-002: Host-executed bounded revision at GRAPH_FINAL

| Field | Value |
|-------|-------|
| **Status** | **Accepted** (Operator, 2026-12-08, option A) |
| **Date** | 2026-12-08 |
| **Deciders** | Operator |
| **Related** | [`ADR-DECISION-001`](../2026-09-14/ADR-DECISION-001.md) · [`DECISION_SYSTEM`](../../../../architecture/DECISION_SYSTEM.md) |

## Context

A `CHALLENGED` verification with remaining revision budget made the GRAPH_FINAL gate return `ALLOWED`, but no host executed the revision, so the run ended blocked. The revision contracts (policy, authorization, lineage, lifecycle `VERIFICATION -> REVISION -> VERIFICATION`) existed without an executor.

## Decision

The graph host executes the revision that the gate authorizes.

- While the gate returns `ALLOWED`, the host re-runs the **single producer node** and submits its result as Decision Version `n+1`: same `decision_id`, parent lineage on version `n`.
- Only the gate decides. The full verification pipeline runs on every version. Only the final flow result is exposed.
- The producer receives a typed `DecisionRevisionBrief` in request metadata (key `decision_revision.v1`, read with `decision_revision_brief_from_metadata`).
- Revision is not retry: it has its own budget (`DecisionProfile.flow.max_revisions`, default 0). Approvals bound to version `n` do not carry over.
- Cancellation and `NEEDS_INPUT` are checked after every re-run.
- The revision state is stored on `RuntimeCheckpoint.decision_revision`. Resume restores the count; a changed ceiling or a graph without the producer node fails closed.
- When `max_revisions > 0`, each verification is published as a `VALIDATION_PASSED` / `VALIDATION_FAILED` runtime event with payload key `decision_verification.v1` (`decision_id`, `version`, `parent_version`, `revision_number`, `disposition`, `challenges`).
- Hosts add their own verification stages with the `verification_stages` argument of `compose_application_decision`, `wire_application_decision` and `build_scenario_runtime_from_environment`; a duplicate stage kind is rejected.

The host fails closed (no revision, the challenge blocks the run) when there is not exactly one re-runnable producer node: several sinks, an evaluator loop node, an ACP session task, or a revision state that cannot be persisted.

## Consequences

- **Behaviour change:** hosts with `max_revisions > 0` change from fail to re-run. `max_revisions = 0` is unchanged.
- A re-run executes the producer again, including tool invocations. Side-effect tools that reuse an idempotency key are deduplicated by design.
- The revision state is durable across pauses. The platform has no mid-run durable checkpoint, so it is not durable across a process crash.

## Out of scope

Revision at `UAEP_STEP`, multi-node replanning, adjudication, general Nexus Decision-checkpoint persistence, retiring the evaluator loop.
