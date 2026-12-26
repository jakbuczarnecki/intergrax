Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# II-W2-01 - Goal and success criteria contract (IIS-W2-01)

**State:** candidate prepared in phase A. Not accepted, not verified, not qualification. The tests are written and not run.

- Base: `30ed3ecd29` (branch `ii-integration`). Paths and lines refer to it.
- Module: `intergrax/contracts/accepted_goal.py` (`M`). Tests: `tests/unit/contracts/test_accepted_goal.py` (`T`).
- Wiring: **none**. No host, admission path or store constructs or reads `AcceptedGoal`.

## 1. Field mapping

| Field in `AcceptedGoal` | Existing type | Decision and reason |
|---|---|---|
| `goal_id` (`goal_<32 hex>`) | `WorkerGoalId` (`wgoal_`), `TaskId`, `RunId`, `ExecutionId` | New `AcceptedGoalId`: a goal is neither a durable AW goal nor an execution attempt. No goal run id |
| `tenant_id` | plain `str` in `ActorIdentity`, `DecisionIdentity` | Reused as non-empty text; value comes from admission |
| `revision`, `parent` | `autonomous_work/revision.py:26` `Revision` | Not reused: it starts at 0, has no parent and is AW-owned. `int >= 1` plus `GoalRevisionRef(goal_id, revision, digest)` |
| `objective` | `WorkerGoal.objective`, objective strings (overlap O-26) | Same shape (non-empty text); no shared type exists |
| `success_criteria` | `NexusPlan.validation_criteria` (`task_planner.py:38`, `list[str]`), `SuccessCriteriaRef` | New typed `GoalSuccessCriterion`: neither has an id, a mandatory flag or a verification pointer |
| `verification_stage_kind` | `decision_verification.py:22` `VerificationStageKind` | Reused. No verifier, registry or verdict is added |
| `verification_ref`, `evidence_expectation` | none | Opaque reference to the product-owned check or oracle; evidence described as text |
| `constraints` | none typed | Unordered set of statements |
| `scope_refs` | `DecisionScope` (decision authority scope) | Not reused: different concern. Opaque references |
| `input_refs` | context references (II-OPR-01 element 4) | Opaque references; Context Engineering owns the content |
| `budget_ref` | `run_budget.py:20` `RunBudget`, execution budget ledger (O-06) | Required reference only. No limits copied, no second budget |
| `policy_refs` | Governance records | References for capability restriction and autonomy envelope. No permission in the goal |
| `accepted_by_kind`, `accepted_by_actor_id` | `actor_identity.py:18` `ActorIdentity` | `ActorKind` reused. The model is not embedded: it carries `permission_scopes` |
| `accepted_at`, `change_authority_ref` | none | Aware UTC time; reference required when criteria change |
| `digest` | `canonical_payload_hash.stable_payload_hash` | Reused. Computed, never stored in the object; covers every field |

II-OPR-01 elements not carried here: principal admission record and invocation (W2-02), progress access (W2-04), wait, cancel, resume (Execution lifecycle), outcome and typed non-success (verification and disposition owners).

## 2. Rules

| Rule | Behaviour |
|---|---|
| Order | Criteria sorted by id; other collections sorted; repeated entries rejected |
| Duplicate / conflict | Same id or same statement (case and spacing ignored): identical terms = duplicate, different = conflict. Contradiction of meaning between different statements is **not** detected |
| Revision | `revise_accepted_goal`: same id and tenant, `expected_revision` equals current, something changes; criteria change needs `authority_ref` |
| Authority | Only presence and form are checked. Validity is Governance's decision (W2-03) |
| Limit | Constructor and decoder check one revision. They cannot see the parent content, so a decoded revision > 1 does not prove a legal transition. A store (W2-05) accepts a new revision only as the result of `revise_accepted_goal` |
| Digest | Detects change against a declared value. It is not a signature and proves no origin |

## 3. Version compatibility

| Case | Result |
|---|---|
| `schema_version == 1` | Accepted |
| Any other value or type | `UnknownGoalSchemaVersionError`, checked before the field set |
| Unknown or missing field (also nested) | `UnknownGoalFieldError` / `MissingGoalFieldError`; no defaults on decode |
| Any field added, removed or re-interpreted, or a digest input changed | New `schema_version` with an explicit decoder for each supported version; old digests stay valid for their version |
| New `ActorKind` value | Older readers reject it (`InvalidGoalFieldError`) |

## 4. Validation fixtures (in `T`, not run)

| Fixture | Test |
|---|---|
| Round trip, revision round trip | `test_wire_round_trip_preserves_every_field_and_digest`, `test_round_trip_of_a_revision_keeps_parent_and_authority` |
| Digest stability and sensitivity, immutability | `test_digest_ignores_ordering_without_meaning_and_timezone_notation`, `test_digest_changes_with_content`, `test_goal_is_immutable` |
| Duplicate, conflict, no mandatory criterion | `test_duplicate_criteria_are_rejected`, `test_conflicting_criteria_are_rejected`, `test_at_least_one_mandatory_criterion_is_required` |
| Ill-formed field | `test_ill_formed_fields_are_rejected`, `test_ill_formed_authority_reference_is_rejected` |
| Next revision; stale, tenant, identity | `test_revision_is_next_links_parent_and_leaves_current_untouched`, `test_stale_expected_revision_is_rejected`, `test_tenant_mismatch_is_rejected`, `test_changed_goal_id_is_rejected` |
| Criteria without authority, empty change | `test_criterion_change_without_authority_is_rejected`, `test_revision_without_content_change_is_rejected` |
| Silent mutation, tampered digest | `test_silent_mutation_of_wire_content_is_detected`, `test_tampered_digest_is_rejected` |
| Unknown version, unknown and missing field | `test_unknown_schema_version_is_rejected`, `test_unknown_wire_field_is_rejected`, `test_missing_wire_field_is_rejected` |

## 5. Autonomous Work

`WorkerGoal` (`autonomous_work/goal.py:47`) is unchanged and this contract does not import it. An AW goal is durable and may lead to many executions. AW keeps the link on its side: for each dispatch it composes or selects an accepted revision (resolving its `SuccessCriteriaRef` into typed criteria) and records `GoalRevisionRef` next to the `WorkerGoalId` and AW `Revision` already carried by `WorkerExecutionDispatchRequest` (`execution_dispatch.py:158-159`). Adding that field is a later AW change; the execution goal holds no back-reference and AW status never moves into it.

## 6. Consumers

| Task | Uses | Must not |
|---|---|---|
| W2-02 binding | Carries `revision_ref` with the admitted execution; checks tenant against admission | Use `goal_id` as `ExecutionId`; add a goal run id |
| W2-03 authorization and budget | Resolves `budget_ref` and `policy_refs` at admission; decides `change_authority_ref` | Treat a reference as a grant |
| W2-04 progress | Projects per `criterion_id` from execution facts and evidence, naming the revision | Write status back into the goal |
| W2-05 checkpoint | Stores `to_wire()`, restores with `accepted_goal_from_wire`, enforces the chain (section 2) | Accept a digest mismatch or unknown version |
| W3-02 plan repair | Reads criteria and constraints as fixed input of plan validation | Revise the goal to make a plan valid |
| W3-04 dependency revision | Binds a plan revision to `revision_ref` | Change criteria |
| W6-06 completeness | Evaluates every criterion with its stage kind and reference against one `revision_ref`; all mandatory must be met | Accept an executor declaration; reuse evidence of a superseded revision unchecked |

## 7. Phase B must

- Run `T`, the typing ratchet tests and the architecture gates; get an independent review of the contract (IIS-W2-01 acceptance).
- Run a type checker on `M`: `mypy` is not installed in the repository environment.
- Confirm the X-01 field mapping and the choices "budget_ref required" and "criteria-only authority" (objective, scope, budget and policy changes create a new revision without an authority reference).
- Prove the wiring through W2-02 to W2-05; nothing here shows behaviour on a runtime path.
