Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-07 - SFX and SEF consumer contract (phase A candidate)

State: candidate prepared in phase A on the merge of IIS-W2-06, IIS-W8-06 and IIS-W8-04. No test was run.
**No host registers a consumer**, so no product path changes. No real oracle-backed adoption run exists;
those belong to phase B. Not qualified.

## 1. Contract

| Part | Mechanism |
| --- | --- |
| Request | `GoalConsumptionRequest`: accepted goal (product-owned criteria), message, user, workspace, `human_submission_ref` |
| Admission | refusal at the boundary raises `GoalSubmissionRefusedError(reason)`; refusal by Execution is status `refused` |
| Progress and outcome | `GoalConsumptionResult`: verified and unmet criteria, evidence refs, plan, cost, status, stop reason |
| Adapter | `applications/_shared/goal_consumer_adapter.py`: submitter check, then `consume_goal`; no run path, store or verifier |
| Consumer registration | `GoalConsumer(consumer_id, requires_human_submission=True)`, set by the host, not by the payload |

HO-2 ("Only a human submits an intent; SFX never auto-submits"): where the registration requires it, the
host-authenticated actor must be a user, the reference must be present and `user_id` must be that actor.

## 2. Compatibility matrix

| Payload | Result |
| --- | --- |
| Revision 2 (current), exact field set, goal schema 1 | accepted |
| Revision 1 (IIS-W2-06 field set, no revision key), consumer without human rule | accepted, same goal ref |
| Revision 1, consumer with human rule | refused `human_submission_required`; no reference is invented |
| Any other `contract_revision`, or a non-integer one | refused `unknown_contract_revision` |
| Missing or extra field, wrong type, changed goal content, unknown goal schema | refused `incompatible_payload` |

IIS-W2-06 defined a Python type and no wire form; the revision 1 wire form is defined here from its fields.
No stored revision 1 payload is known. The new dataclass field defaults to `None`, so existing callers compile.

## 3. Consumers

| Consumer | State |
| --- | --- |
| Reference adopters REF-II-01..REF-II-06 (specification A.8), in the test file | written, never run; one echo agent, own criterion and oracle each |
| SFX, SEF-X | not adopted, not imported; HO-2 is carried by the registration, their gates are unchanged |
| Autonomous Work (IIS-W8-06) | not connected; it dispatches by AW goal id and has no accepted goal reference |
| LKW (`app.state.submit_goal`) | authenticated human submission through this boundary (`host/goal_submission.py`) |

## 4. Limits and findings

1. The adapter cannot prove that a human acted: it trusts the host's `ActorIdentity`. The submission reference
   is not resolved against a record and can be reused.
2. `consume_goal` stays callable without the adapter; a host that must enforce HO-2 has to expose the adapter only.
3. The six adopters share one echo execution. They show one contract and one semantics, not the family
   capabilities (recovery, collaboration, persistence) and not the specified "real oracle-backed adoption runs".
4. No text of DEC-08 was found in the specification or W0/W1 records beyond the package row
   "DEC-08 (SFX/SEF findings)"; nothing was derived from it.
5. `user_id` and `workspace_id` are not bound to the accepted goal; consumers without the human rule may
   name a user other than the actor.

## 5. Phase B

| Run or confirm | Note |
| --- | --- |
| `tests/unit/applications/test_iis_w8_07_consumer_contract.py` | written, never run |
| IIS-W2-06 test files | shared contract changed |
| Six real oracle-backed adoption runs, boundary audit, COMPAT-X | not done |
| Host that registers a consumer | not done |

Rollback: revert the commit; no stored data or schema changes.
