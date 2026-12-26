# II-W4-04 Typed questions, answers, critique and handoff references

State: candidate prepared in phase A. Base `cb64a33f42` (merge of `ii-integration` and `ii-w2-01-goal-contract`). No test was run.

## 1. What exists

| Concern | Where |
|---|---|
| Contract: 4 kinds, sender, recipient, tenant, execution, correlation, causation, accepted revision, position, bounded data content | `intergrax/contracts/agent_message.py` (`AgentMessage`, `AgentMessageRefusal`) |
| Admission and routing | `intergrax/runtime/nexus/handoff/coordinator.py` (`HandoffCoordinator.route_message`) |
| Persistence and delivery | `ContextManager.append_message` (version-checked), `ContextManager.messages_for`; one added field `SharedTaskContext.messages` |
| Recipient scope | `ContextManager.apply_to_task` removes messages from the shared dump handed to an agent |

Wired to a host: no. No production code calls `route_message` or `messages_for`. Behaviour proven: no.

## 2. Admission

| Rule | Refusal |
|---|---|
| Tenant equals the task tenant | `foreign_tenant` |
| Execution is the active one and the graph belongs to the task | `foreign_execution` |
| Sender is the producing agent, on a graph node, registered and routable | `foreign_sender` |
| Recipient is on a graph node, registered and routable | `foreign_recipient` |
| Revision equals the accepted `GoalRevisionRef` | `stale_revision` (same goal, older), else `foreign_revision` |
| Message id is new; body is new | `duplicate`, `replayed` |
| Position is the next one in the task log | `out_of_order` |
| Cause is a recorded message or a graph node | `unknown_cause` |
| Answer names a recorded question of the same execution, revision, correlation, with swapped parties | `answer_without_question` |
| Handoff reference names an applied handoff node with the same parties | `unknown_handoff` |
| No permission key or tool-request key at any depth of `content` | `permission_bearing_content`, `tool_request_content` |

Content is data: nothing executes it or derives a permission from it. The key check covers structured keys only; free text is not interpreted.

## 3. Limits and open items

| Item | State |
|---|---|
| Producer | A call site in `runtime/nexus/execution/graph_executor.py` and a way for an agent decision to emit a message are needed (owned by another task) |
| Trusted inputs | `execution_id`, `accepted_revision` and `from_agent_id` must be supplied by the runtime; who supplies the accepted revision depends on the W2 goal wiring |
| Delivery into agent context | `messages_for` is not read by context assembly |
| Visibility | `Task.metadata` still holds the whole log; recipient scope is enforced on `messages_for` and the agent task copy, not against code that reads the original task |
| Refusals | Raised as `AgentMessageRefusedError`; no event or durable record. No existing payload is typed for it |
| Concurrency | `append_message` checks the shared-context version in process; cross-process atomicity is that of `Task` persistence, unknown |
| Log bound | Each message is bounded; the number of messages per task is not (Budget owner) |
| Answers | More than one distinct answer to a question is admitted |

## 4. Phase B must run

| What |
|---|
| `tests/unit/runtime/nexus/handoff/` (incl. new `test_agent_messages_iis_w4_04.py`) |
| Context manager and shared-task-context tests (new `messages` field in dumps), contract census, compat_x inventory |
| Lifecycle and replay/ordering trace through a wired host; independent review |
