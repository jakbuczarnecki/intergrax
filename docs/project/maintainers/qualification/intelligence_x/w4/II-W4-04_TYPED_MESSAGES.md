# II-W4-04 Typed questions, answers, critique and handoff references

State: candidate prepared in phase A. Base `cb64a33f42` (merge of `ii-integration` and `ii-w2-01-goal-contract`). No test was run.

## 1. What exists

| Concern | Where |
|---|---|
| Contract: 4 kinds, sender, recipient, tenant, execution, correlation, causation, accepted revision, position, bounded data content | `intergrax/contracts/agent_message.py` (`AgentMessage`, `AgentMessageRefusal`) |
| Admission and routing | `intergrax/runtime/nexus/handoff/coordinator.py` (`HandoffCoordinator.route_message`) |
| Persistence and delivery | `ContextManager.append_message` (version-checked), `ContextManager.messages_for`; one added field `SharedTaskContext.messages` |
| Recipient scope | `ContextManager.apply_to_task` removes messages from the shared dump handed to an agent |

Wired into the graph run (IIS-HW-K, section 3). Behaviour proven: no.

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

## 3. Graph run wiring (IIS-HW-K)

| Step | How |
|---|---|
| Producer | Key `agent_messages` (`AcpStructuredDataKey.AGENT_MESSAGES`): a list of `kind`, `recipient_agent_id`, `correlation_id`, `content`, optional `causation_id` (default: the node) and `handoff_id`; any other field is refused. Typed-session (ACP) author: put it in the output dict of the final step (`StepOutcome.complete(output=...)`, pattern agents: the dict `act` returns); it is moved from `output` to `structured_data`. Step-protocol (UAEP) author: put it in `StepOutput.data` of the last step. Copied unchanged, the router alone validates. `GraphExecutor` takes it off the result before any sharing |
| Call site | `GraphExecutor._route_agent_messages`, after the node ends `COMPLETED` (handoff included), through `handoff/agent_message_routing.py` |
| Runtime facts | Sender is the agent that was run, execution is the execution-tree root (kept across a resume), revision is `GoalRunBinding.current_goal_ref()`, position is next in the log |
| Delivery | `ContextManager` adds the node agent's messages of the accepted revision as JSON lines under a heading that calls them data, inside the context budget, on both assembly paths |
| Replay | Message id derives from execution, node, revision and index, so a replayed node is refused `replayed` |
| Refusals | `node.metadata["agent_message_refusals"]`: index and reason, no content. Adds `no_accepted_goal`, `message_limit_exceeded`, `malformed_message` (`AgentMessageRouteRefusal`; the message contract is unchanged) |
| Log bound | `MAX_AGENT_MESSAGES_PER_TASK` = 64; no run budget counts messages |

## 3a. Limits and open items

| Item | State |
|---|---|
| Timing | A recipient sees a message only in a node that starts after the sender completed; nothing schedules a node because of a message. A handoff target runs before its sender's messages are routed |
| Substitution | A substitute agent is on no graph node, so what it sends is refused `foreign_sender`; it is told the messages of the node's role |
| Node revision | A rerun of an accepted node cannot replace what it already sent |
| Own text | What an agent repeats in its summary, answer or artifacts is its ordinary output and reaches dependent nodes; only the key is withheld |
| Private copies | The agent's own checkpoint, session state and the UAEP runtime checkpoint of a paused run can keep the step output with the key |
| Refusal visibility | No event type or trace payload is typed for it; the record is on the node only |
| Visibility | `Task.metadata` still holds the whole log; recipient scope is enforced on `messages_for` and the agent task copy, not against code that reads the original task |
| Resume | Delivery after a resume depends on the checkpoint restoring the shared task context; not verified |
| Concurrency | `append_message` checks the shared-context version in process; cross-process atomicity is that of `Task` persistence, unknown |
| Answers | More than one distinct answer to a question is admitted |

## 4. Phase B must run

| What |
|---|
| `tests/unit/runtime/nexus/handoff/` (incl. new `test_agent_messages_iis_w4_04.py`), `tests/unit/runtime/nexus/execution/test_iis_hw_k_agent_messages_in_graph.py` |
| Context manager and shared-task-context tests (new `messages` field in dumps), contract census, compat_x inventory |
| Lifecycle and replay/ordering trace through a wired host; independent review |

## Boundary tests (local, diagnostic only)

`tests/unit/runtime/nexus/handoff/test_iis_w4_04_no_direct_tool_execution.py` (source gate over the exchange modules).
