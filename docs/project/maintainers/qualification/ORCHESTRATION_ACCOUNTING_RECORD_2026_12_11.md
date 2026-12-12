# Orchestration accounting record, 2026-12-11

Status: factual record, no fix applied (feature freeze: `scripts/hooks` and `scripts/governance` unchanged).
Campaign context: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md).

Sources, all read-only: the goal record `arch-freeze` in the git common directory, the hook log
`.tmp/session/autonomy/reconcile.jsonl`, the bounded task records under `.tmp/`, host metadata of the sessions
involved, and the code at `8794fa531`. Times are UTC. The goal record is live: values are as of the time named.
"Verified" means observed in these sources; "inferred" and "unverified" are marked.

## (a) AFS-W3G-09 blocked without a reason while its executor was alive

### Observed

- Item: `state` `blocked`, `attempts` 3, no reason field, `settled_by` the executor `a663eb22` at 06:59:39.
- Log, same executor:

| Time | Reconciling session | Change recorded |
|---|---|---|
| 06:18:29 | orchestrator `2a68f021` | `running`, executor observed |
| 06:41:02 | `9bd647de` | `ready`, "executor never started or vanished" |
| 06:41:58 | orchestrator `2a68f021` | `running`, executor observed again |
| 06:59:39 | `13f1c7f4` | `blocked`, "executor never started or vanished" |

- The executor was alive: its host record has no end marker and its transcript still moved at 07:25:34.
- 07:00:22: `free_slots` 5, `active` 0. 07:11:09: `free_slots` 2, `active` 3. Slot limit 6.
- `9bd647de` ran 06:40:39 to 06:41:26, matching the task `publish-1421` (06:40:36 to 06:41:26). `13f1c7f4` ran
  06:59:06 to 06:59:44, matching `publish-1541` (06:59:02 to 06:59:45). Both used the Haiku model and only Bash,
  as `publish-run` does. Neither had any sub-agent.
- Log times above are 2026-12-11. The same reconcile also requeued AFS-W2-06 at 06:41:02. A third session of this kind (`010d059b`, matching
  `publish-1516`) did the same to one item on the previous day.
- `attempts` is 3 but the log holds two requeues of this item. The source of the other increment is **unverified**.
- Reported by the orchestrator: the executor ended its turn several times to wait for its own background commands
  and was resumed. **Unverified** here, and the log shows no `SubagentStop` settlement of this item. The two logged
  requeues did not come from that.

### Cause in code

1. The publication session is a child process that inherits the parent environment: no `env=` is passed
   (`scripts/governance/igx_gov/review_run.py:58-69` and `:115-120`), and it loads project settings, so its hooks run
   (`igx_gov/publish_run.py:31-54`).
2. `session_aliases` joins `CLAUDE_CODE_SESSION_ID` and `CLAUDE_CODE_HOST_SESSION_ID` of the hook process
   (`scripts/hooks/igx_goal.py:148-151`). In the child that pairs its own id with the host id of the orchestrator, so
   `live_stop` treats the child as owner of the goal (`scripts/hooks/igx_reconcile.py:1438-1442`). The inheritance
   itself is **inferred** from this code and the log; the child environment was not captured.
3. The child lists its own sub-agents (`igx_reconcile.py:857-894`, `:1436`): there are none, but its transcript
   exists, so the view counts as observable. Every running item older than the grace is settled as vanished and
   `attempts` is incremented (`:1078-1090`, `:1036-1047`).
4. The third attempt blocks the item (`MAX_ATTEMPTS`, `:41`, `:1042`). The reason goes to the log only, not to the
   item (`:1036-1047`).
5. A blocked item is retried only when its input changes (`:197`); here there is none, so it stays blocked and is
   not rebound to its live executor (`_startable`, `:1001-1012`).
6. `active` lists `running` items only (`:224`, `:248`), but a slot is charged for every live executor of the
   session whether or not it holds an item (`free_slots`, `:1104-1125`). That the one slot missing
   in both samples is held by `a663eb22` is **inferred**.

Related, found by reading the code, **not observed**: a turn that ends above a harness background command is
recognised as still working only for `igx_bounded` task records (`:839-854`, `:1668`); otherwise `settle_agent`
counts it as a failed attempt (`:1677-1678`).

### Impact

A live executor is requeued or blocked by an unrelated publication. The item is then missing from `active` while
holding a slot, a second executor can be started on a requeued item, and the blocked state carries no explanation.
Dependents of the item are held back (see (b)).

### Workaround used

The orchestrator resumed the same agent (as reported by the orchestrator).

### Proposed fix, after the freeze

- Start `review-run` and `publish-run` children without the two session id variables, or with `IGX_GOAL_MODE=off`.
- In `observe`, settle "vanished" only from the view of the session that launched the executor: store its CLI
  session id in `producer` and compare.
- Store the reason of a requeue or block on the item, and log reconcile actions.
- Report live executors that hold no item next to `active`.

## (b) "dependency-blocked 0" with about 75 items waiting on `after`

### Observed

Record snapshot, replayed through `reconcile` on a copy (nothing written): 109 items, 23 `done`, 74 `ready`,
9 `blocked`, 3 `running`. 75 unfinished items have at least one `after` dependency that is not `done` (74 `ready`,
1 `blocked`). `schedule.dep_blocked` is empty, so the digest line prints `dependency-blocked 0`.

### Cause in code

- A `ready` item that depends on a `blocked`, `failed` or `blocked-by` item is reclassified as `blocked-by`,
  transitively (`scripts/hooks/igx_reconcile.py:220-223`). The scheduling loop then skips every item that is not
  `ready` (`:230-232`), before the dependency test that fills `dep_blocked` (`:233-235`). Such items appear in no
  list of the schedule. In the snapshot all 74 `ready` items are in this class.
- `dep_blocked` therefore counts only items waiting on unfinished dependencies that are not blocked.
- Separately, the stored list is cut to 20 entries (`:254`) and the printed number is the length of that list
  (`:356-363`), so it can never exceed 20.

### Impact

The diagnostics read as "nothing waits on a dependency" while most of the remaining work does, which hides that a
few blocked items hold the rest.

### Workaround used

The orchestrator computes dependencies from the `after` field of the record.

### Proposed fix, after the freeze

Report `blocked_by` as its own list (item and the blocking root), and publish uncapped counts next to the capped
lists.
