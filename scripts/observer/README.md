# Autonomy Observer (read-only diagnostics)

A local, deterministic Python process (stdlib only, no LLM, no server, no telemetry platform). It records how
autonomous campaigns (Goal Records under `<git common dir>/igx-goals/`) progress, stall, escalate and recover.
It is a **passive reader**: it never writes to Git, GitHub, Goal Records, hooks, agent configuration or
Claude Code settings, and it is not on any agent's execution path. Nothing in the orchestration engine
calls it or depends on it.

## Architecture

```text
 sources (read-only, shared-delete reads)         observer process (own data only)
 ───────────────────────────────────────         ──────────────────────────────────────────────
 igx-goals/<goal>.json, alloc.json  ──┐
 .tmp/session/autonomy/reconcile.jsonl ┤   tick every --interval s (default 15):
 Claude Code transcripts (+subagents) ─┤     stat-gated, cursor-based incremental reads
 Desktop session registry (whitelist) ─┼──►  collectors (obs_sources)  ──► events.jsonl  (dedup by id)
 live session processes (pid files)   ─┤                                ──► tokens.jsonl  (dedup by message)
 igx-worktree-ledger.jsonl            ─┤                                ──► snapshots.jsonl, state.json
 `gh pr list` (read-only, rate-limited)┘   manual CLI (mark/classify)   ──► manual.jsonl
                                           reports (obs_report)          ──► reports/*.md|json, export zip
```

- `obs_store.py`: event schema `igx-observer-event/1`, redaction, shared reads (Windows `FILE_SHARE_DELETE`,
  so `os.replace` by `igx_goal` is never blocked), atomic writes of the observer's own files, single-instance lock.
- `obs_sources.py`: one collector per source; every cursor (byte offset + head digest per file path) lives in
  `state.json`, so a restart resumes where it stopped and event ids are deterministic (no double counting).
- `obs_report.py`: metrics, incidents, comparisons, timelines. Pure functions of the stored data; reports can be
  generated while the daemon runs.
- `obs_lifecycle.py`: campaign phases, observed executor activity, operator-input categories, work provenance.
- `autonomy_observer.py`: CLI and daemon (detached, below-normal priority, stop file or signal).

Data lives outside versioned code, by default in `<main checkout>/.tmp/observer/<experiment>/` (`.tmp/` is
gitignored). `CURRENT` points at the active LIVE experiment, `CURRENT_HISTORICAL` at the last historical one.

## Modes

- **LIVE** (`start`): takes a clean baseline (all transcript/log cursors set to their end, current Goal Records
  recorded as `goal-baseline`), then records only what happens afterwards. Restart: `run --exp <name>`
  resumes from `state.json` without duplicates.
- **HISTORICAL** (`historical`): one pass over all existing records (optionally `--since`), in a separate
  experiment, so it is never mixed with a LIVE baseline.

New sessions, sub-sessions, compactions, owner (lease) changes and new worktrees are discovered on every pass.
A session is bound to a goal only by evidence: lease owner/sessions, reconcile log, `[goal <id>]` stop-hook
feedback, a goal command, or its parent session.

## Experiment isolation and campaign lifecycle

Start (or `reset`) before a campaign is launched; no reconciliation or Goal Record change is needed first.

- **BASELINE** (`goal-baseline`, plus any schedule written earlier) is reported and never counted.
- **CURRENT STATE**: phase and executors from the latest pass.
- **EXPERIMENT DELTA**: only events and token rows timestamped inside the window.

Each pass emits `lifecycle-state` when a goal's derived state changes: `awaiting-start`, `initialization`,
`recovery`, `executing`, `waiting` (resources/events), `waiting-operator`, `unconfirmed` (recorded running,
nothing observed), `stopped`, `finished`. A Goal Record says what is *recorded*; an executor is *observed* only
while its transcript was written within the last 5 minutes (and inside the experiment). The transcript is found
by the recorded executor id or by the orchestrator's `igx-implementer` spawn call naming the item. Each goal has its own
`active_work_start`; observer uptime is not campaign time.

Operator input: `initial-order`, `initial-resume` (before autonomous work of a campaign that was not running at
the baseline), `informational` (a question), `required`. Only `required` counts in HIC and dependency; all stay
on the timeline.

A goal that was open, not stopped and had running or finished work at the baseline is already under way: it is
never `awaiting-start` and operator input to it is not initial. A crash, reboot or sleep of the observer is not
campaign time: the open phase ends at the last observed pass.

Finished items: `done_before_experiment`; `recovered` (published before the window, or only reconciled);
`new_work` (observed start and an in-window merged PR); `undetermined` (origin not provable).

## Event format

One JSON object per line in `events.jsonl` (and `manual.jsonl` for manual entries):

`schema, id, exp, t, ts, observed_at, type, source, goal, session, item, before, after, cause, pr, sha,
reason (redacted excerpt), ref (file:line), confidence (fact|inferred), operator (none|confirmed|suspected|unknown),
phase, data`.

Incident `phase` values: `detected`, `blocked`, `escalated`, `intervention`, `unblocked`, `recovered` (plus
`delivered`). Incidents are chained per item (or session) by `build_incidents`; interventions are linked to the
next recovery signal on the same goal by `link_interventions` (with latency).

Event types: goal/item (`goal-baseline`, `item-state-change`, `item-added`, `item-removed`, field changes
`item-{pr,head,executor,deps,criteria,scope,attempts,block-reason}-change`, `lease-owner-change`, `lease-epoch-change`,
`schedule`, waits `wait-opened|state-change|removed` and `operator-wait-*`, `stop-decision`, `goal-missing`), executors (`executor-spawned`,
`executor-finished`, `executor-handback`, `executor-blocked`, `executor-settled`, `subagent-stop`,
`reservation-acquired|released|reclaimed`), escalation (`escalation`, `question-to-operator`,
`manual-merge-request`, `refusal-candidate`, `awaiting-operator`, `approval-request`), Operator
(`operator-message`, `operator-command`, `operator-resume`, `operator-stop`, `permission-decision`,
`operator-*` from `mark`), publication (`publish-attempt`, `publish-result`, `direct-merge-attempt`, `pr-*`),
reconciliation (`recovery-signal`, `hook-refusal`, `stop-hook-directive`, `compaction`, `goal-command`,
`goal-command-refused`), sessions (`session-observed`, `session-linked`, `session-process-start|end`,
`desktop-session-created`, `peer-message`, `app-notice`), observer (`experiment-start`, `observer-start|stop|gap`, `lifecycle-state`).

## Metrics (per goal; `basis` = fact | inferred | unavailable — never a silent zero)

| Metric | Unit | Computation |
|---|---|---|
| ttfi (Time To First Intervention) | s | first operator-confirmed intervention after the first autonomous act (dispatch, schedule, item change, reservation) minus that act; the launching order is excluded |
| hic (Human Intervention Count) | count | `required` operator interventions in the window, by type and category; `suspected` reported apart |
| autonomous_runtime | s | LIVE: time in `executing` + `waiting`; with initialization, recovery and operator-wait time apart. HISTORICAL: window minus time between an escalation and the next intervention |
| escalation_rate | escalations / delivered item | escalation-type events / deliveries (also per hour) |
| unnecessary_escalation_rate | ratio | escalations classified `unnecessary` / classified (only from `classify` verdicts; else unavailable) |
| autonomous_recovery_rate | ratio | incidents closed without an intervention / closed incidents |
| recovery_latency | s | blocked/detected → recovered per incident: n, median, p90, max, mean |
| executor_utilization | ratio | LIVE: observed executors / capacity, only while the campaign runs and every recorded executor is observed; otherwise unavailable. HISTORICAL: from `schedule` records (estimate) |
| idle_with_ready_work | s | time with no active executor while a free slot and a ready item exist |
| blockage_amplification | items per root | `blocked_by_total / len(blocked_roots)`, last value and max |
| sustained_throughput | items/h | deliveries / window hours, hourly series, items added/removed (denominator changes) |
| review_amplification | reviews / delivered item | reviewer sub-agent spawns / deliveries |
| human_intervention_dependency | ratio | deliveries with an intervention between the item's observed start and delivery (or naming the item/PR) / deliveries; `undetermined` when the start was not observed |
| publication, reconciliation | counts | publish attempts/results, manual merge requests, PR merges; stop decisions, recovery signals, reclaims, compactions, hook refusals |
| tokens | tokens, weighted | per role (orchestrator/executor/reviewer): input, cache read/write, output, requests; weighted like `scripts/governance/token_usage.py`; per delivered item |

Deliveries are `item-state-change → done` (fact); without observed transitions (HISTORICAL) merges of the goal's
PRs are used (inferred).

## Telemetry limits

- Goal Records hold only current state; changes between two passes collapse into one transition.
- HISTORICAL has no Goal Record history: earlier item transitions are unavailable.
- Interventions outside Claude Code (GitHub UI, settings, verbal) are visible only through `mark`. GitHub merges
  are never attributed to the Operator (shared account): `operator: unknown`.
- `question-to-operator`, `manual-merge-request`, `refusal-candidate` are text heuristics (`inferred`).
- Token usage is the last usage row per API message; credentials-bearing records (`api-request`, `data-flow`)
  are skipped; text excerpts are redacted and capped; full transcripts are never copied.
- A session bound to several goals counts its tokens in each of them; per-goal token totals can overlap.
- Operator messages are recognised by origin.kind = human in the transcript (app-injected blocks and compaction summaries excluded); a client that does not set it makes HIC undercount (HIC is unavailable without linked sessions).
- Reconcile logs are read from the main checkout and from worktrees under <parent>/_wt/<repo>/ and .claude/worktrees/ (list refreshed every 4th pass); worktrees elsewhere are not seen.
- LIVE checks the size of every known transcript each pass (reads are size-gated); state.json keeps one cursor per file.
- A line longer than 8 MB is skipped and reported as line-too-long; its event is lost.


## Commands

Agents drive the observer through the on-demand skill `igx-observer` (`/igx-observer <operation> [parameters]`,
or a natural request such as "start the observer"). Run from the repository root (main checkout or any worktree).

```powershell
# start a LIVE experiment: generated name, every open Goal Record (stopped goals included), 15 s interval;
# prints {experiment, verified, pid, goals}; refuses while another observer runs (--allow-concurrent)
uv run python -m scripts.observer.autonomy_observer start
uv run python -m scripts.observer.autonomy_observer start --exp exp-03 --goal <goal-id> --goal <goal-id>
# goals a start without --goal would monitor; experiments and which one is CURRENT
uv run python -m scripts.observer.autonomy_observer goals
uv run python -m scripts.observer.autonomy_observer list
# daemon state: duration, goals, age of the last pass and snapshot, collector problems
uv run python -m scripts.observer.autonomy_observer status
# manual Operator intervention (kinds: intervention, resume, stop, answer, merge, approval, note);
# prints the goals it counts for, or duplicate_of when the act is already recorded
uv run python -m scripts.observer.autonomy_observer mark --kind merge --pr 1600 --goal <goal-id>
# independent audit verdict for one escalation event
uv run python -m scripts.observer.autonomy_observer classify --event <event-id> --verdict unnecessary --by <auditor>
# reports (allowed while running): reports/report-<stamp>.md|json, latest.md, latest-summary.md
uv run python -m scripts.observer.autonomy_observer report --summary
uv run python -m scripts.observer.autonomy_observer compare
uv run python -m scripts.observer.autonomy_observer timeline --goal <goal-id>
uv run python -m scripts.observer.autonomy_observer export
# stop the daemon (never a goal), confirm it ended, write the final report and the evidence zip
uv run python -m scripts.observer.autonomy_observer stop
# end the CURRENT experiment (data kept, report written) and start a new, uniquely named one; goals untouched
uv run python -m scripts.observer.autonomy_observer reset [--name EXP-04]
# restart the CURRENT experiment after a stop or reboot: same goals, sources and interval, data appended
uv run python -m scripts.observer.autonomy_observer resume
# historical analysis in its own experiment (without --goal: every Goal Record, finished ones included)
uv run python -m scripts.observer.autonomy_observer historical --exp history-1 --since 2026-12-01T00:00:00Z
```

Useful options: `--data-dir`, `--interval` (seconds), `--no-github`, `--foreground`, `stop --no-finalize`.

### Manual marks and double counting

A manual mark that matches an intervention already recorded (from a transcript or an earlier mark) is kept in
`manual.jsonl` but counted once: within 600 s of it, with no conflicting PR, item or session, and the same PR,
the same session or a shared goal (an earlier mark must also have the same kind and item). The report shows
`duplicate_marks`. Use `mark --distinct` for a separate act inside that window. The rule prefers an undercount
to a double count. Against an intervention recorded from a transcript the kind is not compared (a chat
message and a merge a few minutes later on the same goal count once unless the merge is marked `--distinct`).
One automatic event within the window can absorb several manual marks that share its PR, session or goal;
mark such acts with `--distinct`.
