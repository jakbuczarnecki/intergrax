---
name: igx-observer
description: Autonomy Observer - start, status, report, mark, compare, stop or resume a read-only measurement of autonomous goals (obserwator, pomiar, eksperyment, interwencja Operatora, przyczyny zatrzymań, wykonawcy, zużycie tokenów, raport autonomii). Never starts or stops a goal.
---

# igx-observer

Thin interface to the Autonomy Observer (`scripts/observer/`, see its `README.md`): a local, LLM-free,
read-only process that measures autonomous goals. This skill only runs its CLI and reads its short outputs.

## Hard limits

- Never start, stop, resume, unblock or edit a monitored goal, its Goal Record, hooks, guards or publication
  policy. STOP and RESUME act on the observer process only.
- Never overwrite an experiment, never start a second observer by accident (the CLI refuses; pass
  `--allow-concurrent` only when the Operator asks for parallel observers).
- Never read whole transcripts, `events.jsonl` or the full report for an answer: use `status`, `report --summary`,
  `timeline` and `list` output. Never print secrets or environment values.
- No questions when a default exists. Act on the CURRENT experiment unless a name is given.

## Invocation

`/igx-observer <operation> [parameters]`, or a natural request. Run every command from the repository root:

```text
OBS = uv run python -m scripts.observer.autonomy_observer
```

| Operation | Natural examples | Command |
|-----------|------------------|---------|
| START | "Uruchom obserwatora", "Rozpocznij pomiar EXP-03", "Monitoruj <goal A> i <goal B>" | `OBS start [--exp <name>] [--goal <id>]...` |
| RESET | "Rozpocznij pomiar od nowa", "RESET" | `OBS reset [--name <name>]` |
| STATUS | "Pokaż aktualny pomiar", "Czy obserwator działa?" | `OBS status` |
| REPORT | "Pokaż raport", "Pokaż przyczyny zatrzymań", "Pokaż wykorzystanie wykonawców", "Pokaż zużycie tokenów" | `OBS report --summary` |
| TIMELINE | "Pokaż oś czasu <goal>" | `OBS timeline --goal <id> --limit 40` |
| MARK | "Odnotuj ręczny merge PR #1600 w <goal>" | `OBS mark --kind <kind> [--goal <id>] [--pr N] [--item <id>] [--note "..."]` |
| CLASSIFY | "Oznacz eskalację <event> jako zbędną" | `OBS classify --event <id> --verdict <v> --by <auditor>` |
| COMPARE | "Porównaj eksperymenty" | `OBS compare` |
| HISTORY | "Przeanalizuj historię od <date>" | `OBS historical [--exp <name>] [--since <ISO>] [--goal <id>]` |
| LIST | "Pokaż eksperymenty" | `OBS list` |
| EXPORT | "Wyeksportuj dowody" | `OBS export` |
| STOP | "Zakończ pomiar", "Zatrzymaj obserwatora" | `OBS stop` |
| RESUME | "Wznów obserwatora" | `OBS resume [--exp <name>]` |

## Parameters from natural language

- Experiment name: an explicit token such as `EXP-03` becomes `--exp EXP-03`; otherwise none (the CLI generates
  a unique `live-<stamp>` name). If the name exists, the CLI refuses: report it, do not pick another silently.
- Goals: map names the Operator gives to Goal Record ids (`OBS goals` lists the open ones; case-insensitive,
  spaces to `-`). No goal named: pass none, the CLI monitors every open goal, stopped goals included.
- Interval: only when the Operator states one (`--interval <s>`); default 15 s.
- MARK kind: merge, approval, answer, resume, stop, intervention (default), note. `#1600` or `1600` gives
  `--pr 1600`. With one monitored goal the goal is implicit.

## Operation notes

- START: run it, then confirm from its JSON `verified: true` (the daemon pid is alive). Return the experiment
  name, goals (mark stopped ones) and interval. `verified: false`: show `log_tail`, do not retry blindly.
  "already running": show the running experiment and offer STATUS or STOP; do not start another.
- RESET: ends the CURRENT experiment (final report and bundle; its data is kept) and starts a new one with a
  unique name, same goals and sources, and a fresh baseline. Goal Records and running campaigns are not touched;
  no reconciliation is needed first. Confirm from `reset: true` and `new.verified: true`; give both names.
- Measure before launch: START (or RESET) before the campaign is launched or resumed, so initialization and
  recovery are inside the window.
- STATUS: return name, running, duration, goals with progress, `last_pass_age_s`, `last_snapshot_age_s`,
  `collector_problems`. A last pass older than three intervals while `running` means a stalled collector.
- REPORT: run `OBS report --summary`; its digest covers progress, executor utilization, escalations, Operator
  interventions, blockages and waits, recovery, tokens and reliability limits, and ends with the full report
  path. For one topic ("przyczyny zatrzymań", "wykonawcy", "tokeny") answer from that section only.
- MARK: return the `goals` it counts for. `duplicate_of` means the act is already recorded and is counted once;
  say so. Add `--distinct` only when the Operator says it was a separate act. `warning`: ask for the goal only
  if several goals are monitored and none can be inferred.
- STOP: one command stops the daemon, confirms it ended, writes the final report and the evidence bundle.
  Return the exact `report`, `summary` and `bundle` paths. Goals keep running.
- RESUME: restarts the daemon of the CURRENT (or `--exp <name>`) LIVE experiment with its saved goals, sources and interval; all
  data is appended, nothing is reset. Confirm `verified: true`.
- HISTORY writes its own experiment (not CURRENT): report on it with `OBS report --summary --exp <name>`.
- COMPARE, TIMELINE, LIST, EXPORT, CLASSIFY: run and return the key lines and paths only.

## Reading a report

Answer in three separate blocks and never mix them:

- **BASELINE** - inherited state (done, blocked, recorded running, the old schedule). Never counted.
- **CURRENT STATE** - phase, executors **observed** versus only **recorded** as running, unconfirmed ones.
- **EXPERIMENT DELTA** - work accepted in the window (new work, recovered, undetermined), new blocks, operator
  input by category (initial order, initial resume, informational, required), escalations, tokens.

Campaign time: initialization, recovery and autonomous time are per goal; observer uptime is none of them.
Only `required` operator input counts against autonomy. Missing executor evidence is "no data", never 0 or
"busy".

## Reliability

Every metric has a `basis` (fact, inferred, unavailable). Report `unavailable` and `partial` metrics as limits,
never as zero. Operator actions are attributed only from confirmed evidence, never from the shared GitHub account.
