# Rehearsal record - SFX operations runbook (W8B)

- **Written a second time.** The first copy was in the agent worktree and was removed with it. This copy was written from the agent's conversation, which still holds the full text; nothing was rerun and no result changed. Only this note and the "Files" line differ.
- Date: 2027-01-02, about 01:54-02:04 UTC (about 11 minutes in total).
- Commit: `400a827b81e0844c67c759ff52b1d45b8d8b824a` (sandbox `sfx-r1-sandbox`, branch `sfx-r2-runbook` per the brief; `git status` clean before and after).
- Who: an AI agent playing the on-call operator. **SIMULATED.** Every person, message, written request, agreement, hand-over and escalation below is simulated; nobody was contacted.
- Source: `operations/SFX_OPERATIONS_RUNBOOK.md` and the commands it names. No script source, code, test, other document or history was opened.
- Data: synthetic only.
- Files: this record, the full command output (`transcript.log`), `proof.txt` and `evidence/` are in `D:\Projekty\intergrax\.tmp\session\sfx-r2-exec\rehearsal\`.

## Setup

| Step | Result |
|---|---|
| Practice database (section 8, step 1) | **Not described. Guessed:** PostgreSQL 17 binaries under `C:/Program Files/PostgreSQL/17/bin` (not on PATH); `initdb -A trust -U rehearsal`, `pg_ctl start` on 127.0.0.1:55447, database `postgres`; `PGPASSFILE` pointed at a missing file. |
| `INTERGRAX_POSTGRESQL_DSN`, `..._SCHEMA=sfx_rehearsal_w8b` | As the text says; no secret used. |
| `rehearsal_setup.py --data <rehearsal>/setup/data --tenant tenant-rehearsal --workspace workspace-1` | `READY data=... decisions=... packages=...` as promised. |
| Cleanup (section 8, step 4) | Cluster stopped (`pg_ctl -m fast`, outside the text) and deleted with the practice folder, so the schema went with it. Port 5432 not touched. |

`--person` was `simulated-agent-w8b` (the agent has no identity-provider user name). Each script call took 10-18 s, matching "more than ten seconds".

## Part 1 - incident: PASSED (with findings; setup needed a guess)

Time: about 4.5 minutes. `incident.py` commands, all after `$BASE`.

| Step | Command | Seen against promised |
|---|---|---|
| section 3 check, 4.1 | `status`, `alerts` | As promised; `ACTIVE`, one queued start, one write `IN_PROGRESS`; "no alert record". |
| 4.2 | `suspend --scenario ref1 --deployment dep-1 --cause wrong-matches --person ...`, `status` | As promised; `confirmed_after_ms=218`, `limit_ms=1000`; state suspended. |
| 4.3 | `keep ... --file report.txt --into evidence`; `show > incident.json`; `status > status.txt` | `KEPT ...`, version=2; `sha256sum` matches; `incident.json` is valid JSON. |
| 4.4 | `keep` of a SIMULATED answer of the target system owner | Kept, version=3. Whom to ask is not in the contacts table. |
| 4.5 | decision (SIMULATED): the version is at fault | Step 6. |
| 4.6 | `rollback ... --decisions --packages --builder rehearsal_parts:stand_in_builder --runtime-root`, once; `status` | `ROLLED_BACK record_version=2 now=1.0.0`, target 1.1.0, still suspended. As promised. |
| 4.7 | `resume ... --reason rolled-back`, `status` (scenario owner agreement SIMULATED) | `RESUMED ... version=4`, `ACTIVE`, incident `resumed`. As promised. |

Ended well: yes by `status`; procedure 4 has no "Done when" line. The stand-in builder composes nothing, so nothing shows that 1.0.0 would really run.

Told to inform: scenario owner and customer incident contact (2.2; 4.7 adds what was rolled back and which starts to send again); owner of the target system (4.4). All SIMULATED. Every row of the contacts table is blank, which by the text is itself a reason to escalate (nobody to escalate to; SIMULATED).

Hesitated: whom to ask about the write; how the queued start is sent again.

## Part 2 - recovery: PASSED (with findings)

Time: about 2 minutes. `recovery.py` commands.

| Step | Command | Seen against promised |
|---|---|---|
| 5.1 | `reconcile --scenario ref1 --deployment dep-1 --decisions ...` | `NOT_MEASURED`, `missed=[]`. As promised. |
| 5.1 | same with `--sent sent.txt` (made-up sender list, SIMULATED) | `CHECKED_AGAINST_SOURCE`, `missed=['EVENT:16:invoice.received:e-7']`. No action is given for a missed entry. |
| 5.2 | `tick ...` | `complete=True`, one `started`, `refused=[]`; **`missed=4` but only 3 keys printed**. |
| 5.3 | `anomalies ...` | `5 anomalies`: all 4 scheduled ones and the event. As promised. |
| 5.4 | `status`, `alerts` | No `run` line; the old write still `IN_PROGRESS` (answered in 4.4), as the text predicts. `PERSON:request-1` still `queued start`. |

Ended well: yes by "Done when": `complete=True`, list handed over (SIMULATED), the one write has a (SIMULATED) answer.

Told to inform: scenario owner (anomaly list; decides on missed occurrences). Factory operator only for a clock that went back (did not happen).

## Part 3 - data deletion request: PASSED

Time: about 1.5 minutes. Starting conditions (written request from the customer data contact, agreement of the person responsible for data, date received 2027-01-02): SIMULATED. The request was taken to ask for a copy too.

| Step | Command (`data_request.py`) | Seen against promised |
|---|---|---|
| 6.1 | `list` | One processing, `OPEN, 1 content(s)`. As promised. |
| 6.2 | `extract --processing processing-1 --digest sha256:b20a... --into extract.bin` | `WROTE 40 bytes`; synthetic content. Delivery SIMULATED; my copy deleted afterwards. |
| 6.3.2 | `delete --processing processing-1 --person ...` | `OWNED_STORES_ERASED`, 7 `NOT_PROVEN`, 1 `ERASED_VERIFIED`, 3 `missing:`. As promised. |
| 6.3.3 | `verify --processing processing-1 > proof.txt` | `VERIFIED` plus the same proof. |
| after | `list`; `extract` again | `DELETION_REQUESTED, 1 content(s)`; `REFUSED sfx.intake.processing_closed` (exit 2). As promised. |

Ended well: yes for the factory-owned store (`ERASED_VERIFIED`, `VERIFIED`). Not for all data, as the text says. Not checked independently of the factory commands.

Told to inform (all SIMULATED, no answers exist): each sub-processor; factory operator (backups, logs, event store); person responsible for personal data (findings, proposals, typed text); the customer (what was erased and verified, what is not proven). 6.4 and 6.5 (`purge`) were not rehearsed.

## Findings

| # | Mark | Sentence of the text | Finding |
|---|---|---|---|
| F1 | BLOCKS | 8: "Use a database that serves nothing else, and a new folder." / "Set `INTERGRAX_POSTGRESQL_DSN` to the practice database" | Nothing says how to get a practice database: no commands, version, port, user or authentication, nor whom to ask. The text alone does not get a newcomer into the rehearsal; I guessed (see Setup). |
| F2 | MISLEADS | 5.2: "`missed=6 ['SCHEDULE:2027-01-02T01:17:37.164608Z', ...]`" | The real line says `missed=4` and prints 3 keys, with no sign that one was cut. An operator who copies `tick` output loses an occurrence; `anomalies` (5.3) shows all four. |
| F3 | UNCLEAR | 4.6: "A start queued before the suspension stays listed as `queued start`; a worker refuses it and it must be sent again." | No command or person for sending it again; after `resume`, `status` shows the stale start exactly like a live one. |
| F4 | UNCLEAR | 5.1: "Expected `source_coverage=NOT_MEASURED` and `missed=[...]` (starts accepted but never queued)." | With `--sent`, `missed` also holds an event the factory never recorded, and no step says what to do with a missed entry from `reconcile`. |
| F5 | UNCLEAR | 2.2: "scenario owner, the owner of the target system"; 4.4: "ask the owner of the target system" | The contacts table in 2.1 has no such role, and no step says how to find the target system of a write. |
| F6 | UNCLEAR | 6.3: "`list` now shows `holding: DELETION_REQUESTED`; that is the final state." | `list` still shows `1 content(s)` and the content digest after verified erasure; a reader can think the data is still held. The text does not explain it. |
| F7 | MINOR | 8.4: "Remove the folder and the practice schema afterwards." | No command to remove the schema or stop a practice database. |
| F8 | MINOR | 4.3: "Then save the incident record and the state" | 4.4 adds evidence afterwards and no step saves `incident.json` again, so the saved copy is stale. |
| F9 | MINOR | 4.7: "Then do procedure 5 to record what was missed, and tell the customer incident contact" | Procedures 4 and 6 have no "Done when" line, unlike procedure 5. |

## Result

| Part | Result |
|---|---|
| Incident | PASSED |
| Recovery | PASSED |
| Data deletion request | PASSED |

The three results apply to the procedures once the setup existed. The preparation of section 8 did not succeed from the text alone (F1).
