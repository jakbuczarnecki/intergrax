# Scenario Factory - operations runbook and support process (SFP-S11-09, RP-36)

For the person who answers when a delivered scenario fails. You need no knowledge of the code: follow one
numbered procedure from its starting conditions to its end.

- [1. What the factory does not do for you](#1-what-the-factory-does-not-do-for-you)
- [2. On-call, escalation and contacts](#2-on-call-escalation-and-contacts)
- [3. Before any command](#3-before-any-command)
- [4. Incident](#4-incident)
- [5. Recovery](#5-recovery)
- [6. Data requests](#6-data-requests)
- [7. When a command refuses or breaks](#7-when-a-command-refuses-or-breaks)
- [8. Rehearsal on synthetic data](#8-rehearsal-on-synthetic-data)

The commands are short scripts in [`scripts/`](scripts/) beside this file. They call the factory services
directly, because no operator command, API or screen exists yet for these actions (planned: SFP-S13-01).
Their behaviour below was observed on Windows with synthetic data and a PostgreSQL server used only for that.

## 1. What the factory does not do for you

Read this once before your first shift.

- **Nobody is paged.** No component sends a message, and nothing evaluates the monitoring indicators by
  itself. You learn about a failure from the customer, a colleague or your own check. An alert record does
  not stop anything.
- **The LAB host runs no start worker unless its composition supplies scenario hosting.** The delivered one does
  not, so `/ready` names the worker as missing and an accepted start stays `queued start`.
- **Production is closed** (decision OD-P-05). Only LAB deployments with a test admission decision exist.
- **No delivered host supplies a runtime builder, an admission decision source or a package directory.**
  `rollback` needs all three from you (procedure 4, step 6).
- **Backup and restore cover the data directory of the Studio host only**, with the host stopped
  ([installation guide](SFX_INSTALLATION_GUIDE.md), section 7). Nothing makes a copy by itself. If a scenario's
  own database or storage is lost or damaged, stop and escalate.
- **The scripts do not verify who you are.** `--person` is recorded as typed. Always type your own
  identity-provider user name.

## 2. On-call, escalation and contacts

Response and resolution times are **set per contract**. This runbook promises none.

### 2.1 Contacts

Fill in one copy per delivered scenario and keep it where the on-call person finds it. A blank that is not
filled in is a reason to escalate, not to guess.

| Role | Name | Channel | Replaced by |
|---|---|---|---|
| On-call person | ________ | ________ | ________ |
| Scenario owner (delivery side) | ________ | ________ | ________ |
| Operator of the factory (server, database, storage, logs, backups) | ________ | ________ | ________ |
| Admission owner (issues and revokes admission decisions) | ________ | ________ | ________ |
| Person responsible for personal data | ________ | ________ | ________ |
| Security contact | ________ | ________ | ________ |
| Owner of each target system the scenario writes to: ________ (system name) | ________ | ________ | ________ |
| Customer contact - incidents | ________ | ________ | ________ |
| Customer contact - data requests | ________ | ________ | ________ |
| Customer contact - contract and response times | ________ | ________ | ________ |
| Sub-processors named in the processing record | ________ | ________ | ________ |

On-call rota: ________. Response times: see contract ________.

The factory records no name of a target system for a write. The scenario owner says which systems the
scenario writes to; fill them in above before the first shift.

### 2.2 When to escalate, and to whom

| You see | Do first | Tell |
|---|---|---|
| Wrong results, unwanted writes, unknown behaviour | procedure 4 (suspend) | scenario owner, customer incident contact |
| Suspected leak or unauthorised access | procedure 4 (suspend), keep evidence | security contact, person responsible for data |
| A script cannot reach the database or storage | stop the scenario's host and worker processes | factory operator |
| `confirmed_after_ms` above `limit_ms` | continue procedure 4 | scenario owner (the stop time criterion failed) |
| A write whose outcome is unknown | do not repeat it | scenario owner, the owner of the target system (2.1) |
| A request to close the customer | do not delete or resume anything by hand | scenario owner, person responsible for data |
| Request about customer data | procedure 6 | person responsible for data |
| Anything this text does not cover | leave the scenario suspended | scenario owner |

Write down for every escalation: time, what you saw, which command you ran, its full output.

## 3. Before any command

**Starting conditions**

1. A shell on the factory host, in the root folder of the repository, with its environment installed
   (`.venv` present). The examples use `.venv/Scripts/python.exe` (Linux: `.venv/bin/python`).
2. The data directory of the host (the value of `SCENARIO_STUDIO_DATA_DIR`). It holds
   `collaborative_work.sqlite` and the folder `objects`.
3. `INTERGRAX_POSTGRESQL_DSN` or `INTERGRAX_POSTGRESQL_HOST` set in your shell to the database of that host
   (ask the factory operator; never write the password into a file or a command line). If the host uses a
   schema other than `scenario_studio`, `INTERGRAX_POSTGRESQL_SCHEMA` too.
4. The tenant and workspace identifiers of the customer.

Set these once, with your values, in a Bash shell:

```bash
PY=.venv/Scripts/python.exe
S=docs/project/maintainers/qualification/scenario_factory_x/operations/scripts
BASE="--data <data-directory> --tenant <tenant> --workspace <workspace>"
```

The three options in `BASE` always go **before** the command word. The first output line
`laboratory posture: no sandbox manager supplied; ...` is expected. A script can take more than ten
seconds to start.

**Check**: `$PY $S/incident.py $BASE status` prints one block per deployment:

```text
scenario=ref1 deployment=dep-1 record_version=1
  package echo-scenario 1.1.0  LAB
  admission decision-new TEST until 2027-02-01T01:07:04.172608Z
  rollback target 1.0.0 (decision-old)
  state ACTIVE
  queued start PERSON:request-1
  write write:a6c0...:4656... IN_PROGRESS
```

`queued start` is accepted and not yet run; one marked `STALE` was accepted before a suspension and will
never run. `run ... <state>` is a run a worker took. Under a scheduled diagnosis a run may show
`portfolio admission`: `ADMITTED` needs nothing; `PENDING` is finished by a later delivery, restart or start
of the deployment (there is no command for it); `REFUSED <code>` goes to the scenario owner. `write ...` is a
write attempt and its state. `incident <id> ...` lines follow. If you see `no deployment in this tenant and
workspace`, the tenant, workspace, data directory or database is wrong, or nothing is deployed: check them,
and do not continue until `status` shows the deployment.

## 4. Incident

**Starting conditions**: section 3 done; `status` shows the deployment. Note its `scenario` and
`deployment` values (below: `ref1`, `dep-1`).

### Step 1 - look

```bash
$PY $S/incident.py $BASE status
$PY $S/incident.py $BASE alerts
```

`alerts` lists the stored alert records, or says `no alert record; this does not prove that the scenario is
healthy`. When in doubt, suspend: suspending loses no data and a person can resume.

### Step 2 - suspend

Choose a short cause code without spaces, for example `wrong-matches`.

```bash
$PY $S/incident.py $BASE suspend --scenario ref1 --deployment dep-1 --cause wrong-matches --person <you>
```

Expected:

```text
SUSPENDED incident=inc-d94c766de7c44e50b19202a93b613242 version=1
confirmed_after_ms=359 limit_ms=1000
runs=[('PERSON:request-1', 'QUEUED')]
writes=[('write:a6c0...:4656...', 'IN_PROGRESS')]
```

New starts of this deployment and new writes of the whole scenario are now refused. Record the incident id.
`runs` and `writes` are what was unfinished at that moment.

If different:

- `REFUSED sfx.deployment.unknown` - wrong scenario or deployment name; take them from `status`.
- `REFUSED sfx.incident.invalid ... the deployment stays suspended` - the stop holds but the record was
  not written: correct the value it names and run `suspend` again.
- Running `suspend` a second time is safe: it returns the same incident id.
- The database cannot be reached (section 7): the scripts cannot stop anything. Stop the host and worker
  processes of the scenario and call the factory operator.

Confirm with `status`: `state sfx.suspension.suspended: dep-1 is suspended by <incident>; a person resumes it`.

### Step 3 - keep the evidence

Collect the customer's report, screenshots, exports and log extracts as files. For each file:

```bash
$PY $S/incident.py $BASE keep --scenario ref1 --incident <incident> --person <you> \
    --file <path-to-file> --into <evidence-folder>
```

Expected:

```text
KEPT <evidence-folder>/ecb493476b6c-report.txt
incident=<incident> version=2 report.txt sha256:ecb493476b6c4def6485fbeaeca0b753eccd1879504cbe520a647d2d59cbc781
```

The factory stores the file name and the SHA-256 digest, **not the file**. The copy in your evidence folder
is the evidence: put that folder where it is kept as long as the contract requires. You can check a copy
with `sha256sum`. A file with personal data is customer data: protect the folder accordingly and include it
in data requests.

If you see `REFUSED sfx.incident.evidence_changed`, a file of this name was already kept with other content:
add `--id <another-name>`. Never replace the earlier copy.

Then save the incident record and the state:

```bash
$PY $S/incident.py $BASE show --scenario ref1 --incident <incident> > <evidence-folder>/incident.json
$PY $S/incident.py $BASE status > <evidence-folder>/status.txt
```

### Step 4 - reconcile unfinished writes

For every entry of `writes` in `incident.json` with state `IN_PROGRESS` or `OUTCOME_UNKNOWN`, ask the owner
of the target system (contacts table, 2.1; if the row is blank, the scenario owner names the system and its
owner) whether a write with that `idempotency_key` arrived. **Never repeat a write blind.**
Keep the answer as evidence (step 3). The state in the factory does not change afterwards: a write of a
process that died stays `IN_PROGRESS`; your kept evidence is the record of what happened.

### Step 5 - decide

- The version is at fault and the rollback target was fine before: step 6.
- The cause is outside the scenario and is removed: step 7.
- Neither, or unclear: leave it suspended and escalate. Suspended is a safe state.

### Step 6 - roll back

You need, besides section 3:

- `--decisions`: a JSON file with the current admission decisions, given to you by the admission owner.
  **Never write or edit it yourself.**
- `--packages`: a folder with one sub-folder per package version, named `<package>-<version>`.
- `--builder`: `module:function` returning the runtime builder of this host. No delivered host has one: the
  scenario owner must name it. Without it, stay suspended. (`rehearsal_parts:stand_in_builder` composes
  nothing and is only for section 8.)
- `--runtime-root`: an empty working folder for the composed version.

```bash
$PY $S/incident.py $BASE rollback --scenario ref1 --deployment dep-1 --person <you> \
    --decisions <decisions.json> --packages <packages-folder> --builder <module:function> \
    --runtime-root <working-folder>
```

Expected:

```text
ROLLED_BACK record_version=2 now=1.0.0
new rollback target=1.1.0; the deployment is still suspended
```

**Do not run it twice**: the version you left is now the rollback target, so a second run returns to it.
Check with `status` which version is current. A start queued before the suspension stays listed as `queued
start ... STALE`; a worker refuses it. Send it again after the resume (procedure 5, step 4).

If different:

- `sfx.deployment.rollback_needs_suspension` - do step 2 first.
- `sfx.deployment.package_missing` or `package_tree` - the package folder is absent or differs from the
  deployed one: get the right package from the scenario owner.
- `sfx.deployment.decision_...` (unknown, expired, revoked, digest, tenant, environment, package, version) -
  the target is not admitted now: ask the admission owner. Stay suspended.

Nothing changes on a refusal: `status` still shows the old version, suspended.

### Step 7 - resume

Only after the cause is removed, step 4 is done and the scenario owner agrees.

```bash
$PY $S/incident.py $BASE resume --scenario ref1 --deployment dep-1 --person <you> --reason rolled-back
```

Expected `RESUMED incident=<incident> version=<n>`, and `status` shows `state ACTIVE` and `incident <id> ...
resumed`. `REFUSED sfx.suspension.not_suspended` means it is not suspended. **Never resume an incident with
cause `customer-closing`**: it holds a customer that is being closed (6.6).

Then:

1. Do procedure 5 to record what was missed and to send stale starts again.
2. Save the final state over the copies of step 3, so that they include everything kept since:
   `show ... > <evidence-folder>/incident.json` and `status > <evidence-folder>/status.txt`.
3. Tell the customer incident contact what happened, what was rolled back and which starts were sent again.

**Done when**: `status` shows `ACTIVE` (or the scenario owner decided in writing that it stays suspended),
every unfinished write has an answer kept as evidence, `incident.json` is saved after the last `keep` and
the contacts are told.

## 5. Recovery

Use after a host restart, a database outage or the end of a suspension.

**Starting conditions**: section 3 done and `status` answers (the database is back). The `--decisions` file
of step 6 of procedure 4. For a scenario without a schedule, skip step 2.

### Step 1 - find starts that got lost

```bash
$PY $S/recovery.py $BASE reconcile --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected `source_coverage=NOT_MEASURED` and `missed=[...]`: starts that were accepted but never queued and,
with `--sent`, starts the sender says it sent and the factory never recorded.
`NOT_MEASURED` means events and person requests that never arrived were **not** looked for. To check them,
ask the sender for a list of what it sent, one key per line (`PERSON:<request-id>`, or
`EVENT:<length of type>:<type>:<event-id>`, for example `EVENT:16:invoice.received:e-7`), and add
`--sent <file>`: expected `source_coverage=CHECKED_AGAINST_SOURCE`. A line in another form gives
`REFUSED sfx.deployment.start_invalid`.

A missed entry is now recorded and is **never run under the same key**. Give the list to the scenario owner,
who decides for each entry whether the work is still wanted; if it is, send it as a new start (step 4).

### Step 2 - run the schedule

```bash
$PY $S/recovery.py $BASE tick --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected:

```text
clock_went_back=False complete=True
started=['SCHEDULE:2027-01-02T01:23:37.164608Z']
missed=2
  missed SCHEDULE:2027-01-02T01:17:37.164608Z
  missed SCHEDULE:2027-01-02T01:18:37.164608Z
refused=[]
```

`started` is queued, not yet run. `missed` occurrences are recorded and are **never run afterwards**; if the
work must be done, the scenario owner decides how. If different:

- `complete=False` - run `tick` again until `complete=True`.
- `refused=[...]` - the deployment is suspended or its admission decision is not valid; those occurrences
  will not be run. `status` tells which.
- `clock_went_back=True` - nothing was started: the host clock is behind the time already seen. Ask the
  factory operator to correct the clock, then run `tick` again. Only if the operator confirms that the
  earlier time was the wrong one:
  `$PY $S/recovery.py $BASE accept-clock --scenario ref1 --deployment dep-1 --decisions <decisions.json> --person <you>`
  (expected `CLOCK_ACCEPTED`), then `tick`.
- `sfx.deployment.trigger_not_planned` - this deployment has no schedule.
- A deployment with a diagnosis schedule is refused here (`sfx.diagnosis.guard_required`, listed under
  `refused`): these scripts cannot start it; escalate to the scenario owner.

### Step 3 - report

```bash
$PY $S/recovery.py $BASE anomalies --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected a count and one line per anomaly, for example `MISSED_START SCHEDULE:... the occurrence passed
without a start`. Give the list to the scenario owner.

### Step 4 - interrupted work and starts to send again

Run `status`. Send again, if the scenario owner still wants the work: a `queued start` marked `STALE`, a
`run` in state `NOT_RUN` and a missed entry of step 1 or 2. Before a `run` in state `OUTCOME_UNKNOWN` or
`STARTED` after a restart, or a `write` in `IN_PROGRESS` or `OUTCOME_UNKNOWN`, is repeated: check the target
system as in procedure 4, step 4.

- A person start (`PERSON:...`, or a missed scheduled occurrence that must be made up): send it with a
  **new** request id (an old one is not run again):

```bash
$PY $S/recovery.py $BASE start --scenario ref1 --deployment dep-1 --decisions <decisions.json> \
    --request <new-id> --person <you>
```

  Expected `STARTED PERSON:<new-id>`, and `status` shows it as `queued start` without `STALE`.
  `sfx.deployment.trigger_not_planned`: this deployment takes no person start; escalate.
  `sfx.suspension.suspended`: resume first.
- An event start (`EVENT:...`): ask its sender to send the event again with a new event id. No command
  here does it.

The old `STALE` line stays in `status`; record which new id replaced it.

**Done when**: `tick` gives `complete=True` (if there is a schedule), the anomaly list is handed over, every
wanted start was sent again and every unfinished write has an answer.

## 6. Data requests

**Starting conditions**: section 3 done. The request is in writing, comes from the customer data contact and
the person responsible for personal data agrees that the asker is entitled to it. Record the date received;
the time limit is set per contract and law.

### 6.1 Which data is held

```bash
$PY $S/data_request.py $BASE list
```

Expected, per processing:

```text
processing=processing-1 scenario=ref1 work_item=work-item-ref1
  purpose='invoice reconciliation' legal_basis='synthetic rehearsal' origin=SYNTHETIC
  retention_until=2027-02-01T01:07:06.583306Z holding: OPEN, 1 content(s)
  content sha256:b20ad30324053316ebf084434f9fa2641dc98096c142b9cb507621d898ed941c
```

The list covers one tenant and workspace: repeat for each workspace of the customer. `list` does not search
for a person's name; to find a person, hand out the files (6.2) and read them. At present only synthetic
data is taken in.

### 6.2 Hand out a copy (access request)

```bash
$PY $S/data_request.py $BASE extract --processing processing-1 --digest sha256:<digest> --into <file>
```

Expected `WROTE <n> bytes to <file>; ...`. The file is unmasked: send it only over the agreed channel and
delete your copy. After a deletion was requested this is refused (`sfx.intake.processing_closed`).

### 6.3 Delete (deletion request)

1. If the customer also asked for a copy, do 6.2 first. Deletion cannot be undone.
2. Run `list` and note the processing id. Delete **each** processing the request covers:

```bash
$PY $S/data_request.py $BASE delete --processing processing-1 --person <you>
```

Expected:

```text
processing=processing-1 trigger=REQUEST outcome=OWNED_STORES_ERASED
contents=1 proof_version=1
  NOT_PROVEN       external.sub_processors (...): ... ask it for its own confirmation
  NOT_PROVEN       platform.backups (storage operator): ...
  NOT_PROVEN       platform.event_store (platform runtime): ...
  NOT_PROVEN       platform.logs (platform operator): ...
  NOT_PROVEN       sfx.diagnostic_findings (...): ...
  NOT_PROVEN       sfx.proposal_packages (...): ...
  ERASED_VERIFIED  sfx.source_content (...): 1 of 1 held contents are no longer readable as held by this processing
  NOT_PROVEN       sfx.typed_text (SFX discovery): ...
  missing: ...
```

3. Check it independently and save the output:

```bash
$PY $S/data_request.py $BASE verify --processing processing-1 > <proof-file>
```

Expected `VERIFIED` followed by the same proof. `list` now shows
`holding: ERASED, 0 contents held (1 erased, verified now)` and the digest as `erased content`: a
fingerprint of what was erased, not the data. The processing is closed: new data needs a new processing id.

4. **`OWNED_STORES_ERASED` does not mean that all data is deleted.** For every `NOT_PROVEN` line:
   - `external.sub_processors`: ask each sub-processor for its own confirmation.
   - `platform.backups`, `platform.logs`, `platform.event_store`: send the factory operator the processing
     id and ask what is held and when it expires.
   - `sfx.diagnostic_findings`, `sfx.proposal_packages`, `sfx.typed_text`: these records cannot be erased by
     the factory; the person responsible for personal data decides what to tell the customer.
   - Your own copies: evidence folders (procedure 4) and extracted files.
5. Answer the customer with what was erased and verified, and list what is not proven. Never write "all
   your data has been deleted".

If different:

- `list` shows `erasure NOT PROVEN` - run `delete` again; if it stays, escalate to the factory operator.
- `outcome=NOT_ERASED` or a `NOT_ERASED` line - run `delete` again (repeating is safe and adds a new proof
  version). If it stays, escalate to the factory operator.
- `REFUSED sfx.intake.deletion_unproven ... request deletion` from `verify` - no deletion was done for this
  processing: run `delete`.
- `no processing record <id> in this tenant and workspace` - wrong id or workspace: run `list`.

**Done when**: `verify` says `VERIFIED` for each processing of the request, the proof files are kept, every
`NOT_PROVEN` line has been passed on as in point 4 and the customer has the answer of point 5.

### 6.4 Correction and restriction

There is no command to correct or restrict held data. Restriction: suspend the deployment (procedure 4,
step 2) and escalate. Correction: delete (6.3) and take the corrected data in under a new processing id.

### 6.5 Retention

Nothing deletes expired data by itself. Periodically, per work item shown by `list`:

```bash
$PY $S/data_request.py $BASE purge --work-item work-item-ref1 --person <you>
```

Expected `<n> expired processing(s) deleted` and one proof each; treat each as in 6.3, steps 4 and 5.

### 6.6 Closing a customer

The factory can close a customer: after an approved request of a customer admin it suspends every
deployment (cause `customer-closing`), writes an export that needs its own approval, deletes the customer's
data and access and keeps a proof. **No operator command, API or screen for it exists yet.** If you receive
such a request, escalate to the scenario owner; do not imitate it with the commands above, and never resume
a `customer-closing` suspension.

## 7. When a command refuses or breaks

| Output | Meaning | Do |
|---|---|---|
| `REFUSED sfx.<code>: ...` (exit 2) | the factory refused | read the message; see the procedure |
| `CANNOT_ACCESS ...` (exit 3) | a file or folder cannot be read or written | check the path and rights |
| `... collaborative_work.sqlite is not there` | wrong `--data` | use the data directory of the host |
| `set INTERGRAX_POSTGRESQL_DSN or ...` | database not named | section 3, condition 3 |
| `psycopg.errors.ConnectionTimeout` after minutes | database not reachable | factory operator; nothing changed |
| `usage: ...` | a command word or option is wrong or missing | compare with this text |
| any other traceback | defect or damaged data | keep the output, leave suspended, escalate |

Every script accepts `--help`.

## 8. Rehearsal on synthetic data

For practising, or for checking this text. Everything lives in one new folder under `.tmp` of the
repository: a throwaway PostgreSQL server of your own and the synthetic factory data. Never use the database
of a factory host for it.

**Starting conditions**: section 3, condition 1; the PostgreSQL server programs installed (tried with
version 17; if they are missing, ask the factory operator to install them); not the `root` user on Linux.
Use a new shell, so that no factory setting is left in it.

1. Name the server programs. Windows (Git Bash) and Linux (Debian or Ubuntu packages):

```bash
PY=.venv/Scripts/python.exe;  PGBIN="/c/Program Files/PostgreSQL/17/bin"   # Windows
PY=.venv/bin/python;          PGBIN=/usr/lib/postgresql/17/bin             # Linux
```

   Run only the line of your system. Elsewhere, `pg_config --bindir` prints the folder.

2. Take a free port, create the server and start it:

```bash
S=docs/project/maintainers/qualification/scenario_factory_x/operations/scripts
PRACTICE="$PWD/.tmp/practice"          # must not exist yet
PORT=$($PY -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
mkdir -p "$PRACTICE"
"$PGBIN/initdb" -D "$PRACTICE/pg" -U rehearsal -A trust -E UTF8 --locale=C
"$PGBIN/pg_ctl" -D "$PRACTICE/pg" -l "$PRACTICE/pg.log" \
    -o "-p $PORT -h 127.0.0.1 -c unix_socket_directories=" -w start
export INTERGRAX_POSTGRESQL_DSN="postgresql://rehearsal@127.0.0.1:$PORT/postgres"
export INTERGRAX_POSTGRESQL_SCHEMA=rehearsal
BASE="--data $PRACTICE/data --tenant tenant-rehearsal --workspace workspace-1"
```

   `pg_ctl` ends with exit code 0 (`echo $?`); its message is in the language of the system. With another
   exit code read `$PRACTICE/pg.log`, then remove everything (step 5) and start again.

   The setup contains no customer report, no list of sent starts and no answers of owners. Make them up, mark
   them SIMULATED, and keep them and the evidence folder inside `$PRACTICE`, so that step 5 removes them.

   No password exists and none is typed. The server listens on this machine only and lets every local user
   in, so put synthetic data only into it and remove it afterwards.

3. Create the starting conditions:

```bash
$PY $S/rehearsal_setup.py $BASE
```

   Expected `READY data=... decisions=... packages=...`. It deploys `ref1`/`dep-1` in LAB with a rollback
   target, leaves one start queued and one write open, and holds one synthetic customer file
   (`processing-1`, work item `work-item-ref1`). It raises no alert. The approval, malware scan and runtime
   builder in it are stand-ins and prove nothing about the real ones.

4. Do procedures 4, 5 and 6 with `--decisions $PRACTICE/decisions.json`,
   `--packages $PRACTICE/packages`, `--builder rehearsal_parts:stand_in_builder` and
   `--runtime-root $PRACTICE/runtime`. The schedule runs every minute from the setup, so `tick` a few minutes
   later shows missed occurrences.

5. Remove everything, also after a failed attempt:

```bash
"$PGBIN/pg_ctl" -D "$PRACTICE/pg" -m fast -w stop
rm -rf "$PRACTICE"
unset INTERGRAX_POSTGRESQL_DSN INTERGRAX_POSTGRESQL_SCHEMA
```

A second setup on the same folder or database is refused: remove it first (step 5).
