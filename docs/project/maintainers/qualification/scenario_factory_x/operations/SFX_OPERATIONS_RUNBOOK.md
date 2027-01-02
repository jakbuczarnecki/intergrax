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
- **No host runs the start worker.** An accepted start stays `queued start` until a worker takes it.
- **Production is closed** (decision OD-P-05). Only LAB deployments with a test admission decision exist.
- **No delivered host supplies a runtime builder, an admission decision source or a package directory.**
  `rollback` needs all three from you (procedure 4, step 6).
- **There is no backup or restore command** (planned: SFP-S13-05, SFP-S14-04). If stored data is lost or
  damaged, stop and escalate.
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
| Customer contact - incidents | ________ | ________ | ________ |
| Customer contact - data requests | ________ | ________ | ________ |
| Customer contact - contract and response times | ________ | ________ | ________ |
| Sub-processors named in the processing record | ________ | ________ | ________ |

On-call rota: ________. Response times: see contract ________.

### 2.2 When to escalate, and to whom

| You see | Do first | Tell |
|---|---|---|
| Wrong results, unwanted writes, unknown behaviour | procedure 4 (suspend) | scenario owner, customer incident contact |
| Suspected leak or unauthorised access | procedure 4 (suspend), keep evidence | security contact, person responsible for data |
| A script cannot reach the database or storage | stop the scenario's host and worker processes | factory operator |
| `confirmed_after_ms` above `limit_ms` | continue procedure 4 | scenario owner (the stop time criterion failed) |
| A write whose outcome is unknown | do not repeat it | scenario owner, the owner of the target system |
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

`queued start` is accepted and not yet run. `run ... <state>` is a run a worker took. `write ...` is a write
attempt and its state. `incident <id> ...` lines follow. If you see `no deployment in this tenant and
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
of the target system whether a write with that `idempotency_key` arrived. **Never repeat a write blind.**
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
start`; a worker refuses it and it must be sent again.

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
resumed`. `REFUSED sfx.suspension.not_suspended` means it is not suspended. Then do procedure 5 to record
what was missed, and tell the customer incident contact what happened, what was rolled back and which
starts must be sent again.

## 5. Recovery

Use after a host restart, a database outage or the end of a suspension.

**Starting conditions**: section 3 done and `status` answers (the database is back). The `--decisions` file
of step 6 of procedure 4. For a scenario without a schedule, skip step 2.

### Step 1 - find starts that got lost

```bash
$PY $S/recovery.py $BASE reconcile --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected `source_coverage=NOT_MEASURED` and `missed=[...]` (starts accepted but never queued).
`NOT_MEASURED` means events and person requests that never arrived were **not** looked for. To check them,
ask the sender for a list of what it sent, one key per line (`PERSON:<request-id>`, or
`EVENT:<length of type>:<type>:<event-id>`, for example `EVENT:16:invoice.received:e-7`), and add
`--sent <file>`: expected `source_coverage=CHECKED_AGAINST_SOURCE`. A line in another form gives
`REFUSED sfx.deployment.start_invalid`.

### Step 2 - run the schedule

```bash
$PY $S/recovery.py $BASE tick --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected:

```text
clock_went_back=False complete=True
started=['SCHEDULE:2027-01-02T01:23:37.164608Z']
missed=6 ['SCHEDULE:2027-01-02T01:17:37.164608Z', ...]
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

### Step 3 - report

```bash
$PY $S/recovery.py $BASE anomalies --scenario ref1 --deployment dep-1 --decisions <decisions.json>
```

Expected a count and one line per anomaly, for example `MISSED_START SCHEDULE:... the occurrence passed
without a start`. Give the list to the scenario owner.

### Step 4 - interrupted work

Run `status`. A `run` in state `NOT_RUN` did nothing; send the start again if it is still wanted. A `run` in
state `OUTCOME_UNKNOWN` or `STARTED` after a restart, and a `write` in `IN_PROGRESS` or `OUTCOME_UNKNOWN`:
check the target system as in procedure 4, step 4, before anything is repeated.

**Done when**: `tick` gives `complete=True`, the anomaly list is handed over and every unfinished write has
an answer.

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

Expected `VERIFIED` followed by the same proof. `list` now shows `holding: DELETION_REQUESTED`; that is the
final state. The processing is closed: new data needs a new processing id.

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

- `outcome=NOT_ERASED` or a `NOT_ERASED` line - run `delete` again (repeating is safe and adds a new proof
  version). If it stays, escalate to the factory operator.
- `REFUSED sfx.intake.deletion_unproven ... request deletion` from `verify` - no deletion was done for this
  processing: run `delete`.
- `no processing record <id> in this tenant and workspace` - wrong id or workspace: run `list`.

### 6.4 Correction and restriction

There is no command to correct or restrict held data. Restriction: suspend the deployment (procedure 4,
step 2) and escalate. Correction: delete (6.3) and take the corrected data in under a new processing id.

### 6.5 Retention

Nothing deletes expired data by itself. Periodically, per work item shown by `list`:

```bash
$PY $S/data_request.py $BASE purge --work-item work-item-ref1 --person <you>
```

Expected `<n> expired processing(s) deleted` and one proof each; treat each as in 6.3, steps 4 and 5.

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

For practising, or for checking this text. Use a database that serves nothing else, and a new folder.

1. Set `INTERGRAX_POSTGRESQL_DSN` to the practice database and `INTERGRAX_POSTGRESQL_SCHEMA` to a new name.
2. Create the starting conditions:

```bash
$PY $S/rehearsal_setup.py --data <new-folder>/data --tenant tenant-rehearsal --workspace workspace-1
```

Expected `READY data=... decisions=... packages=...`. It deploys `ref1`/`dep-1` in LAB with a rollback
target, leaves one start queued and one write open, and holds one synthetic customer file
(`processing-1`, work item `work-item-ref1`). It raises no alert. The approval, malware scan and runtime
builder in it are stand-ins and prove nothing about the real ones.

3. Do procedures 4, 5 and 6 with `--decisions <new-folder>/decisions.json`,
   `--packages <new-folder>/packages`, `--builder rehearsal_parts:stand_in_builder` and
   `--runtime-root <new-folder>/runtime`. The schedule runs every minute from the setup, so `tick` a few
   minutes later shows missed occurrences.
4. Remove the folder and the practice schema afterwards.

A second setup in the same folder or schema is refused: use a new one.
