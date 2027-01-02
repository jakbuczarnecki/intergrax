# Second rehearsal of the SFX operations runbook (SIMULATED, synthetic data)

- Date: 2027-01-02, about 03:35-03:42 local
- Text: commit 92857e0b0b9bd7e00ff4634259652d39b0ef956c (worktree sfx-r1-sandbox, unchanged)
- Who: agent playing the on-call operator (SIMULATED). No real owner, customer or sub-processor was contacted.
- Source: the runbook only. No script source, code, other documents or earlier record opened.
- Saved files (the full console output is not saved): evidence/, proof.txt, suspend.out, env.sh (shell variables kept in a file because each call was a new shell).
- Identity typed: sim-oncall. Port 54343; PostgreSQL on 5432 not touched; no password or pgpass used.

## Preparation (section 8) - PASSED
- Step 1-2: initdb and pg_ctl start as written: exit 0. About 20 s.
- Step 3: rehearsal_setup.py: READY line, 13 s. status showed dep-1 ACTIVE, one queued start, one IN_PROGRESS write; alerts said "no alert record ..." as promised.

## Part 1, incident (procedure 4) - PASSED
- suspend: SUSPENDED, confirmed_after_ms=109 of 1000, runs and writes listed as promised. status showed suspended and the start STALE.
- keep (report.txt, then answer.txt): KEPT, versions 2 and 3; sha256sum matched. show/status saved.
- Write reconcile: answer invented (SIMULATED: did not arrive); the write stays IN_PROGRESS as the text says.
- rollback: ROLLED_BACK now=1.0.0, still suspended; status confirmed. resume --reason rolled-back: RESUMED version=4, state ACTIVE.
- Final incident.json and status.txt saved over the step 3 copies after recovery.
- Told (on paper only): scenario owner, customer incident contact.
- Ended well: yes, visible in status.

## Stale start and Part 2, recovery (procedure 5) - PASSED
- reconcile without --sent: NOT_MEASURED, missed=[]. With a three-line sent file: CHECKED_AGAINST_SOURCE, the two unrecorded keys listed (request-1 correctly not).
- tick: complete=True, one started, two missed occurrences; a second tick: missed=0. anomalies: 4 MISSED_START lines.
- start with new ids request-1b (stale one) and request-lost-b (missed person start): STARTED, both shown as queued without STALE; the old STALE line stays. Replacements: request-1 -> request-1b, request-lost -> request-lost-b.
- Missed event: no command, as the text says; sender would send a new event id (SIMULATED, not done). Missed schedule occurrences: left to the scenario owner.
- Told: scenario owner (anomaly list), on paper.
- Ended well: yes. Nothing runs the queued starts (no worker), as section 1 says.
- Not exercised: accept-clock, complete=False, refused.

## Part 3, deletion (6.1, 6.3) - PASSED
- list: processing-1 OPEN. delete: OWNED_STORES_ERASED, exit 0. verify > proof.txt: VERIFIED plus the same proof. list: ERASED, 0 contents held, erased digest.
- NOT_PROVEN lines: to be passed to sub-processors, factory operator, data person (on paper only). Customer answer would state source content erased and verified, and list the rest as not proven. The written request and entitlement check were simulated.
- Extract (6.2) not run: the order did not ask for it.
- Told: person responsible for personal data, factory operator (on paper).
- Ended well: yes by verify; full "Done when" (external confirmations) cannot be met in a rehearsal.

## Removal (section 8 step 5) - PASSED
- pg_ctl stop exit 0, .tmp/practice removed, variables unset, no listener on the port, sandbox git status clean.

## Findings
No BLOCKS, no MISLEADS.
1. MINOR - "`pg_ctl` ends with `server started`." On this Windows the message is localised (Polish) with broken characters; success was told by the exit code, which the text does not mention.
2. UNCLEAR (rehearsal only) - "Do procedures 4, 5 and 6 with ..." Section 8 gives no customer report, no sent-list, no evidence folder and no stand-ins for the owners' answers (write reconcile, owner agreement, written deletion request). I invented them. A practising operator may also not know that the evidence folder lies outside step 5's removal if placed outside $PRACTICE.
