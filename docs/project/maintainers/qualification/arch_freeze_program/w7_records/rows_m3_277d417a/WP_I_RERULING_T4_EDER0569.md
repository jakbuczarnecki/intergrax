# WP-I ruling at T4: closure of `EDER-D-0569` (AFS-W7-05-P333)

Saved by the orchestrator from the WP-I row auditor's reply; the text is the auditor's. It supersedes the closure recommendation in `WP_I_RERULING_T4.md` and the premise of `WP_I_RERULING_T4_DEBT04.md`.

**Ruling on `EDER-D-0569` (AFS-W7-05-P333): no, it may not be recorded CLOSED on this basis.** This reverses what I said at T3, in P316 and in P328. I treated run 51984358924 plus the B6 audit as meeting the closure condition without checking what limitation the row records.

**Reading of `closure_condition`:** "independent B6 re-execution of the suite at the freeze pin … incl. replay dispatch" requires the independent B6 side to have the suite executed again. Auditing a run that someone else dispatched is not that.

**Authority**
- The row comes from `A2-LIM-0458`: "Auditor did not fully re-execute the suite; GHA run is external to the repo".
- That limitation's source is `EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:16`. The auditor then inspected a GHA L3 artifact (run 41238620036), "not a full independent pytest re-execution of the entire suite by the auditor".
- The T4 evidence is the same kind: a GHA L3 run, audited from its artifact. Accepting it would close the limitation with what already existed when it was written.
- The AFS-W2-03 final application wrote the condition to require more than that (`closure_condition_basis`, `w2_03_final/b2.jsonl`).
- The B6 auditor says their verdict must not be cited as an auditor's re-execution. I found no decision or specification text that reads the condition more loosely.

**Values the row should have:** restore line 808 of both files exactly as on `origin/development`.

| Field | Value |
| --- | --- |
| `lifecycle_state` / `disposition` | `TRIAGED` / `TRIAGE_PENDING` |
| `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by`, `independent_audit_ref` | `null` |
| `reopen_condition` | "Reopen if any cited evidence path changes after closure without a linked update row, or if the consistency check re-opens the row; or if the closing SHA is no longer an ancestor of the freeze candidate." |
| `reopen_condition_basis` | `DEFAULT_POLICY (source states none)` |
| `partial_inventory.jsonl` | `partial: true`, with the old basis text |

The `EX-D6-05` note can stay.

**FRZ-DEBT-04 at T4: NOT DETERMINABLE (class E).** `PDC-D6-R024` remains settled as RESIDUAL by OD-AF-82 point 4. `EDER-D-0569` counts as partial again, so `eder_freeze_counters.py --check` will exit 1 (DF-174 records this for this row).

**Smallest closing action, no Operator decision needed:**
1. An independent B6 auditor session dispatches the `ebh7_p3_l3` replay itself, with `TEST_EXECUTION_SHA` = T4, and judges that run's artifact. I read this as meeting "re-execution … incl. replay dispatch"; no authority I found says so expressly. A full local run by the auditor would be stricter, but it is a heavy run reserved for Operator mode.
2. Record the result under `docs/project/maintainers/qualification/`, so the pin holds.
3. Close the row citing that record and run. Use the B6 auditor's `closure_evidence` text for the merge condition, updated with the new run and digest, and their `reopen_condition` addition. Set `reopen_condition_basis` to `DEFAULT_POLICY (source states none) plus the freeze-pin and B6 merge-condition triggers added at closure`.

Separately, the Operator could accept run 51984358924 as sufficient, or accept the row as an exception. I assume neither.

**Also:** the P316 text saved on the records branch (`WP_I_RERULING_T4.md`) recommends the closure and needs a superseding note.

**Not verified**
- I did not re-check the B6 auditor's merge-condition results (the 25 blobs, the allowlist or the digests).
- I did not read the PR 2355 reviewer's comment.
- I ran no tests or checkers this round.
- I did not confirm who dispatched run 51984358924 beyond the B6 auditor's statement and your message.

Nothing was committed.

DONE: `EDER-D-0569` may not be CLOSED on the present evidence; revert line 808; FRZ-DEBT-04 NOT DETERMINABLE (E) at T4
