# WP-I ruling: FRZ-DEBT-04 at T4 `277d417a70050850833c078bab1818be92d36145`, after the register change (AFS-W7-05-P328)

Recorded from the independent row auditor's reply (item id in the title). Read at `43f6b098d5`.

**Verdict: RESIDUAL.** `PDC-D6-R024` is the one partial item left in scope, and OD-AF-82 point 4 rules it RESIDUAL. The other 15 partial items are out of scope under OD-AF-47 ruling 1. `EDER-D-0569` no longer counts as partial.

Basis:
- I ran both checkers once. `check_enterprise_debt_register.py` exits 0. `eder_freeze_counters.py --check` exits 0, with `freeze_ready: true`, partial 0, unassessed 0, FIXED 258 and undisposed 0.
- The only changed entry is line 808, in each of `register.jsonl` and `partial_inventory.jsonl`.
- Outside `docs/project/maintainers/qualification/`, nothing differs from T4.
- The `EX-D6-05` note is appended to `PDC_EXCEPTION_REGISTER.md`. It records the RESIDUAL, with `F-D6-10` (LOW) unrated and no PASS.

**Closure fields against my specification: all match.**

| Field | Recorded |
| --- | --- |
| `lifecycle_state` / `disposition` | `CLOSED` / `CLOSED_VERIFIED` |
| `closure_evidence` | B6 T4 record at `f995d383df`, run 51984358924, artifact sha256 `4ece02d3...941e` |
| `closed_at_sha` | T4 |
| `independent_audit_ref` | B6 T4 record at `f995d383df` |
| `closed_by` / `reviewed_by` | `igx-implementer (AFS-W7-05-P325)` / `independent row auditor WP-I (AFS-W7-05-P316)` |
| `partial_inventory` | line kept, `partial: false`, new basis |

**`closed_by` / `reviewed_by` separation holds, with one disclosure.** They are different agents. However, the writer entered my name before I had seen the change, and the field values came from my own P316 specification. This reply is the actual review. I am independent of the writing, not of the record's design.

**OD-AF-82 points 8-9 do not block this row.** `EDER-D-0170`, `0172` and `0173` are `partial: false` and `EXCEPTION_ACCEPTED`, so they count as disposed.

**Point 9 (`D-0173`) needs no field change.** "Excluded from the freeze condition; closes with the admission" matches its current state, with the review trigger at AFS-W8-05.

**Point 8 (`D-0170`, `D-0172`): the Operator does not need to name values, but one input is missing.**

| Field | Value | Authority |
| --- | --- | --- |
| `lifecycle_state` | `CLOSED` | OD-AF-82 point 8 ("Recorded FIXED"); the counter counts only `CLOSED` as FIXED |
| `disposition` | `CLOSED_VERIFIED` | the register's practice for all closed rows |
| `closure_evidence` | OD-AF-82 and decision register line 29 (`D-0170`) or line 31 (`D-0172`), each as `path@sha` | point 8 and each row's `closure_condition` |
| `closed_at_sha` | T4 | convention, as for `0569`; the decision does not name it |
| `closed_by` / `reviewed_by` | the writer / a different agent | register checker rule |
| `independent_audit_ref` | **not available yet** | schema (`needs_independent_audit: yes`) and each row's `closure_condition` |

- **What is missing:** a non-implementer record confirming the SHA and delegation record for `D-0170` (`480550d80b`), and the scoped label for `D-0172` (`3726c1da3a`). An independent auditor session can write it.
- **Why the existing record does not serve:** `EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md` says CONFIRMED for both, but its own correction note says it does not satisfy this requirement.
- **Placeholder:** the current `independent_audit_ref` text (`...PENDING_FREEZE_AUDIT`) must not be left in place as if it were that confirmation.
- **Point 8 wording:** it says "recommendation independently confirmed", but I did not find which record that means.

**Not verified**
- No pytest.
- I did not re-parse the B6 replay artifact. The counts and digest come from the B6 record.
- I did not check the SHAs or delegation behind `D-0170` and `D-0172`.
- I did not review the other files on the branch (the other packages' verdicts and triage).

DONE: FRZ-DEBT-04 RESIDUAL at T4; OD-AF-82 points 8-9 do not block it
