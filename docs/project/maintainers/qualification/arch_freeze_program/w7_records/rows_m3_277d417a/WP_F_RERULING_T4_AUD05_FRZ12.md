# WP-F addendum 2: FRZ-AUD-05 and FRZ-FRZ-12 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P321)

Recorded from the independent row auditor's reply (item id in the title).

**FRZ-AUD-05 and FRZ-FRZ-12 are both PASS at T4.** Nothing was committed or rerun.

| Row | Verdict | Basis |
| --- | --- | --- |
| FRZ-AUD-05 (every report attributable to exact SHA) | **PASS** | In `enterprise_audit_report.json`, `current_sha`, `execution_manifest.audit_execution_sha` and `execution_manifest.qualification_sha` all equal T4. `enterprise_audit_report.md` shows the same current SHA. The job log prints `SHA under test: 277d417a70…`, checks that `HEAD` equals it, and checks out the commit of #2350. |
| FRZ-FRZ-12 (full enterprise audit green on exact freeze SHA) | **PASS** | FULL mode, `certifying_run: true`, `status: PASS`, `exit_code: 0`, no findings. In `enterprise_audit_outcomes.json`, all 91 distinct checks have `executed: true`, `skipped: false`, `exit_code: 0` and no findings. |

**Supporting facts**
- The audit code, its tests, `scripts`, `intergrax`, `.github` and `governance` are unchanged from T3 to T4.
- The sync extras, the test step and the FULL command match `enterprise-audit-nightly.yml`.
- The check manifest digest is `81c2635e…`, the same as at T3, and 31 domains are accounted for.
- The artifact digest reported by the GitHub API equals yours (`sha256:49d0cf647b22ba82fff12658cce848310c3a48e69da258c6918cd16f81c310bb`).

**Limitations and skips** (neither affects a row)
- "Path B: FRZ-PRD live qualification dimension remains OPEN" concerns a product readiness dimension, not whether this audit was green or which SHA it ran on.
- The ECAP-P2 limitation says an older PASS does not carry to the current head. This run is at T4 itself.
- The 189 skips (with 433 passed) are in the qualification suite step, not in the audit's 91 checks. They are 93 integration, 91 acceptance and 5 L3 tests.
- 182 of them need `ENT_AUDIT_X_SEMANTIC=1` or `ENT_AUDIT_X_GATE_MATRIX=1`. The other 7 need long-run flags, Windows or a production decision.
- Two of the skipped L3 cases are certifying FREEZE-mode tests. No FREEZE-mode audit ran at T4. The matrix asks for a "FREEZE/FULL run green at the freeze SHA", so FULL is enough.

**What does not match**
- **The run as a whole concluded `failure`.** Job `ent-audit-full` succeeded, but `reg07-delta` failed with two red tests (`reds.txt`):
  - `test_npsc5f_final_head_matches_origin_development`: a branch position check that has been recorded as red before.
  - `test_the_shipped_context_entry_point_does_not_block_a_strict_catalog`: an earlier record traced a failure of this test to a locally installed reference plugin. I did not diagnose this one.
- I did not find either test named in the T4 red-set addendum. My earlier "unclassified known reds 0" covers the register and the runs that addendum names, not this run. Both need a classification.
- The run's head is `70ea1ad6` on `afs-w7-m3-evidence-run`, with event `pull_request`. The job itself checks out T4.
- `enterprise_audit_outcomes.json`, `frz_coverage.v1.json` and `vbn_domains.v1.json` carry no SHA field. They are tied to T4 only through the artifact and its name. The two reports do carry it (LOW).
- The audit does not exercise every FRZ criterion. `frz_coverage.v1.json` has 6 `stage_gate_only` entries that include AUD and FRZ-FRZ criteria, so its green result is not evidence for those rows.

**Not verified**
- I did not recompute the artifact zip digest from the extracted files.
- I did not judge the content of the 91 checks, their output tails beyond a keyword scan, or the VBN domain entries one by one.
- I did not read the logs of the other four jobs.
- I ran no tests.

DONE: FRZ-AUD-05 PASS, FRZ-FRZ-12 PASS at T4; run 52013211953 has two reds outside the audit job that still need classification
