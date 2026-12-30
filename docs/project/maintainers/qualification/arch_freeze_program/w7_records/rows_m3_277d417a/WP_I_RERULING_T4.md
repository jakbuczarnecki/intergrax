# WP-I addendum: FRZ-DEBT-02 and FRZ-DEBT-04 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P316)

Recorded from the independent row auditor's reply (item id in the title). Judged at `origin/development` `f995d383df`.

| Row | Verdict at T4 | Basis |
| --- | --- | --- |
| FRZ-DEBT-02 | **EXCLUDED (X-1)**, unchanged | OD-AF-82 point 2 holds the exclusion for G2 `75879377` and M3 `277d417a70` (register `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:157`). Earlier chain: `OD-AF-35-...md:54,60` and `OD-AF-64-...md:28`. The row is excluded, not passed. The specification text is deferred as DF-236. |
| FRZ-DEBT-04 | **NOT DETERMINABLE (class P)** | `PDC-D6-R024` is settled as RESIDUAL by OD-AF-82 point 4. `EDER-D-0569` still counts as partial (`register.jsonl:808`, `partial_inventory.jsonl:808`), and no point of OD-AF-82 covers it. |

Paths below are under `docs/project/maintainers/qualification/`.

**T3 closing conditions**
- **DEBT-02:** there was none for the row.
- **DEBT-04, `EX-D6-05` / `F-D6-10` with R024 rated:** replaced by the Operator's RESIDUAL decision, so it no longer blocks. `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md:158` still says "PARTIAL" and "not closed", last updated at `026479a8`.
- **DEBT-04, close `EDER-D-0569`:** not met.
  - At development, `check_enterprise_debt_register.py` exits 0.
  - `eder_freeze_counters.py --check` exits 1 (`TRIAGE_PENDING` 1, partial 1).
  - Its substance is available: `EBH_7_B6_T4_VERDICT_RECORD.md` gives B6 PASS at T4 and the merge condition is recorded as met. Run 51984358924 is success (checked with `gh`), with 760 passed, 9 skipped, 0 failed.

**Record change that closes DEBT-04** (all inside `docs/project/maintainers/qualification/`, so the pin holds)

1. `enterprise_debt_register/register.jsonl` line 808:
   - `lifecycle_state` = `CLOSED`, `disposition` = `CLOSED_VERIFIED`.
   - `closure_evidence` = `docs/project/maintainers/qualification/EBH_7_B6_T4_VERDICT_RECORD.md@f995d383df19a844c0ff78e1db3c1e8a42ec1b28`, plus run 51984358924 and artifact sha256 `4ece02d3f0ab51ee5c8f166ea787b3e07cf644aed2c0eb93f3ad5580f8b9941e`.
   - `closed_at_sha` = T4.
   - `closed_by` = the record writer; `reviewed_by` must be someone else.
   - `independent_audit_ref` = the B6 T4 record (needed because `needs_independent_audit` is `yes`).
2. `enterprise_debt_register/partial_inventory.jsonl` line 808: keep the line, set `partial` to `false` and give a new `basis`.
3. Recommended, not needed by either checker: append to `EX-D6-05` that OD-AF-82 point 4 makes `PDC-D6-R024` RESIDUAL, with the limitation (`F-D6-10` LOW, unrated, no PASS).

**This corrects my T3 text.** It said to remove the line from `partial_inventory.jsonl` and to set the row to "closed (`CLOSED_VERIFIED`)". Removing the line would leave one row unassessed. The counter counts a row as FIXED only when `lifecycle_state` is `CLOSED`.

I tried changes 1 and 2 on a scratch copy with placeholder names: both checkers exit 0, with `freeze_ready: true`, partial 0 and undisposed 0. After the real change, DEBT-04 should be **RESIDUAL**, not PASS, because of `PDC-D6-R024`.

**Also seen:** OD-AF-82 point 8 (`EDER-D-0170`, `D-0172` FIXED) is not yet applied; both are still `EXCEPTION_ACCEPTED`. This affects neither row, since both count as disposed. The same holds for `D-0173` (point 9).

**Not verified**
- I ran no test suites.
- I did not re-run or re-parse the B6 replay artifact. The pass counts and digest come from the B6 record, whose auditor judged the dispatch run rather than running pytest himself.
- I did not re-audit the pin ruling or the other rows' carry-forward.

DONE: DEBT-02 EXCLUDED (X-1); DEBT-04 NOT DETERMINABLE (P) until `EDER-D-0569` is recorded closed, then RESIDUAL
