# EDER non-author read of fix-settled and ALREADY RESOLVED rows (AFS-W2-03, record P19)

## Reader and revision

- Reader: an `igx-implementer` sub-agent (AFS-W2-03-P19), implementer session `local_a107a227-4b62-4408-a894-686a2b04748a`. It wrote none of the fixes of P6, P7, P12 to P17, none of the rows and none of the cited roadmap or qualification text. It is a sub-agent of the same programme, so this is not organisationally independent and not a G6 audit (register README section 6 asks a reviewer who is not the implementer; `needs_independent_audit=no` for every row closed here). The same agent records the register update; `closed_by` and `reviewed_by` name the recording role and the reading role, and the record says so.
- Revision read and tested: `23de16074b8c5b8ff5891e33ce9e063bd97b6696` (`development`, includes PR 1868). One later commit on `origin/development` (`fd66b447c`, AFS-W2-08-P62) was not read; it touches none of the files cited below (checked with `git diff --stat`).
- RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`. Test transcript: `EDER_P19_GATE_RUNS.txt` (same folder).
- No product code, no test and no `closure_condition` was changed. No `EXCEPTION_ACCEPTED`, `ACCEPTED_*` or `DEFERRED_*` was written.

## Which rows the fixes touch

PR bodies name these EDER rows: P6, P16, P17 -> EDER-D-0072; P7, P16 -> EDER-F-0141; P16 -> EDER-F-0140; P13 -> EDER-D-0135; P14 -> EDER-F-0149. P12 and P15 (store durability) name no row; the register row for that defect is EDER-D-0085 (and EDER-F-0111). Rows with `needs_independent_audit` yes or tbd (F-0111, F-0140, F-0141, F-0149) cannot move to CLOSED by this read (README section 6, schema requires `independent_audit_ref`); they stay as they are.

## Verdict table

| Row | Closure condition (short) | Fix commit (ancestor of development) | Evidence read at `23de16074` | Verdict |
|---|---|---|---|---|
| EDER-D-0072 | both `_execute_once` branches symmetric, committed passing test covering both; Batch A-E L2 sets extended so a reintroduced asymmetry fails a test | `02f3d12ac` (P6 helper and test), `3e91b79a0` (P17: test added to Campaign B R10), `0102b241d` (P16) | `invoker.py:1925` one helper used at `:2028`, `:2110`, `:2122`; the P6 test file 9 passed, with the late-completion call site changed to inline `mark_failed` 2 cases fail (mutation by this reader, file restored with `git checkout`); `campaign_b_w2_manifest.v1.json` R10 (AB-08) lists the P6 test next to `test_tools_side_effect_safety.py` (the Batch B L2 file, `AUD-TOOLLIFE/FINDINGS.json` F-01) and the c0 invoker test | CLOSED, with one reading stated: no tracked file enumerates a "Batch A-E L2 union" (`HIST01_TOOL_LIFE_INDEPENDENT_AUDIT.md:36` lists it as not run), so R10 is the only enumerated L2 set that could be extended and it was |
| EDER-D-0753 | table and ledger show one status for R2-R2 and R3-P0; listing shows no row with two statuses | roadmap text (no code) | RM:343-344, :523, :530 CLOSED via descendant; ledger :2151 and :2157 record the REJECTED audit event at the rejected SHA and say in the same row that the parent is CLOSED through the descendant; :2159 CLOSED | CLOSED (a SHA-scoped REJECTED event row that names the closed parent is read as history, not as a second status) |
| EDER-D-0759 | delta audit, or roadmap row restricts claim to install/bind/enable at `552e37984` with changed paths listed | `bc7739c07` (extension), `b78241673` (scope note), both ancestors | RM:570 "lifecycle install/bind/enable only", baseline `552e379845a9`, scope note naming `host_lifecycle.py`; `test_d1_skill_lifecycle.py` 17 passed. `git diff 552e37984..HEAD -- intergrax/skills` shows 9 more changed files that the row does not list | CLOSED, with the limit stated: the row lists the path the condition is about; the other skill paths are outside the install/bind/enable claim |
| EDER-D-0762 | F-03 claim validated or withdrawn in the roadmap row; reconciliation doc section 0 updated | docs only | RM:570 "replacing the unverified 'external independent review' claim (no such review artefact exists in the repository)"; `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:23-25` section 0 says the same; signed text and `AUDIT_REPORT.md` exist | CLOSED |
| EDER-D-0777 | roadmap and ledger name B6 `add6a6ce` as earlier audit of TES `b5c2481d`, attestation of TES `32a96334` as W3 `fd572895` + W4 `5f178174`; three SHAs resolve | docs only | RM:579 and :2244 contain exactly that text; all five SHAs resolve as commits; `add6a6ce` is an ancestor; `ENT_AUDIT_X_IIAC_CLOSURE_MATRIX.md:13,64`, `SHA_LADDER.md:60` agree | CLOSED |
| EDER-D-0785 | row cites the owner file by path and SHA; citation resolves | docs only | RM:2253 cites `PRE_ENT_WAVE6_CROSS_AUDIT_REPORT.md` by link, AUDIT_HEAD `f4ca1c864`, publication `2e0b708ff`, batch `ba7f1c111`; file exists and names `f4ca1c864` as its pin; the three SHAs resolve and are ancestors | CLOSED |
| EDER-D-0659 | named two-process fencing test passes at an exact SHA with log; adversarial case on real code; findings row updated; gap register row L132 shows the result | `f01721ac6` (test), cited by earlier triage | `test_d7_fencing_two_process.py` 2 passed (transcript); `PDC_P7_D7_AUDIT_REPORT.md:48` R012 PASS_SCOPED; `PDC_GAP_REGISTER.md:132` names the test and has no result (no row of that file has a result column) | KEEP OPEN: the clause "gap register row shows the result" is not met; the owner adds the result or decides it is met by the audit report row |
| EDER-D-0660 | tracked Operator decision on commissioning graceful shutdown; if commissioned, drain test passes | `3225fdb64`, `44bccb21c` | no tracked commissioning decision (`PDC_DOMAIN_CERTIFICATION_MATRIX.md:45` is PASS_SCOPED by earlier authorization); `test_xd05_drain_background_work.py` passes but `tests/unit/queueing/test_rw_recovery_no_double_execution.py` has 2 failed at this SHA (`test_rw_rec_01_stop_then_start_never_two_consumers`, `..._01b_...`: `AttemptLifecycleError` from `admission_wiring.py:48`) | KEEP OPEN: needs an Operator decision record; plus a red on development in the file the earlier triage cited as the fix evidence (pre-existing, not repaired here) |
| EDER-D-0769 | gate run of the global NPSC allowlist at an exact SHA with committed log, closure text cites it | none | both named files 31 passed (transcript); RM:575 and :2240 still say "global NPSC allowlist FAIL retained" and cite no run | KEEP OPEN: missing a committed gate run log of the allowlist gate and closure text that cites it |

Counts: 6 rows closed (D-0072, D-0753, D-0759, D-0762, D-0777, D-0785), 3 of the eight ALREADY RESOLVED rows kept open (D-0659, D-0660, D-0769).

## Rows touched by the fixes that stay open

- EDER-D-0085 (left open by order): the guard file `test_skill_execution_pinning_durability_guard.py` 12 passed at `23de16074`; P9 reading and mutation show the condition content met for the SKILL pin stores, and P12 and P15 extended the same derivation to the profile stores. Report: this row looks fixed; it was not closed here by order.
- EDER-D-0135 (left open by order): PR 1809 composes the audit trail; `test_d6_audit_trail_durable.py` and `test_rw_supply_host_strict_security_composition.py` results are in the transcript. Its condition also needs the `PDC_GAP_REGISTER.md` and `PDC_P7_D6_AUDIT_REPORT.md` updates, not read here. Report: possibly fixed in product code; the documentation clauses are open.
- EDER-F-0111, F-0140, F-0141, F-0149: need an independent audit or an audit decision; not closable by this read.
- Rows of the P10 packet other than the eight named: not touched. Of the eight, five were closed and three kept open as above; the packet itself routes the eight to a reviewer.

## Item 3: `ExecutionAggregateAccounting` default (still a defect on the strict path)

Read at `23de16074`.

- Not true any more: the accounting can be durable. `execution/budget/aggregate_accounting.py:348-370`: every mutation is appended to the store and the constructor replays it, so a scope reopens with its consumption; `owner_accounting_factory.py:51` uses `SqliteAccountingEventLog` when a database path is given; `tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py::test_durable_owner_survives_restart_and_is_append_only` pins this.
- Still a defect: durability depends on the environment variable `INTERGRAX_AGGREGATE_ACCOUNTING_DB` (`owner_accounting_factory.py:28,64-72`). `search_controller.py:341-343` takes `build_owner_accounting_from_environment()` when no owner is injected; with the variable unset `owner_accounting_factory.py:51` silently builds `InMemoryAccountingEventLog()`. No `is_durable` or strict-posture check exists anywhere under `execution/budget` or in the controller, so on the strict path a missing variable gives an in-memory accounting that is empty after a restart, with no refusal. The docstring at `owner_accounting_factory.py:63` ("fail closed when unset") is true only for the price table (unpriced models block admission), not for the store.
- Resume: a search run itself does not resume. `search_controller.py:348` creates a new `run_<uuid>` on every `run()`; only the accounting scope (tenant, workspace, accepted scope ref) carries consumption across a restart, and only with the durable store.
- Suggested separate fix (not made here): in `build_owner_accounting_from_environment` and the controller default, refuse an unset or non-durable store under the strict posture, in the manner of `kv_store_survives_process_restart`, with a negative test.

## Limits

- Reader is an agent of the same programme and session as the P5 to P17 items; not organisationally independent, not a G6 audit. The register rows say so.
- `tests/unit/queueing/test_rw_recovery_no_double_execution.py` was run twice (once in the transcript, once to read the failure cause); the failure is the same.
- The 3-GB RAM floor held (about 8.7 GB free at start). A missing run is "not run", never a pass.
