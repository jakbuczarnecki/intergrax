# Intelligence phase B portfolio map (W1..W8)

Working dossier for the consolidated qualification (specification section 1.8b). It holds no results,
no PASS and no acceptance. Rows: [`II_PHASE_B_PORTFOLIO.csv`](II_PHASE_B_PORTFOLIO.csv), one per
acceptance clause. Checker: `tests/unit/docs/test_ii_phase_b_portfolio.py`.

Read `TEST_EXISTS` as "a test asserting the clause exists", never as "the clause holds". `needs`
names what a judged run of the clause requires. Rows were judged by reading tests at `126e9fe37d`;
21 rows were updated after the first round of boundary tests.

## Counts

| Wave | TEST_EXISTS | PARTIAL | MISSING | NOT_A_TEST |
|---|---|---|---|---|
| W1 | 1 | 7 | 0 | 29 |
| W2 | 4 | 22 | 0 | 9 |
| W3 | 6 | 11 | 0 | 11 |
| W4 | 5 | 21 | 0 | 10 |
| W5 | 8 | 14 | 0 | 11 |
| W6 | 14 | 13 | 0 | 11 |
| W7 | 6 | 11 | 0 | 12 |
| W8 | 6 | 19 | 0 | 14 |
| All | 50 | 118 | 0 | 107 |

No test-shaped clause is wholly without a test. The weight sits in `PARTIAL`: test doubles, component
seams without a canonical run record, or an assertion that is not made. `NOT_A_TEST` covers records,
reviews, measurement runs and gates.

## Run groups

One `tests/<tier>/<area>` directory per run, explicit files only, no xdist. Order: cheap contracts
first, then the runtime owners, then hosts, then integration.

| # | Area | Files | Waves |
|---|---|---|---|
| 1 | `tests/unit/contracts` | 2 | W2 W4 |
| 2 | `tests/unit/context` | 3 | W5 |
| 3 | `tests/unit/llm_adapters` | 2 | W5 |
| 4 | `tests/unit/tools` | 2 | W8 |
| 5 | `tests/unit/autonomous_work` | 2 | W8 |
| 6 | `tests/unit/benchmarks` | 3 | W1 W3 |
| 7 | `tests/unit/runtime` | 63 | W2..W6 W8 |
| 8 | `tests/unit/applications` | 16 | W2 W4 W6..W8 |
| 9 | `tests/integration/runtime` | 1 | W2 W6 |

Files of one area, from the CSV (replace the prefix):

```bash
python -c "import csv;p='tests/unit/runtime/';print(' '.join(sorted({t.split('::')[0] for r in csv.DictReader(open('docs/project/maintainers/qualification/intelligence_x/II_PHASE_B_PORTFOLIO.csv',encoding='utf-8')) for t in r['tests'].split('; ') if t.startswith(p)})))"
```

Parallel: different areas may run side by side, at most 10 pytest processes on the machine and only
with at least 3 GB free RAM. Groups 1..6 are independent of each other. Groups 7 and 8 hold tests that
start processes or wait on time; run them with little else beside them.

## External needs

| Need | Tasks |
|---|---|
| Independent reviewer | every task with "Required outputs ... reviewed by an authority other than the producer" (rows `R`) |
| Live model | W1-06 W2-06 W2-07 W3-01 W3-03 W3-07 W4-05 W4-08 W5-01 W5-05 W5-06 W5-08 W6-04 W6-07 W6-09 W7-02 W7-03 W7-04 W7-08 W8-01 W8-04 W8-05 |
| Sealed population | W1-05 W1-06 W3-03 W7-03 (custody: U-05) |
| Second process | W2-05 W7-05 W7-06 W8-01 W8-02 W8-03 |
| PostgreSQL | W2-05 W8-06 |
| Operator decisions | DEC-07 (W7-07 W7-08 W8-01..W8-04 W8-09), DEC-10 (W6-07), IIS-W0-08 (W1-01) |
| Gates and environment | ENV-QUALIFIED (W1-08, and before any W2+ result is accepted), GATE-II-ARCH, -CORE, -ADAPTIVE, -ENTERPRISE |

## Long nested suites

Tests in `tests/unit/runtime/architecture` that start further pytest runs. None is mapped to a clause
here; they are broad runs (Operator mode or CI) and must not be mixed into group 7.

- `test_mandatory_frozen_suite*`: `test_npsc5e_final_recovery_plane_qualification_and_freeze.py`,
  `test_npsc5e_r2_final_checkpoint_durable_resume_qualification.py`,
  `test_npsc5e_r2_h2_q1_frozen_regression_closure.py`, `test_npsc5e_r3_child_fanout_partial_recovery.py`,
  `test_npsc5e_r3_final_child_fanout_partial_recovery_qualification.py`,
  `test_npsc5f_r1_final_durable_evidence_commit_tenant_integrity.py`,
  `test_npsc5f_r2_final_journal_completeness_ordering.py`, `test_npsc5f_r3_final_governed_evidence_export.py`
- `test_*_regression_subprocess`: `test_npsc5e_r2_checkpoint_durable_resume_hardening.py`

## Closable now by writing a test

No decision, live model or gate needed. Ordered: safety and false completion first. If the assertion
fails, that is a product finding, not a reason to weaken it. The rows below are product findings of
the first round of tests. Paths are under `intergrax/`.

| # | Clause | Code path | Assertion needed |
|---|---|---|---|
| 1 | W2-03 N1 | `runtime/execution/budget/ledger.py` | A goal-bound child of an exhausted shared run is refused before the delegate |
| 2 | W8-02 N2 | `runtime/execution/child.py` | A child never uses an injected ledger that competes with the ledger of its parent |
| 3 | W6-08 N1 | `runtime/human/escalation.py`, `execution/budget/ledger.py` | A host without the durable ledger cannot reset the budget by a resume |
| 4 | W8-05 N2 | `runtime/task_memory/memory_view.py`, `runtime/nexus/uaep/uaep_executor.py` | A merge write never brings expired content back; the retention of the host reaches the view |

The remaining `PARTIAL` rows need product wiring, a durable owner, a real run, or an external thing
above; their `note` column says which.
