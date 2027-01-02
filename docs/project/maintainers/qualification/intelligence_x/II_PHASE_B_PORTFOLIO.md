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
| W2 | 14 | 12 | 0 | 9 |
| W3 | 12 | 5 | 0 | 11 |
| W4 | 18 | 8 | 0 | 10 |
| W5 | 15 | 7 | 0 | 11 |
| W6 | 15 | 12 | 0 | 11 |
| W7 | 7 | 10 | 0 | 12 |
| W8 | 8 | 17 | 0 | 14 |
| All | 90 | 78 | 0 | 107 |

No test-shaped clause is wholly without a test. The weight sits in `PARTIAL`: test doubles, component
seams without a canonical run record, or an assertion that is not made. `NOT_A_TEST` covers records,
reviews, measurement runs and gates.

## Run groups

One `tests/<tier>/<area>` directory per run, explicit files only, no xdist. Order: cheap contracts
first, then the runtime owners, then hosts, then integration.

| # | Area | Files | Waves |
|---|---|---|---|
| 1 | `tests/unit/contracts` | 2 | W2 W4 |
| 2 | `tests/unit/context` | 4 | W5 |
| 3 | `tests/unit/llm_adapters` | 3 | W5 |
| 4 | `tests/unit/tools` | 2 | W8 |
| 5 | `tests/unit/autonomous_work` | 2 | W8 |
| 6 | `tests/unit/benchmarks` | 3 | W1 W3 |
| 7 | `tests/unit/runtime` | 78 | W2..W6 W8 |
| 8 | `tests/unit/applications` | 27 | W2 W4 W6..W8 |
| 9 | `tests/integration/runtime` | 1 | W2 W6 |
| 10 | `tests/integration/distributed` | 4 | W8 |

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
| PostgreSQL | W2-05 W8-01..W8-04 W8-06 |
| Operator decisions | DEC-07 decided 2027-01-02 (option B; its one-host multi-process tests for W8-01..W8-04 are built; no qualified run), DEC-10 (W6-07), IIS-W0-08 (W1-01) |
| Gates and environment | ENV-QUALIFIED (W1-08, and before any W2+ result is accepted), GATE-II-ARCH, -CORE, -ADAPTIVE, -ENTERPRISE |

## One acceptance round

Preparation, not a decision. It groups the rows by the `needs` column of the CSV so that each reviewer,
run and signature is asked for once. Nothing below has started; no row is VERIFIED or ACCEPTED.
"Tests written, not run" in older task notes predates local diagnostic runs, which are not acceptance
evidence either.

Starts when: Enterprise Campaign evidence is delivered (ECS-S7-08, ECS-S7-09), the FOUNDATION-ACCEPTED
record is verified independently, and the Operator has signed GATE-II-ENTRY with AUTH-W1.

| Step | What | Rows | Who |
|---|---|---|---|
| 1 | Review of the W1 records: as-built map, ownership, connectivity, scope; custody of the populations | W1-01..W1-05 | independent reviewer, one sitting |
| 2 | Baseline run at the recorded SHA with the harness of this branch; a second run for its spread | W1-06 | runner with a live model, then the reviewer |
| 3 | Threshold lock, including the interval level (90% or 95%) | W1-07 | Operator, before any candidate number is seen |
| 4 | Environment check and GATE-II-ARCH | W1-08, W1-09 | independent reviewer, then Operator |
| 5 | Candidate fixed: `development` merged in, sealed public manifest committed, one SHA | - | integrator |
| 6 | Run groups 1..10, the nested suites and the second-process and PostgreSQL rows, all failures collected | every row with a test | CI or Operator-mode run |
| 7 | Live and sealed wave runs, one campaign, recorded per wave | rows with `live model` or `sealed population` | custodian and runner, not the producer |
| 8 | One repair batch; only touched rows run again | failures of 6 and 7 | producer repairs, reviewer confirms scope |
| 9 | Review of the task outputs per wave, W2 to W8 in order | all `R` rows | independent reviewer |
| 10 | Gate signatures in order: CORE (W4-08), ADAPTIVE (W7-08), ENTERPRISE (W8-09) | gate rows | Operator |

DEC-07 (option B) and the custody choice U-05 were decided on 2027-01-02. DEC-10, a named custodian and the custody medium and account are needed before step 7; without them only their own rows wait.

Publication order assumed for planning: Enterprise Campaign, Adaptive Harness, Intelligence, Scenario
Factory. The first three share product files, so step 5 comes after the first two are on `development`,
and the overlap is compared file by file then. Another order changes step 5 only.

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

## Closable without a model, a gate or a reviewer

The rows that lacked a run through the shipped composition now have one. Three other rows wait for a choice, because the stricter behaviour
contradicts existing tests. Paths are under `intergrax/`.

| # | Clause | Code path | Present behaviour and the choice |
|---|---|---|---|
| 1 | W2-03 N1 | `runtime/execution/budget/ledger.py` | A child without a declared reservation is admitted under an exhausted run and cannot spend; refusing it at the grant changes what existing tests assert |
| 2 | W8-02 N2 | `runtime/execution/child.py` | Shipped ports charge the run; a ledger injected directly into the child runner still wins, and existing tests rely on it |
| 3 | W6-08 N1 | `runtime/execution/budget/ledger.py` | A resume after a process restart keeps the budget only with the durable ledger |

The remaining `PARTIAL` rows need product wiring, a durable owner, a real run, or an external thing
above; their `note` column says which.
