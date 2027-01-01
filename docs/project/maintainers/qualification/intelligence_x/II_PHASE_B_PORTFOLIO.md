# Intelligence phase B portfolio map (W1..W8)

Working dossier for the consolidated qualification (specification section 1.8b). It holds no results,
no PASS and no acceptance. Rows: [`II_PHASE_B_PORTFOLIO.csv`](II_PHASE_B_PORTFOLIO.csv), one per
acceptance clause. Checker: `tests/unit/docs/test_ii_phase_b_portfolio.py`.

Read `TEST_EXISTS` as "a test asserting the clause exists", never as "the clause holds". `needs`
names what a judged run of the clause requires. Rows were judged by reading tests at `126e9fe37d`.

## Counts

| Wave | TEST_EXISTS | PARTIAL | MISSING | NOT_A_TEST |
|---|---|---|---|---|
| W1 | 1 | 7 | 0 | 29 |
| W2 | 3 | 23 | 0 | 9 |
| W3 | 5 | 12 | 0 | 11 |
| W4 | 4 | 22 | 0 | 10 |
| W5 | 6 | 16 | 0 | 11 |
| W6 | 9 | 18 | 0 | 11 |
| W7 | 3 | 14 | 0 | 12 |
| W8 | 4 | 21 | 0 | 14 |
| All | 35 | 133 | 0 | 107 |

No test-shaped clause is wholly without a test. The weight sits in `PARTIAL`: test doubles, component
seams without a canonical run record, or an assertion that is not made. `NOT_A_TEST` covers records,
reviews, measurement runs and gates.

## Run groups

One `tests/<tier>/<area>` directory per run, explicit files only, no xdist. Order: cheap contracts
first, then the runtime owners, then hosts, then integration.

| # | Area | Files | Waves |
|---|---|---|---|
| 1 | `tests/unit/contracts` | 2 | W2 W4 |
| 2 | `tests/unit/context` | 2 | W5 |
| 3 | `tests/unit/llm_adapters` | 2 | W5 |
| 4 | `tests/unit/tools` | 2 | W8 |
| 5 | `tests/unit/autonomous_work` | 2 | W8 |
| 6 | `tests/unit/benchmarks` | 3 | W1 W3 |
| 7 | `tests/unit/runtime` | 50 | W2..W6 W8 |
| 8 | `tests/unit/applications` | 14 | W2 W4 W6..W8 |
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
fails, that is a product finding, not a reason to weaken it. Paths are under `intergrax/`.

| # | Clause | Code path | Assertion needed |
|---|---|---|---|
| 1 | W6-07 N1 | `runtime/decision_verification_stages/semantic.py`, `independence.py` | An accepting evaluator verdict leaves authority scopes unchanged; a denied effect stays denied |
| 2 | W2-03 N1, P1 | `runtime/execution/child.py`, `execution/budget/ledger.py` | Goal-bound child with exhausted budget is refused; delegate not called; ledger totals unchanged |
| 3 | W2-02 N1, W4-02 N1 | `runtime/execution/child.py` | Child execution without an admitted parent authority is refused; delegate not called |
| 4 | W6-02 N1 | `runtime/execution/compensation_side_effect.py` | Compensation under authority lacking the tool scope never invokes the tool session |
| 5 | W5-03 N1 | `runtime/execution/retry/service.py` (`select_execution_recovery`) | A tool result with unknown effect never selects a retry |
| 6 | W6-03 N1 | `runtime/nexus/execution/graph_executor.py` | After a local retry no consumer reads the invalidated output of the failed step |
| 7 | W5-04 N1 | `runtime/nexus/context/context_distribution.py` | Instruction text in shared context adds no permission scope and no tool |
| 8 | W6-08 N2 | `runtime/human/escalation.py` (`reconstruct_stop`) | Task state, event history and grants are identical before and after reconstruction |
| 9 | W6-08 N1 | `runtime/human/escalation.py`, `execution/budget/ledger.py` | Escalation, answer and resume keep consumed budget; no reset |
| 10 | W4-07 N1 | `runtime/nexus/execution/graph_executor.py` | A blocked branch leaves no open reservation; merge effect applied once |
| 11 | W8-02 P2, N2 | `runtime/execution/child.py`, `execution/budget/` | Reservation exists when the child delegate starts; without one the child is refused |
| 12 | W6-04 N1 | `runtime/nexus/planning/plan_revision.py` (`apply_plan_revision`) | A revision keeps the accepted goal reference; one naming another goal is refused |
| 13 | W3-02 N1 | `runtime/nexus/planning/nexus_plan_bridge.py`, `plan_validator.py` | A repaired plan is checked by the same rule set and still refused when it breaks a rule |
| 14 | W7-01 P1, N1 | `runtime/execution/verified_outcome_feed.py` | Feeding changes no profile pointer or proposal; a signal id is no promotion approval |
| 15 | W7-06 P1 | `applications/_shared/controlled_promotion_wiring.py` | After rollback the resolved profile content equals the prior content, not only the version id |
| 16 | W8-05 P2, N2 | `runtime/task_memory/retention_enforcement.py` | Expired records are not readable by any read path; an authorized trace read succeeds |
| 17 | W6-05 P1 | `runtime/nexus/execution/graph_executor.py` | Independent branches stop at the budget limit while another branch is blocked |

The remaining `PARTIAL` rows need product wiring, a durable owner, a real run, or an external thing
above; their `note` column says which.
