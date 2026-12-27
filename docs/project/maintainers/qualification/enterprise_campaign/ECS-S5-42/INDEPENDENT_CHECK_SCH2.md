# ECS-S5-42-SCHV2: independent check of the second scheduler repair and the small-defects package

- Subject: `807539b774b4b6c79c31c241aae1d77048059183`. SCH2 = `0169ed89f7..807539b774`, MIN = `4f4247d8df..0169ed89f7`.
- Checker: a separate AI review session that did not write the changes. Static reading only, no test, SQL statement or host was run. Not an external audit.
- Recorded by the orchestrator from the checker's report.

**Verdict SCH2: CONFIRMED WITH FINDINGS. Verdict MIN: CONFIRMED WITH FINDINGS.** All findings are LOW or INFO.
No path across tenants was found in the tick of a bound host, on either store.

## Findings of `INDEPENDENT_CHECK_SCH.md`

1, 2, 3, 5: closed. 4: closed for spaces (see 5 below). 6: closed for a store without the parameter (see 4 below).
7: closed except for two PostgreSQL statements (see 3 below). 8: closed as a startup warning.

## Findings

| # | Severity | Location | Finding | Settlement |
|---|---|---|---|---|
| 1 | LOW | `scheduler.py:189-200` | `schedule_resume` accepts a padded own tenant and stores it raw; the row later completes without a resume. No product caller. | repair with ECS-S2-01-RP15 |
| 2 | LOW | `store.py:844-859`, `postgresql_task_checkpoint_store.py:767-782`, `uncertain_reconciler.py:6-7` | A lost lease on a key nobody claims again stays `started`. No product code reads that status outside the stores. The docstring is out of date. | docstring with ECS-S2-01-RP15; behaviour recorded |
| 3 | LOW | `test_scheduler_host_tenant_gaps.py:216-238` | The PostgreSQL text of `claim_action` and `resolve_uncertain` has no test. | tests with ECS-S2-01-RP15 |
| 4 | LOW | `scheduler.py:253-257` | A store that accepts the filter and ignores it can starve the host's own rows. Nothing foreign runs, no shipped store does this. | open, recorded |
| 5 | INFO | both stores | SQL `TRIM` removes spaces only: a tab-padded tenant id is stuck, not unsafe. | open, recorded |
| 6 | INFO | `persistence_contract.py:108-119` | A `functools.wraps` wrapper that drops the parameter passes the signature check. | open, recorded |
| 7 | INFO | `store.py:674-691,793-820` | `list_due` and `cancel` have no tenant filter. No product caller. Existed before. | open, recorded |
| 8 | INFO | `_trace_x_p6_restart_resume_classification.py:183-185` | A comment still says that the log names the tenant id. | with ECS-S2-01-RP15 |
| 9 | LOW | `execution_bound_catalog_tool_composition.py:179-185,219-225` | The shipped composition passes no binding, so the identity carried by MIN has no effect yet. Fails closed. Existed before. | open; the file belongs to the frozen `intergrax/runtime/execution` baseline |
| 10 | LOW | `applications/legal_application/serving/runtime_bridge.py:74-82` | `to_task` drops the verified identity, so tools that require one are refused. No unverified identity reaches them. Existed before. | open, recorded |

The reversed log assertion in `test_p13_list_paused_unreadable_row.py` is justified: no document or contract requires the tenant id there.

## What shipped hosts notice

- A scheduler without a host tenant logs one warning and still acts on all tenants: intergrax_assistant and poc_template always; dispute_sim, legal, research and lab when no tenant is configured; governed_contractor without strict binding.
- Startup fails when a bound host uses a store without the filter, or when two different tenants are declared. No shipped host does either.

## Not determined

Behaviour on a PostgreSQL server, whether existing databases hold padded tenant ids, and whether external tooling reads the ledger status.
