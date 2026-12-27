# ECS-S5-42-SCHV: independent check of the scheduler host-tenant repair

- Subject: `4f4247d8df26b6cb68982b713fc57b36a3e589e4` against `2c40cae39c` (item ECS-S5-42-SCH).
- Checker: a separate AI review session that did not write the change. Static reading only, no test run. Not an external audit.
- Recorded by the orchestrator from the checker's report. Findings 1 and 2 were re-read in the code by the orchestrator and hold.

**Verdict: NOT CONFIRMED** for the full intent (a host bound to one tenant acts only on that tenant's rows).
The main path of finding F1 of `INDEPENDENT_CHECK_TEN3.md` (claim, start, notify, resume) is closed on hosts bound through
`TenantBoundHostTaskExecution`. The findings below remain.

## Findings

| # | Severity | Location | Finding |
|---|---|---|---|
| 1 | MEDIUM | `applications/lab_application/host/factory.py:117-161`, `intergrax/applications/_shared/harness_host_auxiliary_wiring.py:73-74` | The lab host gates execution by its sandbox tenant but its scheduler gets no tenant, so it claims, starts and notifies a foreign due row before the gate refuses it. |
| 2 | MEDIUM | `intergrax/runtime/long_running/store.py:841-854`, `postgresql_task_checkpoint_store.py:764-777` | `claim_action` expires ledger rows of every tenant, so another tenant's completed resume can be recorded as a lost lease (`StaleClaimError`). No double execution found. |
| 3 | LOW | `scheduler.py:469-471`, `store.py:460-479`, `postgresql_task_checkpoint_store.py:399-421`, `paused_row_isolation.py:25-49` | The human-timeout pass reads the paused rows of all tenants and logs the ids of an unreadable foreign row. |
| 4 | LOW | `store.py:690-707,757-788`, `postgresql_task_checkpoint_store.py:626-643,690-716` | `claim_due` trims the tenant id, `list_uncertain` and `resolve_uncertain` compare it exactly: a padded id is claimed but never reconciled. |
| 5 | LOW | `scheduler.py:173-193` | `schedule_resume` on a bound host accepts another tenant. No product caller found. |
| 6 | LOW | `scheduler.py:246-250,424-435` | With a store that ignores the filter the hand-back has no cap and can starve own rows. No shipped store is affected. |
| 7 | LOW | new tests | Gaps: malformed foreign row, foreign ledger expiry, padded ids, composed lab and governed_contractor hosts, a store without the parameter. PostgreSQL is checked by SQL text only. |
| 8 | INFO | `harness_host_auxiliary_wiring.py:73-74` | An execution of another type silently yields an unbound scheduler. |

## Other answers

- Both stores behave alike, and the SQL parameter order is correct. SQL `TRIM` removes spaces only, Python `strip()` all whitespace.
- An unbound host is unchanged. The host tenant comes from host composition, not from request data.
- Bound: local_workspace; governed_contractor with strict binding; dispute_sim, research and legal when a tenant is configured. Unbound: intergrax_assistant and poc_template (their execution gate is inert too) and lab.
- No protection or test was weakened. New behaviour: a recurrence rule of another tenant fails at wiring; an expired foreign lease is expired only by its own host or an unbound one.

## Not determined

Test results, behaviour on a PostgreSQL server, whether deployments share one checkpoint store (findings 1 to 3 depend on it), and whether legal in strict mode refuses a blank tenant.
