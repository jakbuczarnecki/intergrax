# ECS-S5-42-RES2: residual rows of the cross-cutting register

Base `3f9ffed1055e9055b5da1a71bb28b29d4b4ff954`; tests committed as `daa0ea37e8a909b4bfaad88b9fbaf2fe71d5b618`.
No product code was changed. Written by one AI session; nothing here is independently verified.

## REC-G1-G2: FIXED

The call-site tests of the six host sites exist (`b6e8c0931ca81d6b3720e01240f9d4bcc2617b43`). The first ACP test in
`tests/unit/agents/authoring/test_acp_session_identity.py` could not tell a lossy rebuild from the carried identity; it
now carries a `SERVICE` principal and asserts equality. Mutations, each reverted: the six sites using the request
identity (9 tests failed), ACP rebuilding the identity from tenant and user (1 failed).

## REC-3-D2: FIXED

No host technical account can be stored as approver: the six host sites type `SERVICE` since
`7ef26c3072889f451f265037e30be9e0e720f1a9`, and `intergrax/tools/providers/hitl/service.py:141-142` refuses any
non-`USER`. New test `test_a_host_technical_account_is_never_stored_as_approver` (mutation of `lkw_host_identity` to
`USER`: 8 failed). Limits: the tool discriminates by principal type only, so a caller of a host without authentication
that names itself `lkw.managed_workspace` stays `USER` (row REC-E2-G3, not touched). LKW enables only the `local` skill
bundle, not `hitl`.

## TEN3-F2-F3: FIXED

Fix commit `2ff335eab4734237d8bc883d5701109ea9330e99`. Mutations, each reverted: dropping the wiring tenant of
application-owned tools and dropping the gate of a self-composed worker (2 tests failed).

- F2: `test_invoker_refuses_a_foreign_run_of_an_application_owned_tool_without_wiring_context`. A run without tenant is
  also refused before execution, by reading and one run: `invoker.py:756` reaches `state.trace_event`, which raises
  `RuntimeError` (`runtime_state.py:165`) before the typed `TOOL_HOST_TENANT_RUN_MISSING` is raised. Fails closed; a
  state without tenant is invalid by construction, so no repair is proposed. Direct `ToolRegistry.register` without a
  wiring tenant is row TSEL-A.
- F3: `test_self_composed_worker_requires_and_enforces_the_host_tenant`. An injected `host_execution` carries the
  binding of its composer (by reading).

## SCH2-4-7: OPEN_EC

- 4 (store accepts and ignores the filter): no change. It needs an adapter that breaks the port; the scheduler hands a
  foreign claim back before any effect (`scheduler.py:253-257`).
- 5 (tab-padded tenant): reachable. `wiring.py:109` compares the stripped rule tenant, stores the raw one, and SQL
  `TRIM` removes spaces only. Fails closed (never resumed). Repair below.
- 6 (`functools.wraps` wrapper): no change. It needs a defective wrapper, and the first tick then raises `TypeError`.
- 7 (`list_due`, `cancel` without tenant filter): no product caller found; the methods are unscoped. Repair below.

## R-REG6-SCH-EXACT-TENANT: OPEN_EC

Reachable through the operator's recurrence rule file on a host bound to a tenant. The gate is right to compare exactly
(checkpoint lookups are exact). A rule of another tenant failing at wiring is intended. The defect is that a padded own
tenant passes wiring and then never runs.

## REC-5: OPEN_EC

`cost/service.py:38-54` reads `<kind>:<name>` of any non-tenant budget scope as allowed for every run tenant, and
`ResourceQuota` (`cost_quota.py:29`) has no kind. Not reachable today: `cost.check_quota` is offered by
`lab_application`, but no shipped registration supplies `cost_quotas`, so it refuses with
`cost_quotas_not_configured`; only run metadata (`uaep_invocation_wiring.py:69`) can supply quotas.

## SCH2-10: OPEN_EC

`legal_application/serving/fastapi_router.py` builds the task through `to_task` without `canonical_identity`. Default
tools are retrieval and web search; an identity-bound tool is offered only through `ENABLED_TOOLS`
(`host/settings.py:181`) and is then refused. Fails closed, loses the function.

## RP16V-C3: OPEN_EC

The two function-local imports of `task_snapshot_error` (`checkpoint_resume_validation.py`, about line 834) run on every
host and change no behaviour. They exist only to keep the line pin 45.

## S34-TS-SK-INFO: OPEN_EC

- TS-2: `invoker.py:348-372`; a second swap of a retired invoker returns a replacement without boundary. Host invokers
  composed with a store already return themselves (`declarative_tool_wiring.py:80`). Not traced on every host.
- TS-3: no change. `effective_max_retry_attempts` retries only a read, a retry-safe write, or an idempotent write with a
  key, so a retry after a release failure is one the contract allows.
- TS-4: records and secrets written before the upgrade under unprefixed keys are invisible; no upgrade note found.
- SK-3: `skills/registry/factory.py:37-58` checks added and replaced skills, not removed ones.
- SK-4: `5523b9e0d5` changed the two platform secret skill descriptions and prompts, both versions still `1.0.0`.

## R-REG6-LKW-E2E: OPEN_EC

Both nodes are red on the final tree (lines 965 and 1437 of the test file).

1. Both assert that every `/search` hit belongs to the source of the marker. Workspace search returns the whole
   workspace corpus ranked, with no relevance cutoff (`score_threshold` is `None` by default), so hits of other sources
   with scores near 0 are returned. This is a test expectation the product never promised, or a missing product cutoff.
2. Three-mode only, test fault, repaired: `_EvidenceCitingFakeLLM` ignored `_fixed_text`, so the graph ask answered
   with the Slack marker.

With the repair of 2 and the assertions of 1 temporarily replaced by "the top hit is from source X", all four tests of
the file passed. That wording was not kept: it is weaker than "all hits".

## Product repairs proposed for one batch

Every changed product file needs a row in a prod-delta ledger under `tests/qualification/roadmap_replay_x/`.

| Row | Where | Smallest repair | Test | Further pins |
|---|---|---|---|---|
| R-REG6-SCH-EXACT-TENANT, SCH2 5 | `runtime/long_running/wiring.py:109` | `rule.tenant_id != tenant_id` | padded rule refused, in `test_scheduler_host_tenant_gaps.py` | STATE-X, TRACE-X and SCHED-01 name the file: run them |
| SCH2 7 | `store.py:674,793`, `postgresql_task_checkpoint_store.py:610`, `scheduled_resume.py:103` | optional `tenant_id` filter on `list_due` and `cancel` | same file | COMPAT-X, STATE-X name these files |
| REC-5 | `architecture/cost_quota.py:29`, `tools/providers/cost/service.py:38,92` | `scope_kind` on `ResourceQuota`; match a quota only under its kind | tenant quota `agent:x` not readable as agent scope | RP13 ledger names `cost/service.py` |
| SCH2-10 | `legal_application/serving/fastapi_router.py`, `runtime_bridge.py:41` | resolve the harness principal and pass `canonical_identity`, as `research_application` does | verified identity reaches the Task | AFS-W7-05 delta ledger names `runtime_bridge.py` |
| RP16V-C3 | `checkpoint_resume_validation.py` | imports to module level | existing tests | COMPAT-X line pin 45 |
| SK-3 | `skills/registry/factory.py:37-58` | refuse and restore removed skills | bundle that unregisters is refused | AFS-W7 delta ledger |
| SK-4 | `skills/providers/platform/manifests.py`, the two prompt directories | bump the two skill and prompt versions | pin of the old version mismatches | version assertions not searched beyond a name grep |
| TS-2 | `runtime/nexus/tools/invoker.py:348` | refuse a swap on a retired invoker | second swap raises | GR-13, HARNESS-01, EBH-7 name the file |
| TS-4 | release documentation | upgrade note | none | none |
| R-REG6-LKW-E2E | e2e test, or product search cutoff | decide: top-hit assertion plus "no foreign hit carries the marker", or a relevance threshold | the two nodes | whether LKW search honours `INTERGRAX_RAG_SCORE_THRESHOLD` was not checked |

"Further pins" comes from a path grep, not from a run.

## TS-4 upgrade note

The repository has no release or upgrade notes file, so the note is kept here.

The records tools and the platform secret tools now key stored data by the run's tenant:

- records: partition `intergrax.records.tenant.v1:<percent-encoded tenant>:<caller partition key>`;
- secrets: path `tenants/<percent-encoded tenant>/<caller path>`.

Records and secrets written earlier under the unprefixed partition key or path are not returned, listed or
deleted by these tools after the upgrade. Nothing moves them. Before the upgrade, or directly after it, the
operator of a store that holds such data moves each record and secret to the prefixed key of the tenant that
owns it, with the store's own administration tools. The encoding is Python `urllib.parse.quote(tenant, safe="")`.
