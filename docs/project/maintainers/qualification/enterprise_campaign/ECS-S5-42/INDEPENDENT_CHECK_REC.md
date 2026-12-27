# Independent check of the tool repairs ECS-S5-42-REC

Subject: `0c66c7aa1d..4facb14c9a`. Written down by the orchestrator from the report of a read-only AI reviewer that did
not write the change. Static reading only: the reviewer ran no tests and did not check the commit id.

**Verdict: NOT ACCEPTED** (no HIGH finding). The findings go into the item ECS-S2-01-RP13; a delta check follows.

| No | Severity | Finding | Origin |
|---|---|---|---|
| 1 | MEDIUM | `platform.evaluate_feature_flag`: the caller can name another user (`platform/service.py:106`) | before the change |
| 2 | MEDIUM, latent | `memory.semantic_search`: no run tenant check before the long-term branch (`memory/service.py:182-194`); no foreign data was found to be returned | before the change |
| 3 | LOW | `hitl.submit_response` records the user who started the run as approver although that person did nothing; no consumer was found that treats the row as authority | narrowed by the change |
| 4 | LOW | On a host with a tool registry built at startup the trusted identity does not reach the handlers, so `hitl.submit_response` and episodic search always refuse; `ltm.*` did so before | loss of function by the change |
| 5 | LOW | A quota scope id has no kind, so a tenant named like `agent:x` cannot be told from another scope | before the change |
| 6 | INFO | `hitl.*` reads return decisions about every user of the same tenant | before the change |
| 7 | INFO | Test gaps for findings 1, 2, 4 and 5 | - |

Confirmed by reading: no way around the tenant check was found for `records.*`, `cost.get_run_budget` and `hitl.*`; the
records key format is unchanged and two (tenant, key) pairs cannot share a partition; no changed test assertion accepts
more than before; the corrected sentence in `CODE_CRAFT.md` agrees with `intergrax/runtime/codecraft/ownership.py`.

Not checked: any test run, vendor feature flag clients, most document store backends, caching of runtime contexts by
agent factories, real deployment configuration.

## Delta check of the repairs (ECS-S5-42-RECV2)

Subject: `4facb14c9a..a9978a2943` on branch `ecs-s5-42-rec` (product code last changed in `3946f35c86`). Second read-only
AI reviewer, also not an author. Static reading only, no test was run.

**Verdict: ACCEPTED** with three LOW findings. Findings 1, 2, 3 and 5 above are closed (5 with a residual), finding 4 is
**partly** closed, finding 6 stays INFO, finding 7 is mostly closed.

| No | Severity | Finding |
|---|---|---|
| D1 | LOW | Three request builders drop the run identity (`acp_uaep_shim.py:137`, `catalog_declarative_invoker.py:154`, `nexus_execution_bound_catalog_tool_invoker.py:171`), so the identity-bound tools refuse there; the refusal of a feature flag query with the run's own user id is new. The orchestrator confirmed the three places by reading |
| D2 | LOW, latent | A technical account typed USER by default can be stored as approver (`local_workspace_application/serving/tenant_authority.py:54-60`); no shipped application was found that enables the tool |
| D3 | LOW | The tests set the identity on the run state by hand and so miss D1 |
| D4 | INFO | `platform.evaluate_feature_flag` compares the user but not the tenant of the identity |
| D5 | INFO | The origin marker in `notes` can be imitated for a human reader; it is always the first text, so a prefix check is reliable |
| D6 | INFO | A bare quota configured for a tenant named like `agent:x` can still be queried by another tenant as an agent scope |

The reviewer found no way to forge the run identity, no access across tenants or users, no weaker test assertion and no
weakening of the freshness gate. D1 to D4 went back to the author; code written after `a9978a2943` is **not** covered by
this verdict.

## Check of the identity carrier commit (ECS-S5-42-RECV3)

Subject: commit `957008431c` (parent `a9978a2943`). Third read-only AI reviewer, not an author. Static reading only, no
test was run. **Verdict: ACCEPTED WITH FINDINGS**, none HIGH or MEDIUM. D3 and D4 are closed, D1 and D2 partly.

| No | Severity | Finding | Disposition |
|---|---|---|---|
| E1 | LOW, latent | Background jobs named `lkw.file_watcher` and `lkw.background_task_proof` still get the USER type (`background_ingest/handler.py:82`) | Back to the author |
| E2 | LOW | On a host without authentication the run identity is built from the unverified `body.user_id` (`local_workspace_application/serving/fastapi_router.py:131-132`). Older than this package, which widens its reach to ACP and declarative tools. Strict mode requires a verified principal | **OPEN**. Not changed here: an identity without the user would be refused by the new carrier check for ordinary local runs, so it needs its own change |
| E3 | LOW | `nexus_execution_bound_catalog_tool_invoker.py:171-179` still has no run identity; its two compositions pass none. The tools refuse there (or use the identity wired by the host) | **OPEN**, availability gap, fails closed |
| E4 | LOW | No test covers the hand-over in `acp_run.py:327-331` | Back to the author |
| E5 | INFO | The declarative run binding is set but not reset; nesting of two sessions in one task was not shown to exist | No action |
| E6 | INFO | A queued task keeps the identity of its payload; only tenant and user of the task are compared (`task_run_bridge.py:75-83`). Needs write access to the queue. Older than this package | No action here |

Not checked by the reviewer: any test run, child delegation and graph context handling, resume in
`session_persistence.py`, deployment values of `enabled_tool_ids`, queue access controls. Code written after
`957008431c` is **not** covered.

## Check of the host identity commit (ECS-S5-42-RECV4)

Subject: commit `7ef26c3072` (parent `957008431c`). Read-only AI reviewer, not an author. Static reading only, no test was
run. **Verdict: ACCEPTED WITH FINDINGS**, none HIGH or MEDIUM. E1 and E4 are closed: all six host-owned call sites build a
SERVICE identity, and a caller-supplied name can neither make a run SERVICE nor a host job USER.

| No | Severity | Finding | Disposition |
|---|---|---|---|
| G1 | LOW | Five of the six host call sites have no test of the principal type | Back to the author (tests only) |
| G2 | LOW | The ACP test carries `request.identity` itself and so cannot tell it from a rebuilt identity | Back to the author (tests only) |
| G3 | INFO | On a host without authentication a caller may name itself `lkw.managed_workspace` and stays USER, like any other invented name | Part of E2, OPEN |

Not checked: test results, the inside of the LKW task executor, resume in `session_persistence.py`, child delegation,
deployed `enabled_tool_ids`, queue access controls. Product code written after `7ef26c3072` is **not** covered.

Two tests of `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py` are red
with this package: `test_cross_provider_three_mode_e2e` and
`test_graph_calendar_application_lkw_e2e_preserves_primary_and_snapshot_lifecycles`. The same two are red without it
(`8d9b08b066`) and on a `development` revision (`5ddf7cc80b`). Their cause was not analysed here.
