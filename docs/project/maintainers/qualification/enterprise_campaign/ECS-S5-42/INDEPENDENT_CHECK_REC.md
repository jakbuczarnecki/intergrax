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
