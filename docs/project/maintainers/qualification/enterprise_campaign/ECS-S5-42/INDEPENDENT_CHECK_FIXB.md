# ECS-S5-42 independent check of FIXB

Written by an AI session that did not author the change; not an external audit.

## Subject

- Product, prompts, tests: `git diff 093f072550 4ce53fc64b01ad1cc05a0db0f2002e3d058ee256`.
- Register: `f2901a1a90948da32cd1c9d0ff1a8886fd67eabc`. Tests: `daa0ea37e8a909b4bfaad88b9fbaf2fe71d5b618`.
- Checked at `0af3d3b42625d5688de23c9be560b729a514dacc`, branch `ecs-s5-42-fixv`.

## Verdict

CONFIRMED WITH FINDINGS. The five product protections exist and each is held by a test that fails without it. Two
findings need a product change (F1, F2); F4 and F5 are small product gaps; F3 is a test weakness.

## Answers

### 1. Scheduler

- A padded or foreign rule tenant is refused at wiring when a host tenant is bound (`long_running/wiring.py:107-111`,
  exact comparison). With no host tenant there is no restriction, padded ids included. The wiring function is the only
  product construction of `LongRunningScheduler`; its only caller is `harness_host_auxiliary_wiring.py`, which strips
  the declared tenant and takes the execution-bound one.
- `list_due` and `cancel` filter by tenant in both stores (`store.py`, `postgresql_task_checkpoint_store.py`).
  `cancel` answers a foreign row with the same "Scheduled resume not found" error as an absent row and discloses no
  status.
- `TRIM(tenant_id)` against `tenant_id.strip()` matches the sibling `claim_due`. SQL `TRIM` removes spaces only, so a
  row padded with a tab or newline is not matched by a filtered call (closed, not open).
- The f-strings insert one constant clause; all values are parameters.
- No product code calls `list_due` or `cancel` (search of `intergrax`, `applications`, `agents`, `scripts`).

### 2. Cost quota

- A tenant quota named like `agent:x` is no longer read as that scope (`tools/providers/cost/service.py`, filter by
  `scope_kind`; probe Q1). Ownership of non-tenant scopes across tenants of one host is still not checked; the register
  note says so.
- Nothing that was refused before now passes. Some things are now refused: F6.
- Same id, two kinds: the tool picks the quota of the asked kind (probe Q5). `evaluate_quota_enforcement` itself still
  keys on `(resource_type, scope_id)`, so other callers must not pass both.

### 3. Legal application

- The verified identity reaches `Task.canonical_identity` in `context_only` and `body_or_context` when the
  authenticated context has both tenant and user (tests; probe L4).
- With both present, a conflicting body value is refused with 400 (probe L3). When the authenticated context has no
  user id, the body chooses the tenant and the user in `body_or_context` (probes L1, L2): F2. `context_only` answers
  401 (L5).
- An API key caller is stored as `PrincipalType.USER` (L6). `research_application` maps an API key to `SERVICE`
  (`harness_principal_to_request_identity`): F1.
- The new 400 does not hit a caller that sends its own tenant and user (L4). It does hit a key that sends another end
  user id in the body; that was accepted before and is now refused, which is what the conflict rule intends.
- An unauthenticated request carries `canonical_identity is None` and body values win in `body_or_context`.

### 4. Skills

- Add, replace and remove in one bundle: refused and fully restored (probes S2, S3).
- A bundle that raises itself: nothing is restored: F4.
- A bundle that removes an earlier skill listed in its own manifest: accepted: F5.

### 5. Invoker store swap

The swap on a closed or retired invoker is refused. The check runs unlocked first and again under `_inflight_lock` in
`_drain_and_retire_for_swap`; the helper does not take the lock itself, so the non-reentrant lock cannot deadlock. A
second concurrent swap is refused under the lock; the failure path releases the boundary and closes the replacement.
A legitimate swap works (test file green). `return self` with a pre-effect coordinator is unchanged behaviour.

### 6. Imports in `checkpoint_resume_validation.py`

`logging` and `traceback` moved to module level. No behaviour change.

### 7. Versions

Both secret skills are `1.0.1` in `manifests.py` and `USAGE.md`; both prompts have `2.yaml` (differs from `1.yaml`
only in `version`) with `stable: 2`. The registry loads versions 1 and 2 of both (run). No pin of version 1 or of skill
version `1.0.0` for these two was found. `1.yaml` was edited in place earlier by `5523b9e0d5`, so version 1 is not the
pre-AFS-W7-05 wording (not caused by this batch). `scripts/docs/generate_sk_exp*_usage.py` still write `1.0.0`, as the
register record discloses.

### 8. LKW e2e with `score_threshold` 0.5

Not as strong as before. With the two `usefixtures` lines removed, both nodes fail at the all-hits assertions (lines
939 and 1373 of the run file); with them they pass. So the threshold is what hides the other-source hits. F3.

### 9. Formatting-only changes

A syntax-tree comparison of the legal router and the e2e file found only the described changes: in the router the
identity repair, `Optional[...]` to `|`, a docstring indent and the imports; in the e2e file the fixture, the two
decorators and two non-empty assertions. Nothing undescribed.

### 10. Register

The ten rows moved to `FIXED` (RES2: `REC-3-D2`, `REC-G1-G2`, `TEN3-F2-F3`; FIXB: `RP16V-C3`, `S34-TS-SK-INFO`,
`REC-5`, `SCH2-4-7`, `SCH2-10`, `R-REG6-LKW-E2E`, `R-REG6-SCH-EXACT-TENANT`) cite commits that are ancestors of HEAD,
and the cited tests exist and pass (runs below).

- `REC-3-D2`, `REC-G1-G2`, `TEN3-F2-F3`, `RP16V-C3`, `REC-5`, `SCH2-4-7`, `R-REG6-SCH-EXACT-TENANT`: deserved within
  the limits their notes state. PostgreSQL was checked as text only.
- `SCH2-10`: the title (identity dropped) is fixed. The note overstates the 400 rule (F2) and does not say the key is
  stored as `USER` (F1).
- `S34-TS-SK-INFO`: SK-3 is fixed for the reported case; F4 and F5 remain.
- `R-REG6-LKW-E2E`: the nodes are green, by a weaker test (F3).

### 11. Boundaries, COMPAT words, secrets

The added imports stay inside their tier (`intergrax` imports only `intergrax`). No new compatibility shim or
fallback wording in the added product lines. The new errors name rule ids and skill ids; no secret or key is logged.

## Findings

| id | severity | finding | evidence | smallest repair |
|---|---|---|---|---|
| F1 | MEDIUM, product | A legal API key caller is stored as a `USER` principal; `hitl.submit_response` then accepts it as a human approver. Before this batch the legal run had no verified identity and was refused. Latent: `hitl` is not enabled by default on the legal host. | probe L6: `principal_type USER`, `hitl approve True ok`; `tools/providers/hitl/service.py:141`; `fastapi_router.py:116` | build the identity with `PrincipalType.SERVICE` for an API key context, same tenant and user |
| F2 | MEDIUM, product (pre-existing, not closed by the repair) | An authenticated key without `user_id` (optional in the legal key map) gets no conflict check: the body chooses tenant and user in `body_or_context`. Production requires `context_only` and is not affected. A bound `HOST_TENANT_ID` would refuse a foreign tenant later (read, not run). | probes L1, L2: task `ten-b` for a `ten-a` key; `fastapi_router.py:116`, `:160` | refuse a body tenant or user that conflicts with any authenticated value present, not only when both are present |
| F3 | LOW, test | Threshold 0.5 filters the other-source hits out, so the all-hits assertions can fail only for a foreign hit scoring 0.5 or more, and the ask citation checks see one source only. The tests no longer show that the searched source ranks first, nor what a user gets by default (other sources of the same workspace are returned). | run `fixv-e2e-nothr`: 2 failed without the threshold | assert the top hit's source without the threshold |
| F4 | LOW, product | A bundle that raises leaves its partial changes, including a removed skill, in a shared registry. | probe S1: registry `['evil.skill']`; `skills/registry/factory.py:37` | restore the snapshot in an `except` and re-raise |
| F5 | LOW, product | A bundle that removes an earlier skill named in its own manifest is accepted; replacing it is refused. | probe S4: registry `[]`; `factory.py:48` | count every skill of the snapshot missing afterwards as removed |
| F6 | INFO | A quota without `scope_kind` whose id has a scope prefix (`agent:x`) no longer matches that scope; a quota with kind `AGENT` and a bare id is never matched. Both deny ("No quota configured"). `scope_kind` was added without a report schema version change. | probes Q1, Q2, Q3 | state the id format next to `ResourceQuota.scope_kind` |

## Runs

All through `scripts/hooks/igx_bounded.py`, one at a time, on Windows.

| run | result |
|---|---|
| direct test files (scheduler gaps, cost tools, quota kind, legal identity, skill removal, secret skill versions, swap drain) | 114 passed |
| cited tests (LKW technical account, ACP identity, tool tenant gates, scheduler host tenant, checkpoint governed pause, register test) | 75 passed |
| LKW cross-provider e2e and Nexus worker governance admission | 9 passed |
| LKW e2e without the two `usefixtures` lines | 2 failed, 2 passed |
| mutation 1: exact rule tenant and SQLite `cancel` filter removed | 2 failed, 26 passed |
| mutation 2: quota kind filter removed | 3 failed, 9 passed |
| mutation 3: `canonical_identity` not passed to the task | 2 failed, 6 passed |
| mutation 4: removed skills not counted | 1 failed |
| mutation 5: retired-invoker refusal removed | 2 failed, 29 passed |

Each mutated file was restored byte-exact; `git diff --stat` was empty at the end. The probes were direct Python runs
(legal ids L, skills S, quota Q) with the host execution mocked for the legal cases.

## Not checked

- PostgreSQL against a server; the `postgresql` filter has no mutation run.
- A real HTTP request through the legal host, including the host tenant gate behind F2.
- Each of the six call-site tests of `REC-G1-G2` one by one, and whole tiers, including the COMPAT-X suite.
- Concurrency of the store swap by a threaded run (read only).
