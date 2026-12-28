# ECS-S5-42 independent check of FIXD and of the RP17 re-pin

Written by an AI session that did not author the change; not an external audit.

## Subjects

- Subject 1, FIXD: `git diff 90e78949026393669a1976af4bf1dfa42f1853d0 0d06ae4fdffdbf552d64a8a26d6bd80c92a7aba0`;
  last product commit `7a842b01db769a8dc3bbdbb6932a17d426b51bda`. It repairs findings of `INDEPENDENT_CHECK_FIXC.md`.
- Subject 2, RP17: `git diff 0d06ae4fdffdbf552d64a8a26d6bd80c92a7aba0 88aca50d76d2c1d4599e4d94277b418a622c3be8`,
  explained in `ECS-S2-01/REPIN_17.md`.
- Checked at `88aca50d76d2c1d4599e4d94277b418a622c3be8`, branch `ecs-s5-42-fixdv`.

## Verdicts

- FIXD: CONFIRMED WITH FINDINGS. The tenant-less refusal and the declared extras work and each is held by a test that
  fails without it. Findings H1 and H2; H5 and H6 are older observations.
- RP17: CONFIRMED WITH FINDINGS. No product behaviour change, no weakened assertion, pins and rows are correct. The
  record lost a section about two red tests (H3) and one module docstring overstates what was run (H4).

## Subject 1: questions

### 1. Principal without tenant

I found no request that executed anything.

- `_verified_identity` (`applications/legal_application/serving/fastapi_router.py`) refuses an authenticated context
  with `tenant_id` `None` or `""` with 403, before the body conflict check.
- `run_legal_chat` calls `_resolve_identity` first. The shipped host is STRICT and forces `context_only`, so it
  already answered this case with 401 before FIXD. The new 403 matters for a `body_or_context` mount on a host that
  does not fail closed.
- Router probe, body tenant `ten-b`: tenant `None` or `""` gives 403 (`body_or_context`) and 401 (`context_only`). A
  tenant of spaces only was refused too (403, or 400 when the body differs). `" ten-a "` ran as `ten-a`.
- Route probe on the built host (`create_legal_process_app`) with a custom API key whose tenant is `""` or `None`,
  which the environment settings cannot produce: `/health`, `/live`, `/ready` 200; `POST /runs` 403
  (`host_tenant_mismatch` or task identity mismatch), 422 for an incomplete task; run status and cancel 404;
  `/v1/legal/chat` 401; the `/v1/tasks/*` run, status, cancel, autonomy and resume routes and
  `/v1/interactions/intake` 403; the `/ops/dashboard/*` reads 200 (H5). A harness bearer without `X-API-Key` and
  without a harness tenant: `/runs` 401, chat 401, tasks and interactions 403.
- Documented working cases are not broken. Local mode without authentication returns before the refusal. A key with a
  tenant and no user still runs (`test_key_without_user_takes_an_unverified_user_from_the_body`, passed). The API key
  settings require a tenant for every configured key.

### 2. Declared extras and lock

- `pyproject.toml` of the legal application: `vector-qdrant` became
  `llm-ollama,observability-otlp,rag-langchain-embeddings,vector-qdrant`.
- `uv.lock`: 2 lines added and 2 removed, only the dependency edges of the legal application.
  `uv lock --check --offline` passed ("Resolved 410 packages") and changed no file.
- Closure probe: with every distribution outside the legal application's `uv export --no-dev --frozen` closure (79
  packages) blocked on import, the host built and `POST /v1/legal/chat` returned 200. Only optional third-party imports
  were blocked. The fake LLM client received no call. `langchain_ollama` is not installed in this `.venv`, so a
  stand-in module was used; without it the request returns 502. The lock closure does list `langchain-ollama`.
- `llm-ollama` matches the default of `LEGAL_LLM_PROVIDER`, not an observed model call (H1).
- `fastmcp` is imported by the legal MCP server and is not declared (H6).

### 3. The dependency test

- Removing each of the four extras, one at a time, made
  `test_legal_selects_extras_of_its_shipped_default_providers` fail with "legal application lacks extras: [...]".
- It reads only the legal `pyproject.toml`. It derives: `llm-` from the settings default, the embedding extra from a
  map that knows only `ollama`, the vector extra from the manifest, and the OTLP extra from the export profile.
- It does not check: the lock; that the extras install the imported packages; any other import of the legal
  application (MCP, sandbox and so on); integration categories other than embedding and vector store; non-default
  environment choices; any other application for this property. Other tests in the file check the workspace contract of
  all applications and some LKW runtime graph entries. The register record itself notes an undeclared embedding extra
  in `dispute_sim_application`, read and not run.

### 4. The new LKW test

`test_search_of_own_workspace_never_returns_another_tenants_corpus` runs real application hosts, one per tenant, with
real HTTP, sync and search code. Doubles: one `InMemoryVectorStore` dictionary shared by both hosts in place of the
Qdrant store, an offline lexical embedding, a shared in-memory document store. So it tests the product's filtering over
shared storage, not the Qdrant collection isolation per tenant. It passed unmodified. It does not detect the loss of
the tenant filter alone (H2).

## Subject 2: questions

### 5. Pins and line numbers

- Five wire exclusion ids moved: checkpoint resume validation 827 to 829, PostgreSQL store 907 to 916, SQLite store
  993 to 1002, tool invoker 1499 to 1505 and 2731 to 2737. A `difflib` line mapping of each file between
  `4ce53fc64b^` and `88aca50d76` sends every old pin exactly to the new one, and the mapped line is unchanged code.
  The other ids listed for changed files map onto themselves (the fixture's removed ids belong to the older baseline).
- `CANONICAL_TASK_CHECKPOINT_SCHEMA_VERSION` moved 45 to 47; the line text is identical. The two lines are the
  `logging` and `traceback` imports that FIXB moved to module level.
- The new comment in `_compat_x_semantic_identity_reconciliation.py` matches this; no constant changed.
- No pin found in `tests/qualification` or `tests/fixtures` that names a file moved by FIXD. `uv.lock` is named by two
  qualification files as a path, not as a line pin.
- No pin covers changed behaviour.

### 6. Rows

23 rows; 23 paths under `intergrax/` and `applications/` differ between the RP16 row head `47c7841f5d` and
`88aca50d76`, and every one has a row. For every row, the last commit of the path at the row head
`7a842b01db` equals the last commit at `88aca50d76`, the witness file exists, and the path does not differ between the
row head and `88aca50d76`. The row head is an ancestor of `88aca50d76`. The commits named in the descriptions match
`git log`. I read the diffs of the product and USAGE rows and found the dispositions true. The test rows were read less
closely.

### 7. Weakened tests or counts

None found.

| edit | accepted before | accepts now |
|---|---|---|
| `test_roadmap_replay_x_row_head_freshness.py` | the helper dropped later rows of P27, W7 and RP11 to RP16 | also RP17 rows; no assertion changed |
| fake store in `test_agent_governance_grant_lifecycle_h1.py` | `cancel` and `list_due` without a tenant argument | the same with an optional `tenant_id` that it ignores; the port gained this argument |
| `generate_sk_exp2_usage.py`, `generate_sk_exp4_usage.py` | wrote `Version: 1.0.0` for every skill | write the manifest version; for all 18 and 30 skills it equals the version in the current `USAGE.md`. These are generators, not gates |
| `_compat_x_semantic_identity_reconciliation.py` | the constants | the same constants; two comment lines |
| `_prod_delta_disposition.py` | rows and heads up to RP16 | also the 23 RP17 rows and their head |
| `CURATED_ROWS.json`, `CROSS_CUTTING_REGISTER.json` | no entry for `REPIN_17.md` | `no_finding` for it (its statement is affected by H3) |

The generators were not run, because they write files.

### 8. Results table of `REPIN_17.md`

- Without the FIXD merge `65d4144c88`: the runs marked "before merge"; `plug_03` and COMPAT-X at `9aacedd6d1` and
  `2c4f0e4361`; skills at `2c4f0e4361`; the legal application tests at `af3f1ae0d0`. The text says so for each:
  `state_x` and TRACE-X have reruns after the merge, the others are listed as not rerun, and the legal tests are
  stated to predate FIXD. This is honest.
- The runs at `84c7be4cc2`, `1c5093886d`, `03b4f6ff9b`, `4306fef70f` and `6fbbc39ba2` contain the merge. Later commits
  up to `88aca50d76` touch only the record and the two register files.
- "They differ only in this record" (`9aacedd6d1`, `2c4f0e4361`) and "record only between them" (`6fbbc39ba2`,
  `03b4f6ff9b`) are true by `git diff --name-only`.
- The text refers to a section that is not there (H3).
- The freshness row holds placeholders while that run is in progress; not judged here.

## Findings

### H1 (MEDIUM, older than FIXD): the shipped host does not build from the documented legal provider setting

Input: build the legal host with `LEGAL_LLM_PROVIDER=ollama` and no `INTERGRAX_LLM_PROVIDER`. Result:
`LLMProviderNotConfiguredError` from `host/factory.py` (observed). `LEGAL_LLM_PROVIDER` is in `.env.example` and
`BUILD_AND_DEPLOY.md` but no product code reads the stored value; `INTERGRAX_LLM_PROVIDER` is in neither. The FIXD
register record already says the first setting is read by nothing; it does not say that the host needs the second one.
Because of this, the dependency test derives the `llm-` extra from a setting with no effect: `INTERGRAX_LLM_PROVIDER`
set to another provider would need another extra and the test would stay green.

### H2 (LOW, FIXD): the new LKW test does not fail without the tenant filter

Input: make `matches_payload` (`intergrax/rag/vectorstore/contracts/native_vectorstore.py`) ignore `tenant_id`, then
run the new node. Result: 1 passed. The two tenants have different workspace ids, so the workspace filter still
separates them. The test shows that no other tenant's source is returned, not that the tenant bound is what prevents
it.

### H3 (MEDIUM, RP17): the section about the two `dg005` tests was dropped from the record

Input: read "Architecture tests that are not green" in `REPIN_17.md`. It names "the two `dg005` tests (next section)",
and the next section is "Publication condition". Commit `03b4f6ff9b` had the section "The two `dg005` tests": long
paths in the worktree; with a short basetemp the process-isolated test passed; the empty-backend test still failed with
`FileNotFoundError` on a 267 character path, cause not confirmed. Commit `4306fef70f` removed it. So the record gives no
cause or state for two of its four red tests, and the register entry for `REPIN_17.md` says the record lists them "with
their causes as far as known". Repair: restore the section.

### H4 (LOW, RP17): row module docstring overstates the recorded runs

The docstring of `_ecs_s2_01_rp17_prod_delta.py` says the run of each witness is recorded in `REPIN_17.md`. The record
itself says the LKW witnesses were not run there, and the only legal run it cites predates FIXD. At `88aca50d76` I ran
the legal serving tests and the legal tenant binding test (24 passed) and the new LKW node (passed). The LKW
cross-provider e2e and technical account identity witnesses have no run by me.

### H5 (INFO, older): dashboard reads are open to an authenticated caller without a tenant

`GET /ops/dashboard/health`, `/unified` and `/governance` returned 200 for a key with tenant `""` and for a harness
bearer alone; anonymous got 401. The content seen was host-level aggregates with no tenant ids. Not reachable with keys
from the environment settings.

### H6 (INFO, older): the MCP extra is not declared

With `LEGAL_INCLUDE_MCP=true` the legal application imports `fastmcp`, which is outside its dependency closure. Read
and closure list only; the MCP host was not started.

## Commands

- Legal `tests/serving` and `tests/host/test_legal_runs_tenant_binding.py`: 24 passed.
- `test_application_dependency_model.py` and `test_agent_governance_grant_lifecycle_h1.py`: 21 passed.
- `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py`: 19 passed.
- Mutations, each restored byte for byte with `git status --short` clean afterwards: the 403 removed (identity test 2
  failed, 12 passed); each legal extra removed (dependency test failed); tenant and workspace filters altered in the
  vector store (H2).
- Route, router, closure, line mapping and generator version probes were temporary scripts, not committed.

## Not checked

- A container or image build; a real Ollama server; the real `langchain_ollama` package.
- The complete row-head freshness file and its placeholders; `state_x`, TRACE-X and COMPAT-X suites; the COMPAT-X
  counters and fingerprint stated in the record; every result in the record's table, none of which I reran as recorded.
- `uv lock --check` against the network index (offline only).
- A host with an empty `host_tenant_id`; an MCP-enabled host; other applications' dependency sets.
- PostgreSQL, Redis and a real Qdrant server.
