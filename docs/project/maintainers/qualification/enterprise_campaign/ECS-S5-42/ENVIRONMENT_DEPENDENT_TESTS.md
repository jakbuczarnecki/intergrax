# ECS-S5-42: tests that need a live Ollama server or an Ollama embedding setup

Status: all five tests below are NOT PASSED and NOT VERIFIED; they are not qualified and not accepted.
Three host tests were run once on a machine without an Ollama server and failed; two hosting tests failed in a venv
without the `langchain_ollama` package (last section). No skip marker was added.

- Revision under test: `87505d5bbf16b9a40b5aef7a7da9950cddee4f58` (`origin/development`); the third test ran with the visibility change of this package.
- Working directory: repository root of a worktree. Extras: `dev`, `dev-unit-cert`, `llm-ollama`, `rag-langchain-embeddings`.
- No Ollama was installed and no model was downloaded.

## Command

```text
uv run python scripts/hooks/igx_bounded.py run --name t2i-ollama --limit 1800 -- uv run pytest \
  applications/local_workspace_application/tests/host/test_execution_surface_convergence.py::test_run_and_interaction_intake_share_task_executor \
  applications/local_workspace_application/tests/host/test_local_workspace_host_smoke.py::test_local_workspace_backend_run \
  applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py::test_host_resolved_ask_scope_reaches_retrieval \
  -q --tb=short -rf
```

Exit code from the task record: 1 (`3 failed`). The third test was then run alone once more
(`--name t2i-ollama2`) after the visibility change below: exit code 1, 1 failed.

## Results

| Node id (under `applications/local_workspace_application/tests/host/`) | Result | Root exception |
| --- | --- | --- |
| `test_execution_surface_convergence.py::test_run_and_interaction_intake_share_task_executor` | failed | `ConnectionError: Failed to connect to Ollama` -> `RuntimeError: Embedding failed after retries` -> `MemoryControlBackendError: Embedding failed after retries` |
| `test_local_workspace_host_smoke.py::test_local_workspace_backend_run` | failed | the same chain |
| `test_source_scope_binding_authority.py::test_host_resolved_ask_scope_reaches_retrieval` | failed | before the change: `AssertionError: assert [] == [('source-a',)]` (cause swallowed); after it: the same chain as above |

## Required environment

A reachable Ollama server (`OLLAMA_HOST`, default `http://localhost:11434`) that serves the embedding model
`nomic-embed-text` (`INTERGRAX_EMBEDDING_MODEL`, provider `ollama`). The test composition sets
`INTERGRAX_LLM_PROVIDER=ollama`. Nothing else (no Qdrant server, no Docker) is needed.

## Where the path stops

All three reach the same call. In the host run, `uaep_executor.execute` calls
`populate_request_memory_recall_metadata`, which calls `DefaultMemoryControlPlane.recall` ->
`search_longterm_memory` -> retrieval service -> `EmbeddingEngine`. That embedding call is the first
network call to Ollama, and it fails.

Covered without Ollama (runs before the embedding call): the HTTP app and strict composition, request
admission, `LkwSourceScopeAuthority` grant, `AskService._retrieve_verified_evidence`, `HostTaskExecutor`,
the root execution launcher, strategy routing and the agent engine start.

NOT covered without Ollama: the memory recall result, the search job step (`local_search.steps.search_job`),
and therefore the call to `bind_rag_retrieval_source_scope` that the third test records. So that test cannot
show that `("source-a",)` is bound until a live server is available. The tests that cover the authority
itself (`test_authority_*` in the same file) do not need Ollama.

## Change to the third test

The test used to catch every exception and only check that `source_scope_not_host_granted` was not in it.
With no scope bound it then failed on an empty list, and the real cause was lost. Now an exception raised
while no scope has been bound is re-raised, so the failure shows the Ollama error. The final assertion is
unchanged: the bound scopes must be exactly `[("source-a",)]`.

## Two hosting tests with the same cause (added 2026-12-30, ECS-S5-42-FIXK)

Facts handed to ECS-S5-42-FIXK by the orchestrator; FIXK did not rerun these tests and did not read the server log
itself.

| Node id (under `applications/local_workspace_application/`) | Result |
| --- | --- |
| `tests/hosting/test_hosted_foreground_process.py::test_hosted_foreground_process_ready_index_and_instance_conflict` | not passed, not verified |
| `tests/hosting/test_hosted_restart_live.py::test_hosted_lkw_restart_creates_new_instance_and_accepts_work` | not passed, not verified |

- On candidate `19837d3db92009b8017eebc0c4742c1c47daea79` the LKW host and hosting group gave 5 failed, 595 passed,
  1 skipped, in a venv without `langchain_ollama`.
- The server log shows `ModuleNotFoundError: No module named 'langchain_ollama'` -> `Embedding failed after retries`
  -> HTTP 500.
- The same two tests failed the same way at `c5ebb39363`, before the campaign's repairs.
- The machine now has an Ollama server on port 11434 but not the model `nomic-embed-text`. Nothing was downloaded or
  installed. Required: the server with `nomic-embed-text` and a venv with `langchain_ollama`, then one run of all
  five node ids with the exit code recorded here.
