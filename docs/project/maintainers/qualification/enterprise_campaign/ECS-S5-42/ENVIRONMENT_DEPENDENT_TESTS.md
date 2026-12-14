# ECS-S5-42: tests that need a live Ollama server

Status: NOT RUN with a live server. These tests are not passed, not qualified and not accepted.
They were run once on a machine without an Ollama server, and all three failed. No skip marker was added.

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
