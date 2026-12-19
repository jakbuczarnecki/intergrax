# ECS-S5-07 evidence (EQO-W2-06, T-IGX-051-D)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md. Evidence: V-RUN, V-DSP. Routed findings: none. Reuse: nothing REUSED (ECS-S5-01 classification), re-executed.

## Change location

Product change: LLM adapter runtime resilience, typed provider errors v1, timeout forwarding, served-model attribution (T-IGX-051-D, T-AF2-RW-RUNTIME). Merged via PR #670 (merge cc5d2d0bd).

| Commit | Content |
| --- | --- |
| a27671e78 | negative tests NT-RW-RUN-01..07 (red at base) |
| 6af8e015c | feat(llm): runtime resilience, typed provider errors v1, timeout forwarding, served model |
| 63a9411e3 | timeout forwarded for adapter-built Bedrock and LangChain Ollama clients |
| 79febe1f7 | one SDK attempt for the Bedrock per-call client (last fix before merge) |

Ancestry: `git merge-base --is-ancestor` exit 0 for a27671e78, 6af8e015c, 79febe1f7 against origin/development = 1054041b5a90488042e80fbc4239f78363ae28ab.

## Test run

| Revision | Command | Exit | Counts |
| --- | --- | --- | --- |
| 1054041b5 | `uv run pytest tests/unit/llm_adapters/test_rw_runtime_{capability_flag_parity,refusal_normalization_matrix,served_model_attribution,stream_open_breaker,timeout_enforced,typed_error_contract_v1}.py tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py -q` | nonzero (pytest failures; the logged "exit 0" belonged to the `tail` pipe) | 241 passed, 5 failed, 23 skipped |

Failures (all in tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py, cells `langchain-ollama`):
`test_an_adapter_built_client_gets_the_timeout_through_a_per_call_client_that_is_closed[buffered|stream]`, `test_an_adapter_built_client_gets_the_deadline_clamped_timeout`, `test_an_adapter_built_client_serves_a_call_without_a_budget_on_the_shared_client[buffered|stream]`.

Cause (one re-run of the clamped-timeout test): `ModuleNotFoundError: No module named 'langchain_core'` at intergrax/llm_adapters/providers/ollama_adapter.py:300. The optional extra `llm-langchain-ollama` is absent in the fresh worktree venv; the sibling cells of the same family skip on that extra (23 skips), these five do not.

## Disposition

DEFECT recorded, not fixed (no product or test change in this item): five langchain-ollama cells fail instead of skipping when the optional extra `llm-langchain-ollama` is not installed. Not shown to be a product-logic failure; a run with the extra installed was not performed (environment freeze: no new vendors/dependencies). Exact blocker for full acceptance: a run with extras `llm-langchain-ollama` (and `llm-anthropic` for the 18 skipped cells) installed, or an Operator decision on the skip behaviour. The other 241 tests, including the typed-error, breaker, served-model and no-vendor-SDK tests, pass.
