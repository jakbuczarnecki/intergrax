# Confirmation of the second and third repair sets at the new candidate head (not a verdict)

Work package WP-E (FRZ-CFG-01..08, FRZ-CTL-01..12, FRZ-HRN-01..08). Item AFS-W7-05-P179.

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

This read counts for nothing until I state a verdict at a pinned M3. It changes no row status and no register.

## 1. Trees

- Read before: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (`WP_E_PREP_READ_PKG2_CANDIDATE_f8aae017.md`).
- Candidate: `C = 14db7353cbb8aa74cf25cd76210d3f368e660809` (head of `afs-final-repair-package-2`, not merged, not pinned). G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- Delta `S..C`: 38 files, taken from `git diff`.

## 2. Result

| Row | At S | At C | Places read at C | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-CFG-01 | WOULD FAIL | WOULD PASS | section 3 | the two slug constants and the enable flags are gone; `WebSearchExecutor` needs a non-empty `providers` list | CONFIG-X and web search tests at M3 |
| FRZ-CFG-02 | WOULD FAIL | WOULD PASS | section 3 | a missing selection raises `ValueError`; a selected provider that cannot be built raises; a failing search is no longer left out silently | the same |
| FRZ-CFG-03..07 | WOULD PASS | WOULD PASS | `web_search_resolution.py`, `websearch_executor.py`, log search contract | no new default, owner, endpoint or ambient read; the silent drop I noted under CFG-03 is removed | CONFIG-X run at M3 |
| FRZ-CFG-08 | WOULD PASS | WOULD PASS | `tests/qualification/config_x`, `tests/unit/websearch/service/test_provider_selection.py` | gates and the new test ran at C (section 6); the test holds the absence of the two flags and of the module-level node | the same run at M3 |
| FRZ-CTL-01..05, 07, 09..12 | WOULD PASS | WOULD PASS | changed path list | untouched: no owner or boundary of these concerns changes; for CTL-02, one failing search provider now fails the whole search, which is fail closed | scope runs at M3 |
| FRZ-CTL-06 | WOULD PASS | WOULD PASS | `tools/providers/observability/service.py`, `contracts/observability_backend.py`, both providers | `logs.search` now consumes the typed `LogSearchBackend` capability and refuses a backend without it; the private client access is gone | observability tool tests at M3 |
| FRZ-CTL-08 | WOULD PASS | WOULD PASS | the same | one dispatch path, typed request and result; section 4 names two older duck-typed lookups | tools scope run at M3 |
| FRZ-HRN-01, 03..07 | WOULD PASS | WOULD PASS | changed path list | no invariant, matrix or historical finding reopened that I found | records and runs for the pinned tree |
| FRZ-HRN-02 | WOULD PASS | WOULD PASS | changed path list | changed scopes: web search, observability tools and two backends, the manifest drift script | new runs and scorecard update for these scopes |
| FRZ-HRN-08 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | `runtime/hooks/parity.py` not in the delta | unchanged; the composition manifest unit also leaves `NOT_COMPOSED` entries (implementer states 10), which the row scope answer has to cover | Operator answer or a record |

Totals at C: WOULD PASS 27, WOULD FAIL 0, NOT DETERMINABLE 1 (HRN-08).

## 3. The web search fact at C

- `intergrax/integrations/registry/web_search_resolution.py`: `resolve_web_search_providers(slugs)` refuses an empty selection and resolves every selected slug; no default slug, no `except`.
- `intergrax/websearch/service/websearch_executor.py`: `if not providers: raise ValueError`.
- `intergrax/websearch/integration/langgraph_nodes.py`: `WebSearchNode(executor)` requires the executor; `websearch_node`, `websearch_node_async` and `_DEFAULT_NODE` are removed.
- `intergrax/websearch/pipeline/search_and_read.py`: `search_all` lets a provider exception propagate.
- Searched at C: no caller under `intergrax/` or `applications/` of the removed names; no `GoogleCSEProvider()` or `BingWebProvider()` construction.

## 4. Named, judged not failing

Each is older than both repair deltas unless said otherwise. I name them so that whoever pins can decide with them in view.

| Place | What it does | Why I do not fail a row on it | Smallest closing action |
|---|---|---|---|
| `applications/local_workspace_application/host/environment_profile.py:56`, `host/settings.py:245` | unset `LOCAL_WORKSPACE_VECTOR_STORE` gives `qdrant` | the application profile is the composition owner and declares its stack; an unknown value raises | require the variable, or record the declared default |
| `applications/research_application/host/settings.py:71` (used in `host/environment_profile.py:66`) | unset `VECTOR_STORE` gives `qdrant` | the same | the same |
| `applications/legal_application/host/settings.py:72,124` | unset `LLM_PROVIDER` gives `ollama` | I found no reader of `legal_llm_provider` outside the settings module, so it selects nothing | remove the field or require it |
| `intergrax/applications/_shared/scaling_wiring.py:74` | `provider="celery"` for queue depth | the only in-tree caller passes no `kv_store`, so it is not reached | take the broker label from the queue configuration |
| `intergrax/applications/_shared/modality_production_resolver.py:41`, `model_inference/registry/vision_profile.py:155` | unset vision provider gives OpenCV | local engine, recorded as a kept default in `AFS_W3_05_SELECTOR_FAIL_CLOSED_RECORD.md` items 5 and 6 | none required |
| `intergrax/applications/_shared/integration_tool_wiring.py:127` | a selected slug that fails to resolve becomes `None` | the capability is then absent; no other vendor is chosen | let the error propagate for a selected slug |
| `intergrax/tools/providers/observability/service.py:111,133` | `query_traces` and `capture_message` looked up by neutral name | no private or vendor access; refused when absent; `query_traces` is declared in the backend contract | typed capability protocols like `LogSearchBackend` |

The first three rows are a judgement. A reader who holds that an application's declared default is a silent vendor selection would fail FRZ-CFG-02 on them.

## 5. Bound of the CFG-01 and CFG-02 search at C

Searched under `intergrax/`, `applications/`, `agents/` (tests excluded):

- `_DEFAULT*SLUG|PROVIDER|BACKEND|VENDOR|MODEL` string constants;
- `provider`, `backend`, `vendor`, `engine`, `broker`, `slug` names assigned a known vendor literal or vendor enum member;
- `getenv`/`get` with a `*PROVIDER|BACKEND|VENDOR|MODEL|ENGINE|SLUG` key and a literal default, and `or "<vendor>"`;
- `env.str(..., default="<vendor>")`;
- `except Exception` followed within three lines by `pass`, `continue` or `return None`, filtered to provider, registry, wiring and integration names.

Not covered: vendor defaults written in other shapes (mappings, factory branches, `if not x:` blocks); vendor names outside my list; default model names inside an already selected provider (for example `INTERGRAX_TRITON_MODEL`), which I did not count; configuration files and deployment descriptors. The search is therefore not a proof that no such place remains.

## 6. Runs at C

In a detached worktree at C, one `pytest` call, exit code and summary: exit 0, `253 passed, 2 warnings`.

Files: `tests/qualification/config_x`, `test_provider_selection.py`, `test_log_search_providers.py`, `test_observability_tools.py`, `test_ebh_2a_public_contract_boundary_gate.py`.

Not run: broad suites, `roadmap_replay_x` and `ebh_7` pins, the manifest `check` mode, live backends.
