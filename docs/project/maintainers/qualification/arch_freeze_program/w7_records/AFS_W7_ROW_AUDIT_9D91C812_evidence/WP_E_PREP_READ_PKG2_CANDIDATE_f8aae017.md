# Preparation read at the candidate head of repair package 2 (not a verdict)

Work package WP-E (FRZ-CFG-01..08, FRZ-CTL-01..12, FRZ-HRN-01..08). Item AFS-W7-05-P173.

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

This read counts for nothing until I state a verdict at a pinned M3. It changes no row status and no register.

## 1. Trees

- `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (candidate head, open pull request 2317, not merged, not pinned).
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- I made no read at G2 `f8085e40`. My last recorded state is my verdict at `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Both deltas are mapped: `9d91c812..f8085e40` and `f8085e40..S`.

## 2. Rows I rated WOULD FAIL at G2

None, because I made no read at G2.

## 3. Rows

"Before" is my result at `9d91c812`.

| Row | Before | At S | Places read at S | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-CFG-01 | PASS | WOULD FAIL | section 4 | two vendor slugs are module constants and are the effective web search selection when no providers are passed | section 4 |
| FRZ-CFG-02 | PASS | WOULD FAIL | section 4 | same fact: vendor chosen with no selection configuration; an enabled provider that cannot be built is dropped silently | section 4 |
| FRZ-CFG-03 | PASS | WOULD PASS | `websearch/service/websearch_executor.py` | the provider signature reflects the built providers; see section 4 for the silent drop, which I do not count here | CONFIG-X run at M3 |
| FRZ-CFG-04 | PASS | WOULD PASS | `integrations/registry/web_search_resolution.py`, `media_resolution.py`, `document_parser_settings_resolution.py` | new resolution modules sit behind the catalog; the executor keeps one explicit `providers` parameter, so I do not count section 4 as a second owner | CONFIG-X run at M3 |
| FRZ-CFG-05 | PASS | WOULD PASS | capacity and docling changes of `f8085e40..S` | no secret or deployment endpoint newly embedded; endpoints come from the environment boundary; older localhost defaults are not changed by either delta | CONFIG-X run at M3 |
| FRZ-CFG-06 | PASS | WOULD PASS | `web_search_resolution.py` | an unconfigured provider raises on construction and is not reached by another path | CONFIG-X run at M3 |
| FRZ-CFG-07 | PASS | WOULD PASS | `runtime/capacity/production_adapters.py`, `prometheus_bridge.py` | environment bindings are classified by the ambient environment gate and fail closed outside the deterministic test posture | CONFIG-X run at M3 |
| FRZ-CFG-08 | PASS | WOULD PASS | `tests/qualification/config_x` | 199 passed at S, exit 0; limit: the vendor slug gate covers its declared paths, so it does not see the section 4 constants | CONFIG-X run at M3 |
| FRZ-CTL-01 | PASS | WOULD PASS | plugin admission changes in policy, execution authority, budget and tool registries (first delta); redrive admission and bindings (second delta) | admission of third-party entry points was added and requires provenance by default; no second authority found; the redrive contracts module has no `intergrax.runtime` import | security scope run at M3 |
| FRZ-CTL-02 | PASS | WOULD PASS | `runtime/capacity` diff | capacity mutation keeps one governed executor; changes are vendor-neutral names and injected scalers | reliability scope run at M3 |
| FRZ-CTL-03 | PASS | WOULD PASS | budget registry diff, capacity diff | budget policy loading gained admission only | cost and budget scope run at M3 |
| FRZ-CTL-04 | PASS | WOULD PASS | `environment_wiring`, `evaluation_wiring` import move in `policy_wiring` | untouched: no change of an Evaluation owner or boundary found in either delta | evaluation scope run at M3 |
| FRZ-CTL-05 | PASS | WOULD PASS | changed path list | untouched: no Critic or Verification module in either delta | run at M3 |
| FRZ-CTL-06 | PASS | WOULD PASS | `tools/providers/observability/service.py` lines 82-151, provider changes | the observability control plane owner is unchanged; section 5 names the `logs.search` fact and why I do not count it | observability scope run at M3 |
| FRZ-CTL-07 | PASS | WOULD PASS | changed path list | untouched: no diagnostics owner change | run at M3 |
| FRZ-CTL-08 | PASS | WOULD PASS | tool registry diffs, redrive tool binding | dispatch stays on one path; admission added to pattern and selection loaders | tools scope run at M3 |
| FRZ-CTL-09 | PASS | WOULD PASS | changed path list | untouched: no Skills module changed beyond shared plugin admission, which tightens | run at M3 |
| FRZ-CTL-10 | PASS | WOULD PASS | `core/plugins/admission`, `first_party` | first-party recognition is a closed list (OD-AF-58); assembly owner unchanged | agent registry and assembly run at M3 |
| FRZ-CTL-11 | PASS | WOULD PASS | changed path list | untouched: no Capability Graph module in either delta | run at M3 |
| FRZ-CTL-12 | PASS | WOULD PASS | context and memory wiring diff summary (first delta) | untouched: no new context assembly owner found | context scope run at M3 |
| FRZ-HRN-01 | PASS | WOULD PASS | record bound to an older tree; held deltas | no invariant break found | invariant re-certification or the carry-over record for the pinned tree (specification 1.8a rule 2) |
| FRZ-HRN-02 | PASS | WOULD PASS | scorecard record of leg 3 | no break found | new runs and scorecard update for the changed scopes |
| FRZ-HRN-03 | PASS | WOULD PASS | plugin admission and new resolution modules | no break found | pluginability matrix checked against the new modules |
| FRZ-HRN-04 | PASS | WOULD PASS | policy and authority changes | no break found | governance matrix runs at M3 |
| FRZ-HRN-05 | PASS | WOULD PASS | redrive bindings move | no break found | durability matrix runs at M3 |
| FRZ-HRN-06 | PASS | WOULD PASS | redrive authority and dispatch admission | no break found | recovery matrix runs at M3 |
| FRZ-HRN-07 | PASS | WOULD PASS | held deltas | no finding seen reopened | records bound or carried over to the pinned tree |
| FRZ-HRN-08 | NOT DETERMINABLE | NOT DETERMINABLE (O) | `runtime/hooks/parity.py` (unchanged since `9d91c812`) | `AFTER_LLM_INFERENCE` is still declared PARTIAL and `BEFORE_LLM_INFERENCE`, `BEFORE_LLM_OUTPUT` NOT_WIRED; no record and no Operator answer dispositions them | Operator answer on the row scope or residual, or a record that wires or excludes the points |

Totals at S: WOULD PASS 25, WOULD FAIL 2 (CFG-01, CFG-02), NOT DETERMINABLE 1 (HRN-08).

## 4. The fact that fails FRZ-CFG-01 and FRZ-CFG-02

Cause key: `K-CFG-WEBSEARCH-DEFAULT`. Severity: row-failing, limited reach.

- `intergrax/integrations/registry/web_search_resolution.py:18-19`: `_DEFAULT_PRIMARY_SLUG = "google_cse"`, `_DEFAULT_SECONDARY_SLUG = "bing"`.
- Same file, `resolve_default_web_search_providers`: `except Exception: pass` around each resolution ("Missing configuration or init error; skip").
- `intergrax/websearch/service/websearch_executor.py`: `WebSearchExecutor.__init__` has `providers=None`, `enable_google_cse=True`, `enable_bing_web=True`, and builds the two defaults.
- `intergrax/websearch/integration/langgraph_nodes.py:75` builds the executor from the flags; `websearch_node` and `websearch_node_async` use `WebSearchNode()` with no arguments.

With no provider passed, the platform selects Google CSE and Bing by constants. No typed profile or configuration contract takes part; credentials in the environment are enough. If one of the two cannot be built, it is left out without an error although its flag says enabled. With neither, the constructor raises.

Reach: no in-tree host calls `websearch_node` or builds this executor; it is a public Tier-0 surface.

History: the behaviour is not new. At `9d91c812` and `f8085e40` the executor constructed `GoogleCSEProvider` and `BingWebProvider` with the same defaults and the same `except ... pass`. My PASS of CFG-01 and CFG-02 at `9d91c812` missed it. The second delta moved it into the new resolution module. I found no record that rules on it (qualification documents searched by `WebSearchExecutor`, `google_cse`, `enable_bing`, `_DEFAULT_PRIMARY`).

Smallest closing action (held path: yes): make the selection explicit, that is require `providers` or derive the slugs from a typed profile binding, remove the two slug constants and the enabled-by-default flags, and raise when a selected provider cannot be built; add a test that a missing selection fails closed. The other route is an Operator-owned disposition record.

Completeness for FRZ-CFG-01: not complete. I searched `_DEFAULT*SLUG|PROVIDER|BACKEND|VENDOR|MODEL` string constants and `provider|backend|vendor: str = "..."` defaults under `intergrax/`, `applications/`, `agents/`. Also seen:

- `intergrax/applications/_shared/scaling_wiring.py:74` passes `provider="celery"` to the queue depth factory, although Kafka and RabbitMQ queues write their own provider labels. It is the same hard-coded choice that `queue_depth.py` held as a default at `f8085e40`; the only in-tree caller (`applications/lab_application/host/factory.py:233`) passes no `kv_store`, so the line is not reached. I name it as a lesser instance to fix with the above; I would not fail the row on it alone.
- `media_resolution.py:14-15` defaults `yt_dlp` and `whisper`: one implementation exists for each protocol as far as I read, so I see no vendor choice there.
- `legal_llm_provider = "ollama"` (legal application settings), `observability_export_backend = "otlp"`, `_DEFAULT_CELERY_BACKEND_URL` and local model constants: changed by neither delta, not re-audited here.

Unread: enum or string provider switches without a `_DEFAULT` name.

Completeness for FRZ-CFG-02: the same bounds; optional-provider constructions that swallow exceptions were not searched tree-wide.

## 5. Facts named but not counted as failures

- `logs.search` reads `rest_client._http_client` and `rest_client.config` of the resolved backend (`tools/providers/observability/service.py:87-151`), with no typed contract method. Unchanged since `9d91c812`. It is a query tool over an external backend, not the Observability control plane, and it fails closed when the client is absent. It does not by itself fail CTL-06 or CTL-08 on my reading. The second repair set is said to change it.
- The dispatched full run at S failed two governance jobs on one getattr gate hit in a test line (known fact 18, a statement I did not check). Steps after the gate in those jobs are not evidence for any row; runs are needed at M3.
- HRN-08 also depends on documents that state a target state (known fact 9, `TaskPolicy` in background tasks documents). I did not confirm that wording by search.
- No deferred finding DF-177..DF-220 names a CFG, CTL or HRN row (read from `development`).

## 6. Rows possibly disturbed by the second repair set

CFG-01, CFG-02 (if the web search or scaling lines change), CFG-08 (new gate or test), CTL-06, CTL-08 (`logs.search`), HRN-02 (scorecard scopes).

## 7. Fingerprint pins my rows depend on

- CONFIG-X: `199 passed`, exit 0, `tests/qualification/config_x` at S in a detached worktree, so no CONFIG-X pin is stale at S.
- `roadmap_replay_x` and `ebh_7` pins naming changed files: not run (known fact 14); they move after the pin and need a run at M3.
- Generated manifests, manifest README, held-path freeze file and ladder are unchanged at S and are not counted.

## 8. Limits

Read with `git show` and `git diff` from my worktree; large renamed or reformatted diffs (capacity, policy wiring, registries) were read by filtered lines, not in full. One test directory run (section 7). The "To confirm at M3" runs are not claimed as passed.
