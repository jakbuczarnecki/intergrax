# Confirmation of the second repair set at the candidate head (not a verdict)

Package WP-H (26 rows: BND 6, CMP 8, CTR 6, TYP 6). Item AFS-W7-05-P182.
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## 1. Header

- Head read: `S2 = 14db7353cbb8aa74cf25cd76210d3f368e660809` (head of `afs-final-repair-package-2`, pull request 2317; not merged, not pinned).
- Delta read: `f8aae0177bdcdbaa61a29ed19fac6b20faf94548..S2`, taken from git. The third repair set (`frz08`) is inside it.
- This file counts for nothing until a verdict is given at a pinned M3. It changes no row, register or checklist.
- Static reading only. No test and no gate was run; no row needed a run to be read.
- Not counted: generated manifests, held-path freeze file, ladder, fingerprint pins. No Operator answer exists on the open points.

## 2. The fact I named at S as failing a row

| row | fact | still true at S2 | file and line at S2 |
| --- | --- | --- | --- |
| CTR-01, CTR-02 | F7 log search tool reads the provider client | **no** | `intergrax/tools/providers/observability/service.py` consumes `LogSearchBackend` (`isinstance`, then `search_logs`); the three Elasticsearch helpers are gone |

What closes it:

- Contract: `intergrax/integrations/contracts/observability_backend.py` adds `LogSearchRequest`, `LogRecord`, `LogSearchResult`, `LogSearchBackend`, with no product name.
- Implementations: the `integration.py` and `client.py` of the Elasticsearch and OpenSearch providers; the wire format is in the provider-side `_log_search_wire.py`.
- Users: no reader of `rest_client`, `_http_client` or the removed helpers is left outside the integration packages.
- Wording: the tool input schema, tool descriptions and tags, the tool `USAGE.md` and `TOOLS_selection_and_plugins.md` name the capability, not Elasticsearch. The CTR-06 risk I named goes with it.

The other facts of my earlier read (A1 to A6) stay closed. The delta also removes the default Google and Bing slugs from web search; no product code, fixture or canonical document still uses the removed names.

### Does any fact that by itself fails CTR-01 or CTR-02 remain

None that I rate as failing. One weaker case is named so that it can be weighed before the pin:

- `service.py` lines 133-137: `errors.capture` looks up `capture_message` by name. No contract declares that method. I do not count it, as at S: the name is product-neutral, no provider internals are read, and any backend that offers it works. It is weaker than F7 in kind, not the same defect. Smallest closing action, if wanted: declare a one-method error capture capability on the observability contract and use `isinstance`, as the log search does (held path: yes).

Also seen and not counted: `braintrust.log_eval` looked up the same way (a vendor's own tool); `rag/list_collections_service.py` reading the private `_store` of the first-party vector store manager; `applications/_shared/scaling_wiring.py` line 74 `provider="celery"` (composition chooses); `runtime/capacity/prometheus_bridge.py` (no caller); the backward-compatible re-exports in `websearch/providers/*_provider.py` (used by the search adapters only); `IssueTracker.search_issues(jql)`; product names in contract docstrings.

## 3. The rows

| row | result at S | result at S2 | places read, reason | to confirm at M3 |
| --- | --- | --- | --- | --- |
| CTR-01 | WOULD FAIL | WOULD PASS | section 2 | E: contract boundary gate, provider switch gate, the two observability tool test files |
| CTR-02 | WOULD FAIL | WOULD PASS | section 2 | same |
| CTR-05 | WOULD PASS | WOULD PASS | `LogSearchBackend` is a narrow one-method port with typed request and result | judgement of the verdict |
| CTR-06 | WOULD PASS | WOULD PASS | new contract symbols and tool schema are product-neutral; the gate test line now uses `isinstance` | E: `test_ebh_2a_public_contract_boundary_gate.py` |
| BND-03 | WOULD PASS | WOULD PASS | added imports: no new upward edge | E: BND-03 gates |
| BND-04 | WOULD PASS | WOULD PASS | the new private module is imported only inside its provider family | E: leakage and boundary gates |
| BND-05 | WOULD PASS | WOULD PASS | web search resolution now takes an explicit selection; no new provider switch | E: provider switch and construction gates |
| CMP-07 | WOULD PASS | WOULD PASS | module-level `websearch_node` helpers and default resolution removed with no reader; no temporary path added | E: deprecation gates |
| CTR-04 | NOT DETERMINABLE (P, O) | NOT DETERMINABLE (P, O) | the four new contract symbols are in a package outside the two manifest roots, as before | P: published manifest and classification; or O ruling |
| CMP-08 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | untouched by S..S2: result at S stands (`document_parser.py` unchanged) | O; E: shim gates |
| BND-01, BND-02 | untouched (result at 9d91c812: PASS) | untouched | untouched by S..S2: result at S stands (the changed `PLATFORM_FOUNDATION` satellite is not Dependency Direction) | E: layer gates |
| BND-06, CMP-01 to CMP-04 | WOULD PASS | WOULD PASS | untouched by S..S2: result at S stands (no transport, schema version, event payload type or fixture changed) | as at S |
| CMP-05, CMP-06 | untouched | untouched | untouched by S..S2: result at S stands | - |
| CTR-03, TYP-01 to TYP-06 | WOULD PASS | WOULD PASS | untouched by S..S2: result at S stands (no file under `intergrax/contracts` changed) | as at S |

The `frz08` unit changes the manifest drift checker and the composition manifest rule; none of my rows reads the composition manifest.

## 4. Limits

- No run. Every "E" entry is unproven, including the new and changed tests.
- The statement "no fact remains" is bounded: the delta, pattern searches for provider client access, private attributes, lookups by name, vendor SDK imports outside integration and adapter packages, and imports of concrete providers in consumer packages. It is not a reading of every consumer call on every port. F7 was found only in my fifth leg, so I do not call the search exhaustive.
- Outside my rows and not judged here: the web search behaviour change (one failing provider now fails the search), the dotted field names in log hit `source`, and `langgraph_nodes.py` passing `serialize=True` to `search_sync`.
