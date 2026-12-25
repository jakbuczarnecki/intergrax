# Preparation read at the candidate head of repair package 2 (not a verdict)

Package WP-H (26 rows: BND 6, CMP 8, CTR 6, TYP 6). Item AFS-W7-05-P161.
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## 1. Header

- Head read: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, not merged, not pinned).
- Compared with G2 in force `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- This file counts for nothing until a verdict is given at a pinned M3. It changes no row, register or checklist.
- Method: static reading with `git show`, `git diff` and `git grep`. No test and no gate was run.
- Not counted, as the order says: manifests, manifest README, held-path freeze file, ladder, and fingerprint pins that still name old content.
- Result at S: `FRZ-CTR-01` and `FRZ-CTR-02` WOULD FAIL, on one fact (F7) that my earlier legs missed. It is not new at S: the same lines are at G2. `FRZ-CTR-06` and the other facts A1 to A6 no longer stand in the way.

## 2. Facts for the rows rated WOULD FAIL at G2

| row | fact | still true at S | file and line at S | smallest closing action | held path |
| --- | --- | --- | --- | --- | --- |
| CTR-01, CTR-02 | A1 web search executor builds Google and Bing providers | no | resolved by slug in `intergrax/integrations/registry/web_search_resolution.py` line 22 onward; no direct `GoogleCSEProvider()` or `BingWebProvider()` found outside tests | none | - |
| CTR-02, CTR-06 | A2 redrive declarations and binding tables in a contract module | no | `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py` is gone; bindings are in `intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py`; no reader of the old module found | none | - |
| CTR-01, CTR-02 | A3 document loader config imports the Docling provider types | no | `intergrax/rag/document_loaders/config/document_loader_config.py` lines 8, 16 use `resolve_document_parser_settings`; handlers use `DocumentParserMode` of `intergrax/integrations/contracts/document_parser_settings.py`; no `integrations.providers` import of Docling left in `intergrax/rag` | none | - |
| CTR-02, CTR-06 | A4 durability mechanism of the KV contract is Redis only | no | `intergrax/distributed/contracts/kv_store.py` line 13 onward names the mechanism without a product; the Redis mapping is in the Redis provider | none | - |
| CTR-02, CTR-06 | A5 scaling policy vocabulary is Celery and Kubernetes (first site) | no | `intergrax/contracts/scaling_policy.py` lines 12-23 | none | - |
| CTR-02, CTR-06 | A5 capacity ports and control plane tokens (second site) | no | `intergrax/runtime/capacity/provisioner.py` lines 23-35; `control_plane_governance.py` lines 27-30; old names and values found nowhere in product code, fixtures, architecture or technical documents | none | - |
| CTR-02, CTR-06 | A6 observability port parameter is `promql` | no | `intergrax/integrations/contracts/observability_backend.py` lines 62-75 take `query` in the language of the backend | none | - |
| CTR-01, CTR-02 | **F7 (missed before, present at G2)** the log search tool reads the provider client instead of a contract | **yes** | `intergrax/tools/providers/observability/service.py` lines 87-91 and 142-156 | declare a log search capability on a contract with a neutral result, implement it in the Elasticsearch and OpenSearch integrations, and let the tool call it | yes |

F7 in detail. Cause key `tool-consumer-reads-provider-client`. Severity MEDIUM.

- `logs_search` (and `logs_tail` through it) takes `rest_client` from the backend by attribute lookup. `ObservabilityBackend` (`observability_backend.py` line 55 onward) has no such member and no log search method.
- It then reads `rest_client.config.index`, `rest_client.config.timestamp_field` and the private `rest_client._http_client`, posts an Elasticsearch `_search` request with `query_string`, and parses the Elasticsearch response.
- Six observability providers expose a `rest_client`. Only the Elasticsearch family has the shape the tool assumes.
- The binding is written down (`tools/providers/observability/USAGE.md`, `TOOLS_selection_and_plugins.md`), which states it but does not make it a contract. I found no ruling in the decision register or the operator decision files, and no entry in the deferred findings, under the terms `logs.search`, `rest_client`, `lucene`, `query_string`.
- Row text applied: "consumers depend on contracts" (CTR-01) and "concrete provider leakage = 0" (CTR-02). The tool is a generic catalog consumer, not the adapter of Elasticsearch.
- CTR-06: not counted. The tool input `LogsSearchInput.query` is a plain string whose description names "Lucene query_string for Elasticsearch" (`contracts.py` lines 44, 63); the binding is in the service. A verdict that reads this tool input schema as the deciding contract would reach CTR-06 as well. The closing action should reword the description.

### Seen and not counted

`IssueTracker.search_issues(jql)` (declared provider-native); product names in docstrings of `observability_backend.py` and `rate_limiter.py`; `capture_message`, `query_traces`, `log_eval` looked up by neutral name although the port does not declare all of them; `runtime/capacity/prometheus_bridge.py` (standalone helper, no caller found); `production_adapters.py` binding the Kubernetes provider (composition); `elasticsearch_export_wiring.py` (wiring for one named backend); `docling_converter_factory.py` (shim that now goes through the registry); `application_registry.py` `K8S` (decided earlier).

### Is the list complete

Within these bounds A1 to A6 are closed and F7 is the only fact I know that would fail a row: the delta paths named above, the contract packages for vendor terms, and pattern searches for provider client access (`rest_client`, `_http_client`, private attributes on clients and backends, attribute lookups on backend, client and store names). I do not claim more: F7 was found only in this leg. Unread: the observability provider files and the `integrations/_shared` factory and client diffs line by line (import and signature level only), the Docling provider diffs line by line, and consumer calls on ports that no pattern above catches.

## 3. The other rows

"Untouched" means no changed path of `f8085e40..S` that I could map to what the row reads.

| row | result at G2 f8085e40 | result at S | places read, reason | to confirm at M3 |
| --- | --- | --- | --- | --- |
| BND-01 | not read at G2 (PASS at 9d91c812) | untouched: the one changed line of `PLATFORM_FOUNDATION.md` is not in Dependency Direction | diff of that file | E: layer boundary gate |
| BND-02 | not read at G2 (PASS) | untouched: same reason; no new upward import outside `runtime` and `applications` | diff, added imports | E: hardening-3 and BND-03 gates |
| BND-03 | not read at G2 (PASS) | WOULD PASS | added imports of the whole delta; no new upward edge | E: BND-03 gates |
| BND-04 | not read at G2 (PASS) | WOULD PASS | `integrations/_shared` import lines; no new private import across a layer | E: `test_wa_integrations_shared_leakage.py`, `test_ebh_2a_public_contract_boundary_gate.py` |
| BND-05 | WOULD PASS | WOULD PASS | two registry resolution modules import providers inside functions and switch on no slug; `lab_application` router compares a neutral mode | E: provider switch and construction gates |
| BND-06 | not read at G2 (PASS) | WOULD PASS | router diff (mode enum only), capacity and redrive changes add no transport | E: transport semantics and typed transport gates |
| CMP-01 | not read at G2 (PASS) | WOULD PASS | renamed values and a moved module add no parallel authority | E: compat_x inventory gates |
| CMP-02 | not read at G2 (PASS) | WOULD PASS | old enum values have no loader, fixture or stored schema found; no version line changed | E: version owner gates |
| CMP-03 | not read at G2 (PASS) | WOULD PASS | same | E: persisted schema inventory |
| CMP-04 | not read at G2 (PASS) | WOULD PASS | control plane tokens renamed; no event payload type added | E: event evolution gates |
| CMP-05 | WOULD PASS | untouched: nothing under `intergrax/core` or the plugin admission surface changed | diff file list | - |
| CMP-06 | not read at G2 (PASS) | untouched: no migration surface changed | diff file list | - |
| CMP-07 | not read at G2 (PASS) | WOULD PASS | the `DoclingMode` alias is removed with no reader left; no temporary path without removal condition added | E: deprecation gates |
| CMP-08 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | the COMPAT-X hit on `document_parser.py` still needs the Operator answer. Also: the Docling shim body changed with the same identity, and `document_loader_config.py` lost one compatibility marker | O; E: shim reconciliation and inventory gates |
| CTR-03 | WOULD PASS | WOULD PASS | no new dictionary pseudo-contract in the added contract lines | E: CTR-03 gates |
| CTR-04 | not read (with the Operator) | NOT DETERMINABLE (P, O) | new module `integrations/contracts/document_parser_settings.py` is outside the two manifest roots | P: published contract manifest and classification; or O ruling |
| CTR-05 | WOULD PASS | WOULD PASS | `DocumentParserSettings`, `SearchClientIntegration`, `WebSearchProviderSource` are narrow ports; the last two return `object` and the registry checks the type | judgement of the verdict |
| TYP-01 | not read at G2 (PASS) | WOULD PASS | ratchet baselines shrink (796 to 795 files, one dispatch token less) | E: ratchet baseline gate |
| TYP-02 | WOULD PASS | WOULD PASS | no new `Any` in contract lines | E: new-Any and headroom gates |
| TYP-03 | not read at G2 (PASS) | WOULD PASS | two new `-> object` returns in `integrations/contracts/search_provider.py`, outside the ruled surface `intergrax/contracts` | E: new-object gate |
| TYP-04 | not read at G2 (PASS) | WOULD PASS | no new reflective access in contract lines | E: ratchet and EBH-2I gate |
| TYP-05 | not read at G2 (PASS) | WOULD PASS | dispatch count goes down | E: TYP-05 nodes |
| TYP-06 | not read at G2 (PASS) | WOULD PASS | no new ignore or cast in contract lines | E: TYP-06 ratchet |

## 4. Fingerprint pins my rows depend on

- TYP rows: the typed ratchet baselines (`governance/qualification/` and `scripts/qualification/`), already changed in this package.
- CMP-08: the fixtures of `tests/fixtures/compat_x` (not changed in this package).
- CTR-04: the published contract manifest (regenerated at the pin).
- No node my rows rest on reads the `roadmap_replay_x` or `ebh_7` fingerprint pins. A red there would still fail the CI job that carries the EBH7 artifact, so the pins must be moved before the runs are taken.

## 5. Limits

- No run. Every "E" entry is unproven.
- Rows not read at G2 carry their 9d91c812 verdict plus this delta reading only; the change from 9d91c812 to G2 was not reread for them here.
- No rating rests on an unanswered Operator point except CMP-08 and CTR-04, where the dependency is named.
