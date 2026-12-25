# Preparation read at the candidate head of repair package 2 (not a verdict)

- Work package WP-C, rows FRZ-RPL-01..04. Item: AFS-W7-05-P163.
- Head read: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317, open, not pinned), compared with G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- This is a preparation result. It is not a verdict, changes no row status and counts for nothing until a verdict is stated at a pinned M3.

## Correction of my earlier reads

My G2 read rated FRZ-RPL-04 WOULD PASS. That is wrong. The fact F-RPL04-1 below was true at `9d91c8120c`, at G2 and is true at `S`; `service.py` is not changed by either package. I missed it because my search for the same defect followed imports of provider packages, and this consumer imports none.

## Point 2: rows rated WOULD FAIL at G2

None. FRZ-RPL-04 was FAIL at `9d91c8120c` (multimedia loaders bound to concrete providers) and WOULD PASS at G2. That repair still holds at `S`: `intergrax/multimedia/` and `intergrax/integrations/registry/media_resolution.py` are unchanged from G2.

## Point 3: rows of this package

| row | result at G2 f8085e40 | result at S | places read | reason | to confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-RPL-01 | not read (PASS at 9d91c812) | WOULD PASS at this tree | changed paths of the delta, `intergrax/integrations/examples`, `tests/qualification/ebh_5` (not changed) | The delta touches provider files of categories the proofs select (search, observability, document parser, key-value); contract changes there are additions or the durability member rename, and no EBH-5 test names that enumeration. F-RPL04-1 concerns a tool capability, not a representative default provider of this row's proofs | EBH-5 nodes green at M3 |
| FRZ-RPL-02 | not read (PASS at 9d91c812) | WOULD PASS at this tree | same | The custom implementation proofs (`CustomMemoryKvPlugin`, adapter registry, external plugin) have no changed input that I found | EBH-5 nodes green at M3 |
| FRZ-RPL-03 | not read (PASS at 9d91c812) | WOULD PASS at this tree | same | No proof under `tests/qualification/ebh_5` is changed, so none became monkeypatch-based | EBH-5 nodes green at M3 |
| FRZ-RPL-04 | WOULD PASS (wrong, see above) | WOULD FAIL (MEDIUM) | listed below | One Tier-0 consumer of the observability backend is written against the Elasticsearch client (F-RPL04-1) | after a repair: the node named below, `test_rw_bnd05_provider_switch_gate.py` and its negative control, `test_ebh_3_dependency_ownership_gate.py`, `test_nt_rpl_red_first_probes.py`, `test_wf_colocated_drain_protocol.py`, `tests/unit/multimedia/test_rw_ctr_media_provider_contract.py`, the PT-VBN verdict at the same pin |

## F-RPL04-1 (MEDIUM): `logs.search` and `logs.tail` are bound to the Elasticsearch client

- Cause key: `RPL04-CONSUMER-BOUND-TO-VENDOR-PROTOCOL`.
- Fact, all at `S`:
  - `intergrax/tools/providers/observability/service.py:87` takes `backend.rest_client`, which is no member of `ObservabilityBackend`.
  - The same file, lines 142-156 (`_search_log_documents`), reads `rest_client.config.index` and `timestamp_field`, builds an Elasticsearch `query_string` body and posts `/{index}/_search` through the private attribute `rest_client._http_client` (line 151). Lines 159-199 parse the Elasticsearch `hits.hits._source` shape.
  - `intergrax/integrations/contracts/observability_backend.py` declares no log search operation.
  - `intergrax/tools/providers/observability/USAGE.md:40` offers `elasticsearch` and `opensearch` for the `logs` role. `OpenSearchRestClient` keeps its HTTP client as `self._http` (`opensearch/client.py:30`), so the documented second backend fails.
- Runtime check (one script outside the test suite, on an export of the `intergrax` tree of `S`, fake HTTP client): `logs_search` with `OpenSearchRestClient` as the `logs` role backend raises `AttributeError: 'OpenSearchRestClient' object has no attribute '_http_client'` before any request.
- The covering test uses only a fake Elasticsearch client (`tests/unit/tools/providers/observability/test_observability_tools.py`, `test_logs_search`). The closed-list gate does not see the binding because no provider package is imported.
- Smallest closing action: a log search capability in `integrations/contracts/observability_backend.py` that returns neutral records; the request and hit parsing move into the Elasticsearch and OpenSearch providers; the tool consumes only that capability and refuses a backend without it; a node that runs `logs.search` over both providers (or a non-Elasticsearch implementation) and a guard against the private reach; `USAGE.md:56` corrected.
- Changes a held path: yes.
- Belongs to the same fix, not rated on their own: the schema text "Lucene query_string for Elasticsearch" (`contracts.py:44`), the tool descriptions and tags that name vendors (`bundle.py:92-150`), the error code `invalid_elasticsearch_response`.

## Completeness

For FRZ-RPL-04 F-RPL04-1 is the only fact I found at `S` that fails the row by itself; the list is complete only within the searches listed below, and those searches have missed one fact twice before.

## Read for FRZ-RPL-04

- Imports of `integrations.providers` / `_shared` in `intergrax/` outside `runtime`, `applications`, `integrations`: at `S` the G2 list minus `rag/document_loaders/config/document_loader_config.py` and `rag/document_loaders/parsers/docling_converter_factory.py`; nothing new.
- Added lines of the delta under `intergrax/runtime`, `intergrax/applications`, `applications`, `agents`: one added provider import, in `lab_application/serving/fastapi_router.py`, which is on the closed list.
- Outside `integrations/`: searches for `rest_client`, for reach into a private client attribute of another object, for literal vendor HTTP paths, and for optional-attribute access on backends. The only vendor-shaped consumer found is F-RPL04-1.
- `websearch_executor.py` and `integrations/registry/web_search_resolution.py`: the executor imports no concrete provider now; default slugs live in the resolution module.
- `integrations/registry/document_parser_settings_resolution.py`, the docling provider files and the RAG diff; `runtime/capacity/` (`production_adapters.py` is a listed composition root, `queue_depth.py`, `prometheus_bridge.py`), `applications/_shared/scaling_wiring.py`.

## Limits of the row, weighed and not counted

1. Media provider choice is still a source edit of `media_resolution.py` (lines 14-15); the same form now for web search (`google_cse`, `bing`) and document parser settings (Docling, imported in the resolution module). A switch edits the resolution module, not a consumer.
2. `scaling_wiring.py:74` passes `provider="celery"` to the queue depth factory (at G2 the same value was the factory default). Kafka and RabbitMQ task records carry their own provider name, so after a queue switch the depth reads zero unless this wiring is edited. I read the wiring as the place of selection, not a consumer; no product caller passes `kv_store` today. A reading that treats it as a consumer would add a second failing fact with a one-line closing action on a held path. Worth closing together with F-RPL04-1.
3. `prometheus_bridge.query_gauge` speaks the Prometheus HTTP API directly. I found no caller of it in `intergrax/`, so no consumer is bound through it.
4. The RAG handlers and parsers still name Docling and other backends by name (backend-specific parser implementations behind the `DocumentParser` contract and the handler registry). A stricter reading would not pass this.
5. No node proves a media, web search or document parser vendor switch. The EBH-5 inventory statement CONFIG_ONLY for `integration.document_parser` is still not true for media.

## Fingerprint pins

No result above rests on a fingerprint pin of its own. As the brief states, the production-delta disposition rows for the paths of this package do not exist at `S`, and helpers under `tests/qualification/roadmap_replay_x` and `tests/qualification/ebh_7` name changed files; the EBH-7 convergence side of the four rows needs them moved after the pin.

## Dependencies on open points

The COMPAT-X question on `integrations/contracts/document_parser.py` is unanswered. It does not change these results; if the answer edits a path named above, repeat the read for it.

## Not read or run

- No test was run; no CI run or artifact was opened. The only execution is the one script named under F-RPL04-1.
- The modules on the closed list of `test_rw_bnd05_provider_switch_gate.py` were not reviewed one by one; the gate was not run at `S`.
- The changed observability integration files and `integrations/_shared/p2..p6` were not read line by line.
- The `replay_x` and `ebh_7` helpers, the unit notes and the merged document text were not read. No live vendor backend.
