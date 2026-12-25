# Confirmation of the second repair set at the candidate head (not a verdict)

Item: AFS-W7-05-P176. Work package C (FRZ-RPL-01..04).

This record counts for nothing until a verdict is given at a pinned M3. It claims no pin, no acceptance and no row status.

- Candidate head read: `14db7353cbb8aa74cf25cd76210d3f368e660809` (`afs-final-repair-package-2`, not merged, not pinned).
- Previous read: `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (`WP_C_PREP_READ_PKG2_CANDIDATE_f8aae017.md`).
- Changed paths were taken from `git diff --name-status` between the two heads.

## Point 2: the facts named at S (F-RPL04-1, cause key `RPL04-CONSUMER-BOUND-TO-VENDOR-PROTOCOL`)

Paths are under `intergrax/` unless stated.

| Row | Fact label | Still true | File and line |
| --- | --- | --- | --- |
| RPL-04 | The tool takes `backend.rest_client` | no | `tools/providers/observability/service.py:80-83` calls only `LogSearchBackend.search_logs` |
| RPL-04 | The tool reads vendor `config.index`, `timestamp_field` and private `_http_client` | no | same; no private attribute access under `tools/providers` (AST search, no hit) |
| RPL-04 | The tool parses Elasticsearch `hits.hits._source` | no | parsing is in `integrations/providers/observability_backend/_log_search_wire.py:26-58` |
| RPL-04 | The observability contract has no log search | no | `integrations/contracts/observability_backend.py:54-79` |
| RPL-04 | `logs.search` fails on OpenSearch with `AttributeError` | no | `opensearch/client.py:109`, `opensearch/integration.py:139`; probe below |
| RPL-04 | A backend without the capability is not refused by contract | no | `service.py:80-81` |
| RPL-04 | No node runs `logs.search` over two providers or guards the private reach | no | `tests/unit/tools/providers/observability/test_log_search_providers.py` (both providers, refusal, guard, seeded negative control) |
| RPL-04 | Tool documentation and bundle texts bind log search to Elasticsearch | no | `tools/providers/observability/USAGE.md:40,56`; `bundle.py`, `contracts.py` query texts are neutral |

Probe (own script, not committed): the `intergrax` tree of the candidate exported with `git archive`, both slugs resolved through the integration catalog, `logs_search` called with an unreachable URL. Both resolved objects pass `isinstance(..., LogSearchBackend)` and both calls end in `ConnectError` at the HTTP request, not before it. Exit code 0.

Same-defect searches on the exported tree: the list of modules outside runtime, applications and integrations that import integration providers or `_shared` is identical to the list at S; no `rest_client` or `_http_client` reach to an integration client outside `intergrax/integrations`; no `/_search`, `/_count`, `/_bulk` or `_source` use under `intergrax/tools` and `intergrax/applications`.

## Point 3: rows

| Row | Result at S | Result at candidate | Places read | Reason | Confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-RPL-01 | WOULD PASS | WOULD PASS | delta list; `tests/qualification` not changed | Representative proofs are untouched; the provider changes are additive; the removal of the web search default constants leaves selection by catalog slug | EBH-5 nodes green at M3 |
| FRZ-RPL-02 | WOULD PASS | WOULD PASS | same | untouched by S..candidate as to the custom implementation proofs: result at S stands | EBH-5 nodes green at M3 |
| FRZ-RPL-03 | WOULD PASS | WOULD PASS | same; new log search node | The proofs are untouched; the new node uses an injected HTTP transport, not a monkeypatch | EBH-5 nodes green at M3 |
| FRZ-RPL-04 | WOULD FAIL | WOULD PASS | `service.py`, `bundle.py`, `contracts.py`, tool `USAGE.md`, contract, both providers, `tools/registry/wiring.py:293-299`, `web_search_resolution.py`, `websearch_executor.py`, `tools/providers/websearch/service.py`, the new node | F-RPL04-1 is closed: the consumer depends on a neutral capability and switching Elasticsearch and OpenSearch needs no consumer change. No other fact that by itself fails the row was found at the candidate | the node list below |

Node list for RPL-04 at M3 (same pin): `test_log_search_providers.py`; `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py` with its negative control; `test_ebh_3_dependency_ownership_gate.py`; `test_nt_rpl_red_first_probes.py`; `test_wf_colocated_drain_protocol.py`; `tests/unit/multimedia/test_rw_ctr_media_provider_contract.py`; `test_ebh_2a_public_contract_boundary_gate.py` (changed in the delta); the PT-VBN verdict at the same pin.

Change against the weighed limits of the previous read: limit (1) no longer applies to web search, because the default slug constants are removed and `resolve_web_search_providers` requires an explicit selection. It stays for media and document parser settings (not in the delta).

## Limits

- No pytest run and no CI run opened for this confirmation; node results are to be taken at M3. The probe and the source searches are the only executions.
- Generated manifests, the manifest README, the held-path freeze file, the ladder and fingerprint pins were not weighed. No result here rests on a pin.
- The documentation changes of the delta were not read in full; only statements on log search and provider defaults were searched.
- Weighed, not counted against a row (unchanged judgement):
  - `intergrax/applications/_shared/scaling_wiring.py:74` still passes `provider="celery"`.
  - `errors.capture` looks up `capture_message` by name (`service.py:133-137`), and tool `USAGE.md:59` names it as an `ObservabilityBackend` method although no such declaration was found in the contracts. A provider change needs no consumer change.
  - `scripts/docs/generate_integration_usage_docs.py:395-407` still holds the older Elasticsearch provider text; it describes that provider only. Running the generator would overwrite the provider `USAGE.md`.
  - Media provider, document parser settings and RAG handler points, and the absence of a vendor-switch node for media, web search and document parser, stand as in the previous read.
- Outside my rows, seen while reading: `intergrax/websearch/integration/langgraph_nodes.py:83` passes `serialize=True` to `search_sync`, which has no such parameter. The same is true at S, so it is not from this delta.
