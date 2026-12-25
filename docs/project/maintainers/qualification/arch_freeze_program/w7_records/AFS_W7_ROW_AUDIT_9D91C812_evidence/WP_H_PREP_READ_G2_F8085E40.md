# Preparation read at G2 f8085e40 (not a verdict)

Package WP-H, rows FRZ-CTR-01, FRZ-CTR-02, FRZ-CTR-06. Item AFS-W7-05-P140.
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Tree read: `f8085e40f474460bf00fa8cc0357d539f4cecd53`. Earlier verdict: `WP_H_ROW_AUDIT_VERDICT_9D91C812.md` (unchanged).

This file is not a verdict and changes no row status. It counts for nothing until a verdict is stated at a pinned M3.

## Results

| Row | Verdict at 9d91c812 | Result of this read | Places read at G2 | Reason | To confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-CTR-01 (consumers depend on contracts) | FAIL (K2) | WOULD FAIL, MEDIUM | `multimedia/{audio_loader,video_loader}.py`, `integrations/registry/media_resolution.py`, `websearch/service/websearch_executor.py`, `websearch/providers/{bing,google_cse}_provider.py` | Loaders repaired (R1). The same defect remains in web search (F1) | F1 closed or ruled; needs run of the contract-boundary and provider-switch gates at M3 |
| FRZ-CTR-02 (concrete provider leakage = 0) | FAIL (K1, K2) | WOULD FAIL, MEDIUM | the above and `contracts/external_operation_redrive_trusted_effect_contracts.py`, all modules under `*/contracts` | Imports repaired (R2). F1 and F2 remain | F1 and F2 closed or ruled; same runs |
| FRZ-CTR-06 (contracts do not encode concrete vendor/runtime implementation) | FAIL (K1) | WOULD FAIL, LOW | the redrive contract module; literal search over `intergrax/contracts` | Concrete imports repaired (R2). The encoded implementation ids remain (F2) | F2 closed or ruled; needs run of `test_ebh_2a_public_contract_boundary_gate.py` at M3 |

Paths in this file are under `intergrax/` unless they start with another root.

## What is repaired

- R1. The media loaders resolve `MediaDownloader` and `MediaTranscriber` contracts through the catalog (`integrations/registry/media_resolution.py`). They import no provider module.
- R2. The function `assert_sanctioned_class_b_catalog_tool_provenance` left the contract module and is in `tools/providers/http/class_b_qualification_provenance.py` (line 70). A scan of every node of every module under `intergrax/contracts` found no function-local boundary violation and no dynamic import. `tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py` now checks that one module at any depth; `import_extraction.py` still reads module-level statements for the others.

## What remains

### F1: web search builds two vendor providers itself (CTR-01, CTR-02). Cause key K2. MEDIUM.

- `websearch/service/websearch_executor.py` lines 14-15 import `GoogleCSEProvider` and `BingWebProvider`; `_build_default_providers` constructs both (from line 93; calls at lines 101 and 108), used whenever `providers` is None. `websearch/integration/langgraph_nodes.py` line 75 constructs the executor without providers.
- The two imported modules are re-exports of `integrations.providers.search_provider.*.web_client`, so an import scan of the executor shows no provider import. The provider-switch gate does not scan `intergrax/websearch`.
- The executor accepts `List[WebSearchProvider]`, so a contract seam exists; the default path does not use catalog or profile resolution.
- The code is the same as at 9d91c812. I did not report it there; my search listed only direct importers of provider modules. It is a miss of my earlier leg, not a change in this delta.
- No ruling or register entry about it was found (operator decisions, deferred findings, known-red register searched by name).
- Smallest closing action: resolve the default providers through the integration catalog, as R1 does (held path), or a recorded Operator ruling that accepts the default composition.

### F2: a public contract module still encodes concrete implementation ids (CTR-02, CTR-06). Cause key K1. LOW for CTR-06.

- `contracts/external_operation_redrive_trusted_effect_contracts.py`: `operation_key` at lines 34, 51, 62, 73 (`http_rest.*`, `mcp_catalog.tools_call`) and the two sanctioned binding tables (about lines 93-139) that name provider ids `http_rest`, `mcp_catalog`, `platform` and tool ids including `http.idempotent_post.qual`.
- This is the second half of the fact I recorded as K1. My earlier closing action named only the provenance check; the ids are still in the contract, and the criterion is about what contracts encode. They are first-party ids held as strings, not vendor SDK types, hence LOW.
- Smallest closing action: move the binding tables beside the providers or the runtime admission and keep the effect-contract shape in `contracts` (held path), or a recorded Operator ruling that sanctioned effect ids are contract data.

## Seen and not counted

- `runtime/external_operations/sanctioned_physical_redrive_dispatch_admission.py` (line 34) and `tool_external_operation_redrive_binding.py` (line 22) now import the provenance check from the concrete `http` tool provider package. The same dependency existed through the contract module before. The results above do not rest on it.
- `rag/document_loaders/config/document_loader_config.py` re-exports the Docling `DoclingMode`, and the RAG document handlers branch on it to pick Docling parsers. Not weighed as a cause.
- The eight registered module-level debt entries (EBH2A-D ids named in my verdict) are still registered.

## Other rows of this package the delta may disturb (names only, no rating)

| Row | Path |
| --- | --- |
| FRZ-CTR-03, FRZ-TYP-02 | `integrations/contracts/document_parser.py` (`MediaTranscriber.translate_audio` returns `dict[str, Any]`) |
| FRZ-CTR-05 | `integrations/contracts/document_parser.py` (media protocols in the document-parser contract module) |
| FRZ-CMP-08 | `multimedia/audio_loader.py` (shim), and the COMPAT-X hit on `document_parser.py`, pending Operator decision |
| FRZ-CMP-05 | `core/plugins/first_party.py`, `core/plugins/admission.py`, `rag/bootstrap/entry_point_load.py` |
| FRZ-BND-05 | `applications/_shared/*wiring*.py`, `runtime/vendor_knowledge/*composition*.py`, `applications/local_workspace_application/workspaces/*wiring*.py` |

FRZ-CTR-04 is outside this leg.

## Evidence pointers

`ci full` run 51688923401 and Regression gate runs 51688397197 (at G2) and 51694359741 (at merge `e7d7c26a`): head and conclusion `success` read; job contents and JUnit artifacts not read.

## Limits

- No test was run. No pytest, class E run or replay counter.
- Not read: the PT-Q02 report, the RB-2 g7 findings, deferred rows DF-177..DF-220 (searched only for the web-search names); OD-AF-58 read only by matching lines.
- The 64 held paths were listed; diffs were read only where the three rows touch them.
- The scans follow absolute import statements. Relative and computed imports outside `contracts` were not searched. Vendor SDK imports outside `contracts` (the `ollama` use named in the matrix sections) were not re-read.
- The search for further consumers of provider re-exports was not exhaustive: I read the web-search and document-loader cases.
- One scan run from the read-only G2 checkout created an empty virtual environment there; I removed it. Python byte-code caches may remain under `testing_support/` of that checkout.
