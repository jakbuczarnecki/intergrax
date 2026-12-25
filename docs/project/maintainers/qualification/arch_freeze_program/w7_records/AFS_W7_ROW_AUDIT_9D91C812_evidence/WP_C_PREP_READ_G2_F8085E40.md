# Preparation read at G2 f8085e40 (not a verdict)

- Work package WP-C, row FRZ-RPL-04 only. Item: AFS-W7-05-P141.
- Read at G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53`, compared with `ac333eac83a428f0db1f986fe63234cfb826320f` (same product tree as the audited candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002`).
- This is a preparation result. It is not a verdict, changes no row status and counts for nothing until a verdict is stated at a pinned M3. My other verdicts (FRZ-RPL-01..03) are untouched.

## Result

| row | verdict at 9d91c812 | result of this read | places read at G2 | reason | what must be confirmed at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-RPL-04 | FAIL (MEDIUM) | WOULD PASS at this tree | listed below | The fact behind the FAIL is no longer true: the multimedia consumers import no concrete provider and depend on the `MediaDownloader` / `MediaTranscriber` contracts resolved through the integration catalog. A change of the selected provider is made in the resolution module, not in a consumer. Limits below. | product tree of M3 equal to G2; needs run at M3: `tests/unit/multimedia/test_rw_ctr_media_provider_contract.py`, `test_rw_bnd05_provider_switch_gate.py` with its negative control, `test_ebh_3_dependency_ownership_gate.py`, `test_nt_rpl_red_first_probes.py`, `test_wf_colocated_drain_protocol.py`; M3 pin and the PT-VBN verdict at the same pin |

## What was read

- `intergrax/multimedia/video_loader.py`: `yt_download_video` and `transcribe_to_vtt` call `resolve_media_downloader()` / `resolve_media_transcriber()`; no provider import.
- `intergrax/multimedia/audio_loader.py`: the same for `yt_download_audio` and `translate_audio`.
- `intergrax/integrations/registry/media_resolution.py`: resolves `DOCUMENT_PARSER` with the constant default slugs `yt_dlp` and `whisper` (lines 14-15 of the added file), and refuses a provider that does not satisfy the contract.
- `intergrax/integrations/contracts/document_parser.py`, the `whisper` adapter and integration, the `yt_dlp` bundle and integration: the two capabilities are implemented behind the contracts.
- The default path `default_loader.py` -> video handler -> `VideoSmartParser` -> `VideoSmartLoader` -> `transcribe_to_vtt` now ends at the contract.
- The same defect elsewhere: a search of `intergrax/` outside `runtime`, `applications` and `integrations` for imports of `integrations.providers` / `_shared` gives the same module list as at the candidate minus the two multimedia modules. No direct `whisper`, `yt_dlp`, `deepgram` or `docling` SDK import was found outside `integrations/providers` (`ollama` only inside `llm_adapters/providers`). Added lines of the held delta under `intergrax`, `agents` and `applications` add no concrete-type check of the kinds searched; the added provider imports are inside provider packages or `runtime/vendor_knowledge` (the area the closed-list gate names as a provider composition area).
- K1 paths (`external_operations`, `class_b_qualification_provenance`): two runtime modules now import an HTTP qualification tool module directly. It is a tool-specific provenance check that existed before behind a lazy import, not a vendor or backend selection; not counted.

## Limits of the repair (weighed, not counted as a failure of this row)

1. No profile, environment variable or injected object chooses the media provider: `media_resolution` always passes an explicit slug, and the two loaders pass none. A switch is a source edit of `media_resolution.py`. The row asks that a switch does not modify consumers, which holds; it does not by its text ask for a configuration-only switch.
2. No node proves a switch. `test_default_wiring_reaches_both_providers` proves the default wiring by patching the vendor functions. My verdict at the candidate named "a node proving a switch without a consumer edit" as part of one closing action. Read against the row text, I do not require it: the row is a prohibition, and what it prohibits (a consumer bound to a concrete vendor) is shown absent by the code and the import scan. Only one implementation of each new contract exists, so there is no second vendor to switch to.
3. The EBH-5 inventory records `integration.document_parser` as CONFIG_ONLY. For media download and transcription that is not so at G2 (limit 1). This is a record claim to correct or scope.
4. `audio_smart_loader.py` and `rag/document_loaders/parsers/audio_smart_parser.py` resolve the catalog slug `"whisper"` by name (unchanged by the delta; I did not name this at the candidate). Other RAG parsers do the same for their own backend (`pymupdf`, `python_docx`, `openpyxl`, `unstructured`, `docling`). I read these as backend-specific parser implementations behind the `DocumentParser` contract and the handler registry, so a different backend is a different parser or handler, not an edit of the pipeline. A reading that treats each of them as a consumer would not pass this row.
5. DF-191 and DF-192 (media resolution after a `core` preset bootstrap; untested refusal branches) are functional and test gaps. They do not bind a consumer to a vendor.

## Dependencies on open points

- The COMPAT-X heuristic hit on `MediaTranscriber.translate_audio` is not decided. It does not change this result. If the answer leads to an edit of a held path named above, this read must be repeated for that path.

## Other rows of this package possibly disturbed

None expected among FRZ-RPL-01, FRZ-RPL-02 and FRZ-RPL-03. The delta changes plugin admission and several registries (`intergrax/core/plugins/`, runtime and tool registries); whether carry-over applies is decided at the M3 candidate under specification section 1.8a rule 2.

## Not read or run

- No test was run for this read, and no CI artifact or run log was opened. `ci full` 51688923401 and the Regression gate runs named in the brief are pointers I did not check.
- `runtime`, `applications` and `agents` rely on the closed-list gate; its listed modules were not reviewed one by one.
- The PT-Q02 report and the RB-2 g7 findings were not read. From the deferred findings only rows matching the media resolution terms were read.
- No runtime reproduction, no live vendor backend.
