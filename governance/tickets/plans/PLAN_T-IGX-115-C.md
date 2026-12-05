# PLAN T-IGX-115-C — KR-16 stale RAG tests

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-16 (G-25, PDC debt A-14): three red tests reported as test-side staleness: two in `test_fixture_dataset_ingestion.py` (`load_documents()` requires `tenant_id`; the file calls it without) and `test_image_smart_document_handler.py::test_image_handler_builds_parser`. Both files are under `tests/integration/rag/document_loaders/`; the `file_scope` in `known_red_register.v1.json` names `tests/unit/applications/`, which is wrong (correction request to the ledger writer). Not re-run for this plan.

## 2. Scope and write set

Frozen write set:

```text
tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py
tests/integration/rag/document_loaders/parsers/test_image_smart_document_handler.py
```

Plus the ticket file. Pass an explicit test `tenant_id` to the loader calls; align the image parser test with the current handler contract without weakening its assertions about parser identity. If a red turns out to be a product defect, stop: new plan, new digest.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first at base and verification after the change (same command): `uv run pytest tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py tests/integration/rag/document_loaders/parsers/test_image_smart_document_handler.py -q`; record the three failing ids and messages. Expected failure type per node (read from source, not run): the two `test_fixture_dataset_ingestion.py` nodes (`test_docx_ingestion`, `test_txt_ingestion`) fail with `TypeError` (missing `tenant_id`); `test_html_ingestion` and `test_xlsx_ingestion` make the same call and fail the same way only when their optional extras are installed, else skip; `test_image_handler_builds_parser` fails with `RuntimeError`, not `TypeError` (`ImageSmartDocumentHandler.build_parsers` is unsupported), so its parser identity assertion moves to `ImageSmartParser.parser_id()`. Any other failure type stops the ticket. A missing optional dependency or environment error is reported, not skipped.
2. `uv run python -m scripts.governance.igx_gov ticket`

No product path changes.

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-C.md` and no AI-tool attribution.
