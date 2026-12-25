# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from intergrax.integrations.contracts.document_parser_settings import DocumentParserMode
from intergrax.rag.document_loaders.config.document_loader_config import GLOBAL_DOCUMENT_LOADER_CONFIG
from intergrax.rag.document_loaders.contracts.base_document_parser import (
    BaseDocumentParser,
)
from intergrax.rag.document_loaders.parsers.doc_smart_parser import EXTRACTION_STRATEGY, DocSmartParser
from intergrax.rag.document_loaders.parsers.docling_local_parser import DoclingLocalParser
from intergrax.rag.document_loaders.parsers.docling_server_parser import DoclingServerParser
from intergrax.rag.document_loaders.pipeline.document_handler_loading import PipelineDocumentHandler


class DocSmartDocumentHandler(PipelineDocumentHandler):
    def __init__(self, extraction_strategy: EXTRACTION_STRATEGY = "auto") -> None:
        self._extraction_strategy = extraction_strategy

    def supports(self, source: str) -> bool:
        s = source.lower()
        return s.endswith(".docx") or s.endswith(".doc")

    def confidence(self, source: str) -> float:
        return GLOBAL_DOCUMENT_LOADER_CONFIG.default_builtin_handler_confidence

    def build_parsers(self) -> list[BaseDocumentParser]:
        parsers: list[BaseDocumentParser] = []

        mode = GLOBAL_DOCUMENT_LOADER_CONFIG.docling_mode

        if mode is DocumentParserMode.LOCAL:
            parsers.append(DoclingLocalParser())

        elif mode is DocumentParserMode.SERVER:
            parsers.append(DoclingServerParser())

        parsers.append(DocSmartParser(strategy=self._extraction_strategy))

        return parsers
