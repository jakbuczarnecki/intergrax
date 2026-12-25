# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Resolution of the default document parser settings and local converter.

The provider is imported inside each function: these are read while RAG modules
load, where bootstrapping the whole integration catalog would be too heavy.
"""

from __future__ import annotations

from intergrax.integrations.contracts.document_parser_settings import DocumentParserSettings


def resolve_document_parser_settings() -> DocumentParserSettings:
    """Read the default document parser settings from the environment."""
    from intergrax.integrations.providers.document_parser.docling.config import DoclingIntegrationConfig

    return DoclingIntegrationConfig.from_env()


def open_default_local_document_converter() -> object:
    """Open the default provider's local converter; its type is provider-native."""
    from intergrax.integrations.providers.document_parser.docling.config import DoclingIntegrationConfig
    from intergrax.integrations.providers.document_parser.docling.opens import open_docling_local_converter

    return open_docling_local_converter(DoclingIntegrationConfig.from_env())
