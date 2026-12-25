# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Deprecated — resolve a document parser through the integration layer instead."""

from __future__ import annotations

from intergrax.integrations.registry.document_parser_settings_resolution import (
    open_default_local_document_converter,
)


def create_docling_converter():
    """Backward-compatible shim for legacy imports."""
    return open_default_local_document_converter()
