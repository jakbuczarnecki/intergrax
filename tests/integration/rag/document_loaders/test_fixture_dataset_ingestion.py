# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from pathlib import Path

import pytest
from intergrax.rag.document_loaders.bootstrap.default_loader import create_default_documents_loader

pytestmark = pytest.mark.integration


def test_docx_ingestion():

    pytest.importorskip(
        "langchain_community",
        reason="requires the 'rag-langchain-loaders' extra (langchain-community)",
    )

    DATASET = Path("tests/fixtures/documents/docx")

    loader = create_default_documents_loader()

    docs = loader.load_documents(str(DATASET), tenant_id="tenant.test")

    assert docs is not None
    assert len(docs) > 0

    for doc in docs:
        assert doc.content
        assert doc.provenance.source_id
        assert doc.provenance.source_uri


def test_html_ingestion():
    pytest.importorskip("unstructured", reason="requires the 'rag-langchain-loaders' extra (unstructured)")

    DATASET = Path("tests/fixtures/documents/html")

    loader = create_default_documents_loader()

    docs = loader.load_documents(str(DATASET), tenant_id="tenant.test")

    assert docs
    assert len(docs) > 0

    for doc in docs:
        assert doc.content
        assert doc.provenance.source_id
        assert doc.provenance.source_uri


def test_xlsx_ingestion():
    pytest.importorskip("pandas", reason="requires the 'parsing-office' extra (pandas)")

    DATASET = Path("tests/fixtures/documents/xlsx")

    loader = create_default_documents_loader()

    docs = loader.load_documents(str(DATASET), tenant_id="tenant.test")

    assert docs
    assert len(docs) > 0

    for doc in docs:
        assert doc.content
        assert doc.provenance.source_id
        assert doc.provenance.source_uri


def test_txt_ingestion():

    DATASET = Path("tests/fixtures/documents/txt")

    loader = create_default_documents_loader()

    docs = loader.load_documents(str(DATASET), tenant_id="tenant.test")

    assert docs
    assert len(docs) > 0

    for doc in docs:
        assert doc.content
        assert doc.provenance.source_id
        assert doc.provenance.source_uri
