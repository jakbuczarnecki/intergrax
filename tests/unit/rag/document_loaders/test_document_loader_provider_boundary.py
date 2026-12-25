# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""RAG document loaders reach document parser providers only through the integration layer."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest
from intergrax.integrations.contracts.document_parser_settings import DocumentParserMode
from intergrax.rag.document_loaders.config.document_loader_config import DocumentLoaderConfig

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_LOADERS_ROOT = _REPO_ROOT / "intergrax" / "rag" / "document_loaders"
_PROVIDERS = "intergrax.integrations.providers"


def _imported_modules(source: str, package: str) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
    return modules


def _provider_imports(source: str, package: str) -> set[str]:
    return {
        name for name in _imported_modules(source, package) if name == _PROVIDERS or name.startswith(f"{_PROVIDERS}.")
    }


def test_document_loaders_import_no_integration_provider() -> None:
    scanned = sorted(_LOADERS_ROOT.rglob("*.py"))
    assert {"config", "handlers", "parsers"} <= {path.parent.name for path in scanned}
    offenders = {}
    for path in scanned:
        package = ".".join(path.parent.relative_to(_REPO_ROOT).parts)
        found = _provider_imports(path.read_text(encoding="utf-8-sig"), package)
        if found:
            offenders[path.relative_to(_REPO_ROOT).as_posix()] = sorted(found)
    assert offenders == {}


@pytest.mark.parametrize(
    "seeded",
    [
        f"from {_PROVIDERS}.document_parser.docling.config import DoclingIntegrationConfig",
        f"import {_PROVIDERS}.document_parser.docling.opens",
        "from intergrax.integrations import providers",
        "from ....integrations.providers.document_parser import docling",
        f"def load():\n    from {_PROVIDERS}.document_parser.docling import config",
    ],
)
def test_import_scan_detects_seeded_provider_import(seeded: str) -> None:
    assert _provider_imports(seeded, "intergrax.rag.document_loaders.config")


def test_loader_config_takes_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_DOCLING_MODE", " Server ")
    monkeypatch.setenv("INTERGRAX_DOCLING_SERVER_URL", "http://docling.example.test")
    monkeypatch.setenv("INTERGRAX_DOCLING_TIMEOUT", "7")

    config = DocumentLoaderConfig()

    assert config.docling_mode is DocumentParserMode.SERVER
    assert config.docling_simple_pdf_mode is True
    assert config.docling_server_url == "http://docling.example.test"
    assert config.docling_server_timeout_seconds == 7


def test_loader_config_rejects_invalid_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_DOCLING_MODE", "remote")

    with pytest.raises(RuntimeError, match="Allowed: none, local, server"):
        DocumentLoaderConfig()
