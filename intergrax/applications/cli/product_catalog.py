# © Artur Czarnecki. All rights reserved.

"""Load the product catalog that the repository under ``--root`` declares."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from intergrax.applications._shared.import_allowlist import (
    ImportPathNotAllowedError,
    ImportPrefixAllowlist,
    require_import_allowed,
)
from intergrax.applications._shared.product_manifest_registry import iter_product_manifests

PRODUCT_CATALOG_FILENAME = "intergrax_product_catalog.json"
_MODULE_KEY = "registration_module"


class ProductCatalogNotRegisteredError(ValueError):
    """No product manifest is registered for the requested repository."""


def register_product_catalog(repo_root: Path) -> None:
    """Import the declared registration module; fail when no manifest gets registered."""
    for path in (repo_root, repo_root / "applications", repo_root / "agents"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)

    declaration = repo_root / PRODUCT_CATALOG_FILENAME
    if declaration.is_file():
        module = _declared_module(declaration)
        try:
            require_import_allowed(
                module,
                _repository_application_modules(repo_root),
                fail_closed=True,
                purpose="product catalog",
            )
        except ImportPathNotAllowedError as exc:
            raise ProductCatalogNotRegisteredError(f"no product catalog is registered: {exc}") from exc
        importlib.import_module(module)

    if next(iter_product_manifests(), None) is None:
        raise ProductCatalogNotRegisteredError(
            f"no product catalog is registered: {declaration} must name a "
            f'"{_MODULE_KEY}" that registers product manifests'
        )


def _repository_application_modules(repo_root: Path) -> ImportPrefixAllowlist:
    """The declaration may only name a module of the repository's own application directory."""
    names = {
        child.stem
        for child in (repo_root / "applications").glob("*")
        if child.suffix == ".py" or (child / "__init__.py").is_file()
    }
    return ImportPrefixAllowlist(tuple(sorted(name for name in names if name.isidentifier() and name != "__init__")))


def _declared_module(declaration: Path) -> str:
    try:
        payload = json.loads(declaration.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProductCatalogNotRegisteredError(
            f"no product catalog is registered: {declaration} is not valid JSON"
        ) from exc
    module = payload.get(_MODULE_KEY) if isinstance(payload, dict) else None
    if not isinstance(module, str) or not module:
        raise ProductCatalogNotRegisteredError(
            f'no product catalog is registered: {declaration} has no "{_MODULE_KEY}"'
        )
    return module
