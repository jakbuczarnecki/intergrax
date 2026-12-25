# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Web search obtains its default providers through the integration catalog."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.websearch.service.websearch_executor import WebSearchExecutor

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_WEBSEARCH_ROOT = _REPO_ROOT / "intergrax" / "websearch"
_REEXPORT_ROOT = "intergrax.websearch.providers"
_FORBIDDEN_MODULES = (
    "intergrax.integrations.providers.search_provider",
    *(f"{_REEXPORT_ROOT}.{path.stem}" for path in sorted((_WEBSEARCH_ROOT / "providers").glob("*_provider.py"))),
)


def _concrete_provider_imports(source: str, module: str) -> list[tuple[int, str]]:
    """Return every import of a concrete search provider at any depth of ``source``."""
    package = module.split(".")[:-1]
    hits: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            origin = ".".join([*base, *([node.module] if node.module else [])])
            targets = [f"{origin}.{alias.name}" for alias in node.names]
        else:
            continue
        hits.extend(
            (node.lineno, target)
            for target in targets
            if any(target == name or target.startswith(f"{name}.") for name in _FORBIDDEN_MODULES)
        )
    return hits


def test_websearch_binds_no_concrete_search_provider() -> None:
    providers_root = _WEBSEARCH_ROOT / "providers"
    violations: list[str] = []
    for path in sorted(_WEBSEARCH_ROOT.rglob("*.py")):
        if providers_root in path.parents:
            continue
        relative = path.relative_to(_REPO_ROOT)
        module = ".".join(relative.with_suffix("").parts)
        source = path.read_text(encoding="utf-8-sig")
        violations.extend(
            f"{relative.as_posix()}:{line} {target}" for line, target in _concrete_provider_imports(source, module)
        )

    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    "statement",
    [
        "from intergrax.websearch.providers.bing_provider import BingWebProvider",
        "import intergrax.websearch.providers.google_cse_provider",
        "from intergrax.websearch.providers import reddit_search_provider",
        "from ..providers.google_places_provider import GooglePlacesProvider",
        "from intergrax.integrations.providers.search_provider.bing.web_client import BingWebProvider",
    ],
)
def test_import_scan_detects_seeded_provider_import(statement: str) -> None:
    source = f"def build():\n    if True:\n        {statement}\n"

    hits = _concrete_provider_imports(source, "intergrax.websearch.service.seeded")

    assert [line for line, _ in hits] == [3]


_PROVIDER_ENV = (
    "INTERGRAX_GOOGLE_CSE_API_KEY",
    "INTERGRAX_GOOGLE_CSE_CX",
    "GOOGLE_CSE_API_KEY",
    "GOOGLE_CSE_CX",
    "INTERGRAX_BING_API_KEY",
    "BING_SEARCH_V7_API_KEY",
)


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _configure_all(env: pytest.MonkeyPatch) -> None:
    env.setenv("GOOGLE_CSE_API_KEY", "test-key")
    env.setenv("GOOGLE_CSE_CX", "test-cx")
    env.setenv("BING_SEARCH_V7_API_KEY", "test-key")


def _provider_names(executor: WebSearchExecutor) -> list[str]:
    return [type(provider).__name__ for provider in executor.pipeline.providers]


def test_default_providers_keep_order_and_signature(provider_env: pytest.MonkeyPatch) -> None:
    _configure_all(provider_env)

    executor = WebSearchExecutor()

    assert _provider_names(executor) == ["GoogleCSEProvider", "BingWebProvider"]
    assert executor._provider_signature == "BingWebProvider+GoogleCSEProvider"


def test_default_providers_follow_enable_flags(provider_env: pytest.MonkeyPatch) -> None:
    _configure_all(provider_env)

    assert _provider_names(WebSearchExecutor(enable_google_cse=False)) == ["BingWebProvider"]
    assert _provider_names(WebSearchExecutor(enable_bing_web=False)) == ["GoogleCSEProvider"]


def test_unconfigured_provider_is_skipped(provider_env: pytest.MonkeyPatch) -> None:
    provider_env.setenv("BING_SEARCH_V7_API_KEY", "test-key")

    assert _provider_names(WebSearchExecutor()) == ["BingWebProvider"]


def test_no_configured_provider_is_refused(provider_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="no providers configured"):
        WebSearchExecutor()
