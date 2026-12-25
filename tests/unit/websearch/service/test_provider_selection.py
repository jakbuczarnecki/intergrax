# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Web search providers are selected explicitly and fail closed."""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

import pytest
from intergrax.integrations.registry import web_search_resolution
from intergrax.websearch.integration import langgraph_nodes
from intergrax.websearch.integration.langgraph_nodes import WebSearchNode
from intergrax.websearch.providers.base import WebSearchProvider
from intergrax.websearch.schemas.query_spec import QuerySpec
from intergrax.websearch.schemas.search_hit import SearchHit
from intergrax.websearch.service import websearch_executor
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
        "from intergrax.integrations.providers.search_provider.bing.web_client import BingWebProvider",
        "import intergrax.integrations.providers.search_provider.google_cse.web_client",
        "from intergrax.integrations.providers.search_provider import reddit",
        "from ...integrations.providers.search_provider.google_places.web_client import GooglePlacesProvider",
        "from intergrax.integrations.providers.search_provider.bing.web_client import BingWebProvider",
    ],
)
def test_import_scan_detects_seeded_provider_import(statement: str) -> None:
    source = f"def build():\n    if True:\n        {statement}\n"

    hits = _concrete_provider_imports(source, "intergrax.websearch.service.seeded")

    assert [line for line, _ in hits] == [3]


class _FirstProvider(WebSearchProvider):
    name = "first"

    def search(self, spec: QuerySpec) -> list[SearchHit]:
        return []


class _SecondProvider(_FirstProvider):
    name = "second"


class _FailingProvider(_FirstProvider):
    def search(self, spec: QuerySpec) -> list[SearchHit]:
        raise RuntimeError("provider failed")


@pytest.mark.parametrize("providers", [None, []])
def test_executor_without_selection_is_refused(providers: list[WebSearchProvider] | None) -> None:
    with pytest.raises(ValueError, match="no web search provider selection"):
        WebSearchExecutor(providers)


def test_node_without_executor_is_refused() -> None:
    with pytest.raises(TypeError, match="executor"):
        WebSearchNode()  # type: ignore[call-arg]


def test_node_module_has_no_default_node() -> None:
    names = vars(langgraph_nodes)

    assert not {"websearch_node", "websearch_node_async", "_DEFAULT_NODE"} & set(names)


def test_empty_slug_selection_is_refused() -> None:
    with pytest.raises(ValueError, match="No web search provider selection"):
        web_search_resolution.resolve_web_search_providers([])


def test_selected_provider_that_cannot_be_built_is_not_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(slug: str) -> WebSearchProvider:
        if slug == "broken":
            raise RuntimeError("cannot build broken")
        return _FirstProvider()

    monkeypatch.setattr(web_search_resolution, "resolve_web_search_provider", build)

    with pytest.raises(RuntimeError, match="cannot build broken"):
        web_search_resolution.resolve_web_search_providers(["first", "broken"])


def test_explicit_selection_is_used_in_the_given_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fakes: dict[str, type[WebSearchProvider]] = {"first": _FirstProvider, "second": _SecondProvider}
    monkeypatch.setattr(web_search_resolution, "resolve_web_search_provider", lambda slug: fakes[slug]())

    executor = WebSearchExecutor(web_search_resolution.resolve_web_search_providers(["second", "first"]))

    assert [provider.name for provider in executor.pipeline.providers] == ["second", "first"]


def test_failing_selected_provider_is_not_dropped_from_search() -> None:
    executor = WebSearchExecutor([_FirstProvider(), _FailingProvider()])

    with pytest.raises(RuntimeError, match="provider failed"):
        executor.pipeline.search_all(QuerySpec(query="q"))


_SELECTION_MODULES = (web_search_resolution, websearch_executor, langgraph_nodes)
_VENDOR_SLUGS = frozenset(
    path.parent.name
    for path in (_REPO_ROOT / "intergrax" / "integrations" / "providers" / "search_provider").glob("*/__init__.py")
)


def _selection_violations(source: str) -> list[str]:
    """Vendor slug constants, enable flags and exception-swallowing handlers in ``source``."""
    violations = [flag for flag in ("enable_google_cse", "enable_bing_web") if flag in source]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _VENDOR_SLUGS:
            violations.append(f"line {node.lineno}: vendor slug {node.value}")
        elif isinstance(node, ast.ExceptHandler):
            optional_import = isinstance(node.type, ast.Name) and node.type.id == "ImportError"
            raises = any(isinstance(child, ast.Raise) for child in ast.walk(node))
            if not optional_import and not raises:
                violations.append(f"line {node.lineno}: swallowing handler")
    return violations


@pytest.mark.parametrize("module", _SELECTION_MODULES, ids=lambda module: module.__name__)
def test_selection_modules_choose_no_vendor_and_swallow_nothing(module: ModuleType) -> None:
    source = Path(module.__file__ or "").read_text(encoding="utf-8-sig")

    assert _selection_violations(source) == []


@pytest.mark.parametrize(
    "source",
    [
        'SLUG = "bing"\n',
        "def f(enable_bing_web=True):\n    pass\n",
        "try:\n    f()\nexcept Exception:\n    pass\n",
        "try:\n    f()\nexcept:\n    pass\n",
    ],
)
def test_selection_guard_detects_seeded_violation(source: str) -> None:
    assert _selection_violations(source)


@pytest.mark.parametrize(
    ("slug", "environment"),
    [
        ("bing", {"INTERGRAX_BING_API_KEY": "k", "INTERGRAX_BING_TIMEOUT_SECONDS": "7"}),
        (
            "google_cse",
            {
                "INTERGRAX_GOOGLE_CSE_API_KEY": "k",
                "INTERGRAX_GOOGLE_CSE_CX": "c",
                "INTERGRAX_GOOGLE_CSE_TIMEOUT_SECONDS": "7",
            },
        ),
    ],
)
def test_catalog_selection_reads_the_intergrax_environment(
    monkeypatch: pytest.MonkeyPatch, slug: str, environment: dict[str, str]
) -> None:
    for legacy in ("BING_SEARCH_V7_API_KEY", "GOOGLE_CSE_API_KEY", "GOOGLE_CSE_CX"):
        monkeypatch.delenv(legacy, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    provider = web_search_resolution.resolve_web_search_provider(slug)

    assert provider.api_key == "k"
    assert provider.timeout == 7
