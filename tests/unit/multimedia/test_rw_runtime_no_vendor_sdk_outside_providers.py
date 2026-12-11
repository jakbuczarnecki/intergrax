# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-D NT-RW-RUN-07 (NT-ROW-005 A4-018, NT-ROW-037 FRZ-CTR-02, NT-ROW-039 FRZ-CTR-06; alias NT-CTR-02-1,
NT-CFG-06-1): no vendor LLM SDK import outside the provider
packages.

Before the change the Tier-0 image loader imported the Ollama SDK (and IPython) at module level and the Tier-2
model-routing qualifier imported ``ollama.ResponseError`` to classify failures. The vision call now lives in the
provider package and the qualifier classifies the typed provider errors. A meta-path finder that refuses the
SDK proves that the non-provider modules no longer need it.
"""

from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.util
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from intergrax.llm_adapters.contracts.image_captioning import ImageCaption

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
# Sanctioned provider boundaries: the LLM provider package and the Cohere rerank integration provider.
_PROVIDER_PACKAGES = (
    _REPO / "intergrax" / "llm_adapters" / "providers",
    _REPO / "intergrax" / "integrations" / "providers" / "rerank_provider" / "cohere_rerank",
)
_BANNED_SDKS = ("ollama", "anthropic", "google.genai", "mistralai", "cohere")
_SDK = "ollama"
_REFUSED_SDKS = ("ollama", "anthropic", "google.genai", "mistralai", "cohere")


def _imports_of(path: Path) -> set[str]:
    """Dotted module names imported anywhere in ``path`` (any nesting level, including try blocks)."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _banned_imports_of(path: Path) -> set[str]:
    imported = _imports_of(path)
    return {sdk for sdk in _BANNED_SDKS if any(name == sdk or name.startswith(f"{sdk}.") for name in imported)}


_SCAN_TREES = ("intergrax", "agents", "applications")


def _is_generated_copy(relative: Path) -> bool:
    """Gitignored build-context copies (``docker/runtime-context``) are never product source."""
    parts = relative.parts
    return any(parts[i : i + 2] == ("docker", "runtime-context") for i in range(len(parts) - 1))


def _tracked_python_files(repo: Path) -> list[Path] | None:
    """Git-tracked ``*.py`` files under the scanned trees, or ``None`` when git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", *(f"{tree}/*.py" for tree in _SCAN_TREES)],
            cwd=repo,
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = [n for n in result.stdout.decode("utf-8").split("\0") if n]
    return sorted(repo / n for n in names if (repo / n).is_file())


def _scan_candidates(repo: Path) -> list[Path]:
    tracked = _tracked_python_files(repo)
    if tracked is not None:
        return tracked
    return [
        path
        for tree in _SCAN_TREES
        for path in sorted((repo / tree).rglob("*.py"))
        if not _is_generated_copy(path.relative_to(repo))
    ]


def _scanned_files() -> list[Path]:
    return [
        path for path in _scan_candidates(_REPO) if not any(package in path.parents for package in _PROVIDER_PACKAGES)
    ]


def test_no_module_outside_the_provider_packages_imports_a_vendor_llm_sdk() -> None:
    offenders = {
        path.relative_to(_REPO).as_posix(): sorted(found)
        for path in _scanned_files()
        if (found := _banned_imports_of(path))
    }
    assert offenders == {}


@pytest.mark.parametrize(
    "source",
    [
        "import ollama",
        "from anthropic import Anthropic",
        "from google import genai",
        "def f():\n    from google.genai import types",
        "try:\n    import mistralai.client\nexcept ImportError:\n    pass",
        "import cohere as co",
    ],
)
def test_the_scan_reports_a_seeded_violation(tmp_path: Path, source: str) -> None:
    seeded = tmp_path / "seeded.py"
    seeded.write_text(source, encoding="utf-8")

    assert _banned_imports_of(seeded)


def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_the_scan_covers_tracked_files_only_and_skips_ignored_copies(tmp_path: Path) -> None:
    _run_git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("**/docker/runtime-context/\n", encoding="utf-8")
    tracked = tmp_path / "intergrax" / "tracked_violation.py"
    ignored = tmp_path / "applications" / "demo" / "docker" / "runtime-context" / "copy.py"
    untracked = tmp_path / "agents" / "untracked_violation.py"
    for path in (tracked, ignored, untracked):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import ollama\n", encoding="utf-8")
    _run_git(tmp_path, "add", ".gitignore", "intergrax/tracked_violation.py")

    scanned = {p.relative_to(tmp_path).as_posix() for p in _scan_candidates(tmp_path)}

    assert scanned == {"intergrax/tracked_violation.py"}
    assert _banned_imports_of(tracked) == {"ollama"}


def test_the_fallback_scan_excludes_ignored_runtime_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "_tracked_python_files", lambda repo: None)
    kept = tmp_path / "intergrax" / "kept.py"
    skipped = tmp_path / "applications" / "demo" / "docker" / "runtime-context" / "copy.py"
    for path in (kept, skipped):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import ollama\n", encoding="utf-8")

    scanned = {p.relative_to(tmp_path).as_posix() for p in _scan_candidates(tmp_path)}

    assert scanned == {"intergrax/kept.py"}


def test_the_image_loader_has_no_notebook_import() -> None:
    assert "IPython" not in _imports_of(_REPO / "intergrax" / "multimedia" / "image_smart_loader.py")


class _RefuseSdk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None) -> None:
        if any(fullname == sdk or fullname.startswith(f"{sdk}.") for sdk in _REFUSED_SDKS):
            raise ImportError(f"the {fullname} SDK is refused outside the provider package in this test")
        return None


@pytest.fixture
def sdk_refused(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in list(sys.modules):
        if any(name == sdk or name.startswith(f"{sdk}.") for sdk in _REFUSED_SDKS):
            monkeypatch.delitem(sys.modules, name)
    for name in ("model_routing_qualifier.qualification_types",):
        monkeypatch.delitem(sys.modules, name, raising=False)
    finder = _RefuseSdk()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def test_the_image_loader_and_the_qualifier_import_without_the_sdk(sdk_refused: None) -> None:
    image_smart_loader = importlib.import_module("intergrax.multimedia.image_smart_loader")
    assert callable(image_smart_loader.ImageSmartLoader)
    qualification_types = importlib.import_module("model_routing_qualifier.qualification_types")
    assert callable(qualification_types.classify_invocation_failure)


def test_image_captioning_with_an_injected_adapter_needs_no_sdk(
    sdk_refused: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from intergrax.multimedia import image_smart_loader
    from intergrax.multimedia.image_smart_loader import ImageSmartLoader

    image = SimpleNamespace(size=(100, 50), info={"dpi": (72, 72)}, format="PNG", _getexif=lambda: {})
    monkeypatch.setattr(image_smart_loader.Image, "open", lambda _: image)
    monkeypatch.setattr(image_smart_loader, "pytesseract", None)
    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"not-read")
    adapter = SimpleNamespace(describe_image=Mock(return_value=ImageCaption("a caption")))

    document = ImageSmartLoader(
        str(image_path), text_mode="caption", caption_llm=adapter, tenant_id="tenant-test"
    ).load()[0]

    assert adapter.describe_image.called
    assert "a caption" in document.content


def test_the_vision_call_lives_in_the_provider_package(monkeypatch: pytest.MonkeyPatch) -> None:
    assert importlib.util.find_spec("intergrax.llm_adapters.providers.ollama_vision") is not None
    calls: list[dict[str, Any]] = []

    fake_sdk = ModuleType(_SDK)

    def _chat(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return {"message": {"content": "described"}}

    fake_sdk.chat = _chat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _SDK, fake_sdk)
    from intergrax.llm_adapters.providers.ollama_vision import chat_with_image

    text = chat_with_image(prompt="Describe.", image_path="img.png", model="vision:7b")

    assert text == "described"
    assert calls == [
        {"model": "vision:7b", "messages": [{"role": "user", "content": "Describe.", "images": ["img.png"]}]}
    ]
