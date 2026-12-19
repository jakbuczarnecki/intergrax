# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""ECS-S3-02: vendor SDK ban gate covers five SDKs; image captioning is provider-neutral."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "scripts" / "maintenance" / "check_integration_vendor_imports.py"

SEEDS = {
    "ollama": "import ollama\n",
    "anthropic": "from anthropic import Anthropic\n",
    "google.genai": "from google import genai\n",
    "mistralai": "from mistralai import Mistral\n",
    "cohere": "import cohere\n",
}


def _checker():
    spec = importlib.util.spec_from_file_location("_ecs_s3_02_gate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gate_exits_zero_on_product() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_integration_vendor_imports.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_gate_declares_all_five_sdks() -> None:
    assert set(_checker().LLM_VENDOR_SDKS) == set(SEEDS)


@pytest.mark.parametrize("sdk", sorted(SEEDS))
def test_seeded_import_outside_sanctioned_provider_is_rejected(
    sdk: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checker = _checker()
    seeded = tmp_path / "intergrax" / "knowledge" / "seeded.py"
    seeded.parent.mkdir(parents=True)
    seeded.write_text(SEEDS[sdk], encoding="utf-8")
    violations = checker.scan_llm_sdk_boundary(tmp_path)
    assert any("seeded.py" in v and f"vendor {sdk}" in v for v in violations)

    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "INTERGRAX", tmp_path / "intergrax")
    assert checker.main() != 0


@pytest.mark.parametrize("sdk", sorted(SEEDS))
def test_seeded_import_inside_sanctioned_provider_is_accepted(sdk: str, tmp_path: Path) -> None:
    checker = _checker()
    allowed = tmp_path / "intergrax" / "llm_adapters" / "providers" / "seeded_adapter.py"
    allowed.parent.mkdir(parents=True)
    allowed.write_text(SEEDS[sdk], encoding="utf-8")
    assert checker.scan_llm_sdk_boundary(tmp_path) == []


def test_agents_and_applications_tiers_are_scanned(tmp_path: Path) -> None:
    checker = _checker()
    for tier in ("agents", "applications"):
        f = tmp_path / tier / "x" / "m.py"
        f.parent.mkdir(parents=True)
        f.write_text("import anthropic\n", encoding="utf-8")
    assert len(checker.scan_llm_sdk_boundary(tmp_path)) == 2


# ---- image loader captioning path -------------------------------------------------

LOADER = REPO / "intergrax" / "multimedia" / "image_smart_loader.py"
FORBIDDEN_TOKENS = ("ollama", "LLMProvider", "chat_with_image", "NativeOllama", "provider")


def test_image_loader_has_no_provider_specific_branch() -> None:
    tree = ast.parse(LOADER.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend(a.name for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
    blob = " ".join(names).lower()
    for token in FORBIDDEN_TOKENS:
        assert token.lower() not in blob, token


def test_captioning_goes_through_neutral_adapter_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from intergrax.llm_adapters.contracts.image_captioning import ImageCaption
    from intergrax.multimedia import image_smart_loader

    image = SimpleNamespace(size=(10, 10), info={}, format="PNG", _getexif=lambda: {})
    monkeypatch.setattr(image_smart_loader.Image, "open", lambda _: image)
    monkeypatch.setattr(image_smart_loader, "pytesseract", None)

    class VendorNeutralAdapter:
        def describe_image(self, image_path: str) -> ImageCaption:
            return ImageCaption(text="a cat", model="any-model")

    path = tmp_path / "a.png"
    path.write_bytes(b"x")
    doc = image_smart_loader.ImageSmartLoader(
        str(path), text_mode="caption", caption_llm=VendorNeutralAdapter(), tenant_id="t"
    ).load()[0]
    assert "a cat" in doc.model_dump_json()


# ---- fail-closed on unparseable sources --------------------------------------------


def _seed_unreadable(tmp_path: Path, kind: str) -> Path:
    seeded = tmp_path / "intergrax" / "knowledge" / "broken.py"
    seeded.parent.mkdir(parents=True)
    if kind == "syntax":
        seeded.write_text("def broken(:\n    import ollama\n", encoding="utf-8")
    else:
        seeded.write_bytes(b"import os\n# \xff\xfe\x80 not utf-8\n")
    return seeded


@pytest.mark.parametrize(("kind", "error_class"), [("syntax", "SyntaxError"), ("bytes", "UnicodeDecodeError")])
def test_unparseable_source_fails_the_gate_and_names_the_file(
    kind: str,
    error_class: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = _checker()
    _seed_unreadable(tmp_path, kind)
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "INTERGRAX", tmp_path / "intergrax")
    assert checker.main() != 0
    out = capsys.readouterr().out
    assert "broken.py" in out
    assert error_class in out


@pytest.mark.parametrize("kind", ["syntax", "bytes"])
def test_each_collector_reports_unparseable_source(kind: str, tmp_path: Path) -> None:
    checker = _checker()
    seeded = _seed_unreadable(tmp_path, kind)
    violations = checker.scan_llm_sdk_boundary(tmp_path)
    assert any("broken.py" in v for v in violations)
    with pytest.raises(checker.UnparseableSource):
        checker._collect_imports(seeded)
    with pytest.raises(checker.UnparseableSource):
        checker._collect_sdk_imports(seeded)
