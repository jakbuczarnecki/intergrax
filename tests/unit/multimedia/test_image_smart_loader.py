from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from intergrax.llm_adapters.contracts.image_captioning import ImageCaption
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.providers import ollama_vision
from intergrax.llm_adapters.providers.native_ollama_adapter import NativeOllamaAdapter
from intergrax.llm_adapters.providers.ollama_adapter import LangChainOllamaAdapter
from intergrax.multimedia import image_smart_loader
from intergrax.multimedia.image_smart_loader import ImageSmartLoader


@pytest.fixture
def image_fixture(monkeypatch):
    image = SimpleNamespace(
        size=(100, 50),
        info={"dpi": (72, 72)},
        format="PNG",
        _getexif=lambda: {},
    )
    monkeypatch.setattr(image_smart_loader.Image, "open", lambda _: image)
    monkeypatch.setattr(image_smart_loader, "pytesseract", None)
    return image


def _ollama_adapter(model: str | None = None) -> LangChainOllamaAdapter:
    adapter = object.__new__(LangChainOllamaAdapter)
    adapter.provider = LLMProvider.OLLAMA
    adapter.model = model
    adapter.defaults = {"model": model} if model is not None else {}
    adapter.chat = SimpleNamespace()
    return adapter


def _load_caption(monkeypatch, tmp_path, adapter, image_fixture):
    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"not-read")
    caption_call = Mock(return_value="caption")
    monkeypatch.setattr(ollama_vision, "chat_with_image", caption_call)

    document = ImageSmartLoader(
        str(image_path),
        text_mode="caption",
        caption_llm=adapter,
        tenant_id="tenant-test",
    ).load()[0]
    return document, caption_call


def test_ollama_explicit_model_is_used_for_runtime_and_metadata(monkeypatch, tmp_path, image_fixture):
    document, caption_call = _load_caption(
        monkeypatch,
        tmp_path,
        _ollama_adapter("vision-custom:7b"),
        image_fixture,
    )

    assert caption_call.call_args.kwargs["model"] == "vision-custom:7b"
    assert document.metadata["caption_model_inferred"] == "vision-custom:7b"


def test_native_ollama_provider_uses_public_model_for_vision_bridge(monkeypatch, tmp_path, image_fixture):
    adapter = object.__new__(NativeOllamaAdapter)
    adapter.provider = LLMProvider.OLLAMA
    adapter.model = "native-vision:7b"
    adapter.defaults = {}
    adapter.chat = SimpleNamespace()

    document, caption_call = _load_caption(
        monkeypatch,
        tmp_path,
        adapter,
        image_fixture,
    )

    assert caption_call.call_args.kwargs["model"] == "native-vision:7b"
    assert document.metadata["caption_model_inferred"] == "native-vision:7b"


def test_ollama_missing_model_uses_vision_fallback_for_runtime_and_metadata(monkeypatch, tmp_path, image_fixture):
    document, caption_call = _load_caption(
        monkeypatch,
        tmp_path,
        _ollama_adapter(),
        image_fixture,
    )

    assert caption_call.call_args.kwargs["model"] == "llava-llama3:latest"
    assert document.metadata["caption_model_inferred"] == "llava-llama3:latest"


def test_non_ollama_caption_adapter_has_no_ollama_provenance(monkeypatch, tmp_path, image_fixture):
    adapter = SimpleNamespace(describe_image=Mock(return_value=ImageCaption("native caption")))

    document, caption_call = _load_caption(monkeypatch, tmp_path, adapter, image_fixture)

    assert adapter.describe_image.called
    assert not caption_call.called
    assert document.metadata["caption_model_inferred"] is None


def test_ocr_only_has_no_caption_model_provenance(monkeypatch, tmp_path, image_fixture):
    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"not-read")

    document = ImageSmartLoader(
        str(image_path),
        text_mode="ocr",
        tenant_id="tenant-test",
    ).load()[0]

    assert document.metadata["caption_model_inferred"] is None


def test_wrapped_ollama_adapter_keeps_captioning(monkeypatch, tmp_path, image_fixture):
    wrapper = SimpleNamespace(wrapped_adapter=_ollama_adapter("wrapped-vision:7b"))

    document, caption_call = _load_caption(monkeypatch, tmp_path, wrapper, image_fixture)

    assert caption_call.call_args.kwargs["model"] == "wrapped-vision:7b"
    assert document.metadata["caption_model_inferred"] == "wrapped-vision:7b"


def test_adapter_without_the_captioning_contract_is_refused(monkeypatch, tmp_path, image_fixture):
    adapter = SimpleNamespace(provider=LLMProvider.OLLAMA, model="duck:7b")

    with pytest.raises(ValueError, match="ImageCaptioningAdapter"):
        _load_caption(monkeypatch, tmp_path, adapter, image_fixture)
