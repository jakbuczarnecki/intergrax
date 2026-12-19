# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Ollama vision chat call for image captioning (A4-018, FRZ-CTR-02, FRZ-CTR-06).

The Ollama SDK is imported here, inside the provider package, and only when the call is made; modules
outside the provider package reach it through the ``ImageCaptioningAdapter`` contract.
"""

from __future__ import annotations

from collections.abc import Mapping

from intergrax.llm_adapters.contracts.image_captioning import ImageCaption

_DEFAULT_VISION_MODEL = "llava-llama3:latest"
_CAPTION_PROMPT = "Describe the image in detail."


def describe_with_ollama(*, image_path: str, model: str | None) -> ImageCaption:
    """Caption ``image_path`` with ``model``, or the default vision model when none is configured."""
    resolved = (model or "").strip() or _DEFAULT_VISION_MODEL
    return ImageCaption(
        text=chat_with_image(prompt=_CAPTION_PROMPT, image_path=image_path, model=resolved),
        model=resolved,
    )


def chat_with_image(*, prompt: str, image_path: str, model: str) -> str:
    """Send one user message with one image to the local Ollama server and return the reply text."""
    try:
        import ollama
    except ModuleNotFoundError as exc:
        if exc.name != "ollama":
            raise
        from intergrax.llm_adapters.llm_provider_registry import LLMAdapterDependencyError

        raise LLMAdapterDependencyError(
            "Ollama image captioning requires dependency 'ollama'. "
            "Install it with 'Intergrax-ai[llm-ollama]' before using the Ollama vision bridge."
        ) from exc

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_path],
            }
        ],
    )
    message = response["message"]
    content = message["content"] if isinstance(message, Mapping) else message.content
    return str(content or "")


__all__ = ["chat_with_image", "describe_with_ollama"]
