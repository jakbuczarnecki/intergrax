# © Artur Czarnecki. All rights reserved.

"""Image captioning contract for LLM adapters (A4-018, FRZ-CTR-02, FRZ-CTR-06)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ImageCaption:
    """Caption text and, when the adapter knows it, the model that produced it."""

    text: str
    model: str | None = None


@runtime_checkable
class ImageCaptioningAdapter(Protocol):
    """Optional capability: an adapter that can describe one local image."""

    def describe_image(self, image_path: str) -> ImageCaption: ...


@runtime_checkable
class WrappingAdapter(Protocol):
    """Adapter decorator that exposes the adapter it delegates to."""

    @property
    def wrapped_adapter(self) -> object: ...


def resolve_image_captioner(adapter: object) -> ImageCaptioningAdapter | None:
    """Return the captioning surface of ``adapter`` or of the adapter it wraps."""
    while adapter is not None:
        if isinstance(adapter, ImageCaptioningAdapter):
            return adapter
        adapter = adapter.wrapped_adapter if isinstance(adapter, WrappingAdapter) else None
    return None
