# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Document parser integration contract (Phase M.7)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class ParsedDocumentFragment(BaseModel):
    """Normalized output from a document parser backend before RAG mapping."""

    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    native_handle: Any | None = None


@runtime_checkable
class DocumentParser(Protocol):
    """
      Backend-agnostic document parsing facade.

    Implementations live in ``integrations/providers/document_parser/<slug>/``.
    RAG ``document_loaders`` map fragments to LangChain ``Document`` objects.
    """

    def parser_id(self) -> str:
        """Stable id, e.g. ``docling``, ``pymupdf``."""

    def is_available(self) -> bool:
        """True when dependencies and configuration allow parsing."""

    def parse_file(self, source: str) -> Sequence[ParsedDocumentFragment]:
        """Parse a local file path into one or more text fragments."""


@runtime_checkable
class MediaDownloader(Protocol):
    """Backend-agnostic download of remote media to a local directory."""

    def download_audio(self, url: str, out_dir: str | Path, *, audio_format: str) -> Path:
        """Download the audio track of ``url`` and return the local file path."""

    def download_video(self, url: str, out_dir: str | Path) -> Path:
        """Download the video at ``url`` and return the local file path."""


@runtime_checkable
class MediaTranscriber(Protocol):
    """Backend-agnostic speech transcription of local media files."""

    def translate_audio(self, audio_path: str, *, model: str, language: str) -> dict[str, Any]:
        """Translate the speech in ``audio_path`` and return the backend transcription."""

    def transcribe_to_vtt(
        self,
        input_media_path: Path,
        output_vtt_path: Path,
        *,
        model: str,
        language: str,
    ) -> Path:
        """Write a WebVTT transcript of ``input_media_path`` and return its path."""
