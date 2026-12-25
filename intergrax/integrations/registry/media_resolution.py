# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog resolution of the media download and media transcription capabilities."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.document_parser import MediaDownloader, MediaTranscriber
from intergrax.integrations.core.slug import SlugInput
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.factory import resolve

_DEFAULT_MEDIA_DOWNLOADER_SLUG = "yt_dlp"
_DEFAULT_MEDIA_TRANSCRIBER_SLUG = "whisper"


def resolve_media_downloader(slug: SlugInput | None = None) -> MediaDownloader:
    """Resolve the catalog media download provider."""
    register_default_integrations()
    value = resolve(IntegrationCategory.DOCUMENT_PARSER, slug=slug or _DEFAULT_MEDIA_DOWNLOADER_SLUG)
    if not isinstance(value, MediaDownloader):
        raise TypeError(f"Integration resolved to {type(value).__name__}, expected MediaDownloader.")
    return value


def resolve_media_transcriber(slug: SlugInput | None = None) -> MediaTranscriber:
    """Resolve the catalog media transcription provider."""
    register_default_integrations()
    value = resolve(IntegrationCategory.DOCUMENT_PARSER, slug=slug or _DEFAULT_MEDIA_TRANSCRIBER_SLUG)
    if not isinstance(value, MediaTranscriber):
        raise TypeError(f"Integration resolved to {type(value).__name__}, expected MediaTranscriber.")
    return value
