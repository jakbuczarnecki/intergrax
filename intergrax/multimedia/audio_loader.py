# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Backward-compatible shims — providers are resolved through the integration catalog."""

from __future__ import annotations

from pathlib import Path

from intergrax.globals.settings import GLOBAL_SETTINGS
from intergrax.integrations.registry.media_resolution import (
    resolve_media_downloader,
    resolve_media_transcriber,
)


def yt_download_audio(youtube_url: str, out_dir: str | Path, audio_format: str = "mp3") -> Path:
    return resolve_media_downloader().download_audio(youtube_url, out_dir, audio_format=audio_format)


def translate_audio(
    audio_path: str,
    model: str = "medium",
    language: str = GLOBAL_SETTINGS.default_language,
):
    return resolve_media_transcriber().translate_audio(audio_path, model=model, language=language)
