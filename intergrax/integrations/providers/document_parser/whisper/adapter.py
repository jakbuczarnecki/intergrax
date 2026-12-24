# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from intergrax.integrations.contracts.document_parser import ParsedDocumentFragment
from intergrax.integrations.providers.document_parser.whisper.config import WhisperIntegrationConfig
from intergrax.integrations.providers.document_parser.whisper.opens import (
    parse_whisper_audio,
    transcribe_audio_file,
    transcribe_media_to_vtt,
)


class _WhisperDocumentParser:
    def __init__(self, config: WhisperIntegrationConfig) -> None:
        self._config = config

    def parser_id(self) -> str:
        return "whisper"

    def is_available(self) -> bool:
        from intergrax.integrations.providers.document_parser.whisper.opens import whisper_is_available

        return whisper_is_available()

    def parse_file(self, source: str) -> Sequence[ParsedDocumentFragment]:
        return parse_whisper_audio(self._config, source)

    def translate_audio(self, audio_path: str, *, model: str, language: str) -> dict[str, Any]:
        config = WhisperIntegrationConfig(model=model, language=language, translate=True)
        return transcribe_audio_file(config, audio_path)

    def transcribe_to_vtt(
        self,
        input_media_path: Path,
        output_vtt_path: Path,
        *,
        model: str,
        language: str,
    ) -> Path:
        config = WhisperIntegrationConfig(model=model, language=language, translate=False)
        return transcribe_media_to_vtt(config, input_media_path, output_vtt_path)
