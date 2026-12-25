# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Whisper document parser integration (INTEGRATIONS-2D · INTEGRATIONS-2E runtime cutover)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_parser import DocumentParser, MediaTranscriber
from intergrax.runtime.integrations.categories._base import CategoryIntegrationConfig
from intergrax.runtime.integrations.categories.ai import DocumentParserIntegrationContract
from pydantic import PrivateAttr

WHISPER_DOCUMENT_PARSER_PROVIDER_ID = "whisper"


class WhisperDocumentParserIntegrationConfig(CategoryIntegrationConfig):
    """Typed config for Whisper document parser integration."""

    pass


WhisperDocumentParserClient = DocumentParser


class WhisperDocumentParserIntegration(DocumentParserIntegrationContract):
    """
    Single public Whisper document parser entrypoint.

    Legacy catalog factory (create_whisper_document_parser) owns catalog behavior; legacy factories use from_client().
    """

    config: WhisperDocumentParserIntegrationConfig = WhisperDocumentParserIntegrationConfig()
    _client: WhisperDocumentParserClient | None = PrivateAttr(default=None)

    def is_available(self):
        return self._require_client().is_available()

    def parse_file(self, source):
        return self._require_client().parse_file(source)

    def parser_id(self):
        return self._require_client().parser_id()

    def translate_audio(self, audio_path: str, *, model: str, language: str) -> dict[str, Any]:
        return self._require_transcriber().translate_audio(audio_path, model=model, language=language)

    def transcribe_to_vtt(
        self,
        input_media_path: Path,
        output_vtt_path: Path,
        *,
        model: str,
        language: str,
    ) -> Path:
        return self._require_transcriber().transcribe_to_vtt(
            input_media_path, output_vtt_path, model=model, language=language
        )

    def _require_transcriber(self) -> MediaTranscriber:
        client = self._require_client()
        if not isinstance(client, MediaTranscriber):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} requires a catalog client with media transcription",
            )
        return client

    def _require_client(self) -> DocumentParser:
        if self._client is None:
            raise IntegrationConfigurationError(
                f"{type(self).__name__} requires a catalog client for operations",
            )
        return self._client

    @classmethod
    def from_client(
        cls,
        client: WhisperDocumentParserClient,
        *,
        enabled: bool = False,
    ) -> WhisperDocumentParserIntegration:
        integration = cls.for_provider(
            provider_id=WHISPER_DOCUMENT_PARSER_PROVIDER_ID,
            display_name="Whisper",
            config=WhisperDocumentParserIntegrationConfig(enabled=enabled),
        )
        integration._client = client
        return integration

    @property
    def client(self) -> WhisperDocumentParserClient | None:
        return self._client


DocumentParser.register(WhisperDocumentParserIntegration)
