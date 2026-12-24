# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Yt Dlp document parser integration (INTEGRATIONS-2D · INTEGRATIONS-2E runtime cutover)."""

from __future__ import annotations

from pathlib import Path

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_parser import DocumentParser, MediaDownloader
from intergrax.runtime.integrations.categories._base import CategoryIntegrationConfig
from intergrax.runtime.integrations.categories.ai import DocumentParserIntegrationContract
from pydantic import PrivateAttr

YT_DLP_DOCUMENT_PARSER_PROVIDER_ID = "yt_dlp"


class YtDlpDocumentParserIntegrationConfig(CategoryIntegrationConfig):
    """Typed config for Yt Dlp document parser integration."""

    pass


YtDlpDocumentParserClient = DocumentParser


class YtDlpDocumentParserIntegration(DocumentParserIntegrationContract):
    """
    Single public Yt Dlp document parser entrypoint.

    Legacy catalog factory (create_yt_dlp_document_parser) owns catalog behavior; legacy factories use from_client().
    """

    config: YtDlpDocumentParserIntegrationConfig = YtDlpDocumentParserIntegrationConfig()
    _client: YtDlpDocumentParserClient | None = PrivateAttr(default=None)

    def is_available(self):
        return self._require_client().is_available()

    def parse_file(self, source):
        return self._require_client().parse_file(source)

    def parser_id(self):
        return self._require_client().parser_id()

    def download_audio(self, url: str, out_dir: str | Path, *, audio_format: str) -> Path:
        return self._require_downloader().download_audio(url, out_dir, audio_format=audio_format)

    def download_video(self, url: str, out_dir: str | Path) -> Path:
        return self._require_downloader().download_video(url, out_dir)

    def _require_downloader(self) -> MediaDownloader:
        client = self._require_client()
        if not isinstance(client, MediaDownloader):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} requires a catalog client with media download",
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
        client: YtDlpDocumentParserClient,
        *,
        enabled: bool = False,
    ) -> YtDlpDocumentParserIntegration:
        integration = cls.for_provider(
            provider_id=YT_DLP_DOCUMENT_PARSER_PROVIDER_ID,
            display_name="Yt Dlp",
            config=YtDlpDocumentParserIntegrationConfig(enabled=enabled),
        )
        integration._client = client
        return integration

    @property
    def client(self) -> YtDlpDocumentParserClient | None:
        return self._client


DocumentParser.register(YtDlpDocumentParserIntegration)
