# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P108 (FRZ-CTR-01, FRZ-CTR-02, FRZ-RPL-04): ``intergrax/multimedia`` binds no concrete provider.

The media loaders obtain media download and transcription through the integration contract and catalog.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.integrations.providers.document_parser.whisper import adapter as whisper_adapter
from intergrax.integrations.providers.document_parser.yt_dlp import bundle as yt_dlp_bundle
from intergrax.multimedia import audio_loader, video_loader

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_PACKAGE = "intergrax.multimedia"
_PROVIDERS = "intergrax.integrations.providers"


def _provider_imports(source: str) -> set[str]:
    """Provider modules imported at any depth of the syntax tree, absolute or relative."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = _PACKAGE.split(".")[: -(node.level - 1) or None] if node.level else []
            module = ".".join([*parts, *([node.module] if node.module else [])])
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return {name for name in names if name == _PROVIDERS or name.startswith(f"{_PROVIDERS}.")}


def test_multimedia_imports_no_concrete_provider_module() -> None:
    offenders = {
        path.name: found
        for path in sorted((_REPO / "intergrax" / "multimedia").rglob("*.py"))
        if (found := _provider_imports(path.read_text(encoding="utf-8-sig")))
    }
    assert offenders == {}


@pytest.mark.parametrize(
    "seeded",
    [
        "def f():\n    try:\n        from intergrax.integrations.providers.document_parser.whisper import opens\n"
        "    except ImportError:\n        pass\n",
        "class C:\n    def f(self):\n        import intergrax.integrations.providers.document_parser.yt_dlp.opens\n",
        "from intergrax.integrations import providers\n",
        "from ..integrations.providers.document_parser.whisper import opens\n",
    ],
)
def test_provider_import_scan_flags_seeded_import(seeded: str) -> None:
    assert _provider_imports(seeded)


def test_default_wiring_reaches_both_providers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[object, ...]] = []

    def record(name: str):
        return lambda config, *args: calls.append((name, config, *args)) or tmp_path / name

    monkeypatch.setattr(yt_dlp_bundle, "download_youtube_audio", record("audio"))
    monkeypatch.setattr(yt_dlp_bundle, "download_youtube_video", record("video"))
    monkeypatch.setattr(whisper_adapter, "transcribe_audio_file", record("translate"))
    monkeypatch.setattr(whisper_adapter, "transcribe_media_to_vtt", record("vtt"))
    media = tmp_path / "clip.mp4"

    audio_loader.yt_download_audio("https://example.invalid/a", tmp_path, audio_format="wav")
    video_loader.yt_download_video("https://example.invalid/v", tmp_path)
    audio_loader.translate_audio("clip.mp3", model="small", language="pl")
    video_loader.transcribe_to_vtt(media)

    audio, video, translate, vtt = calls
    assert (audio[0], audio[1].out_dir, audio[1].audio_format) == ("audio", tmp_path, "wav")
    assert (video[0], video[1].out_dir, video[2]) == ("video", tmp_path, "https://example.invalid/v")
    assert (translate[1].model, translate[1].language, translate[1].translate, translate[2]) == (
        "small",
        "pl",
        True,
        "clip.mp3",
    )
    assert (vtt[1].model, vtt[1].language, vtt[1].translate) == ("base", "en", False)
    assert vtt[2:] == (media, media.with_suffix(".vtt"))
