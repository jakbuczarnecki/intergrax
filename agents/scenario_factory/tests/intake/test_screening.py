# © Artur Czarnecki. All rights reserved.

"""T-R2-07: hostile uploads are quarantined or failed and never released."""

from __future__ import annotations

import base64
import io
import zipfile
import zlib

import pytest

from agents.scenario_factory.intake import (
    MalwareVerdict,
    ScreeningLimits,
    ScreeningReason,
    screen_upload,
)

from .support import (
    FailingScannerDouble,
    FixedScannerDouble,
    eicar_marker,
    run_intake,
    upload,
    zip_bytes,
)

_LIMITS = ScreeningLimits()


class _RecordingStore:
    """Test double: fails the test if quarantined bytes reach storage."""

    def put(self, request: object) -> None:
        raise AssertionError("content that did not pass screening was stored")


def _reasons(content: bytes, *, kind: str = "OTHER", limits: ScreeningLimits = _LIMITS) -> tuple[str, str]:
    result = screen_upload(content, kind=kind, limits=limits)  # type: ignore[arg-type]
    return result.status, ",".join(result.reasons)


def test_clean_synthetic_archive_passes() -> None:
    assert _reasons(zip_bytes({"invoices/1.csv": b"id,amount\n1,10\n"})) == ("SCAN_PASS", "")


def test_zip_bomb_is_quarantined_by_ratio() -> None:
    bomb = zip_bytes({"zeros.txt": b"a" * (2 * 1024 * 1024)})
    assert _reasons(bomb) == ("QUARANTINED", ScreeningReason.COMPRESSION_RATIO)


def test_total_expanded_size_is_bounded() -> None:
    limits = ScreeningLimits(max_total_uncompressed_bytes=1024)
    archive = zip_bytes({"a.txt": b"a" * 800, "b.txt": b"b" * 800})
    assert _reasons(archive, limits=limits) == ("QUARANTINED", ScreeningReason.TOTAL_SIZE)


def test_entry_count_is_bounded() -> None:
    archive = zip_bytes({f"{index}.txt": b"x" for index in range(4)})
    assert _reasons(archive, limits=ScreeningLimits(max_entries=3)) == ("QUARANTINED", ScreeningReason.ENTRY_COUNT)


@pytest.mark.parametrize("inner_name", ["inner.zip", "innocent.txt"])
def test_nested_archive_is_quarantined_whatever_its_name(inner_name: str) -> None:
    archive = zip_bytes({inner_name: zip_bytes({"a.txt": b"a"})})
    assert _reasons(archive) == ("QUARANTINED", ScreeningReason.NESTED_ARCHIVE)


@pytest.mark.parametrize("name", ["../escape.txt", "a/../../b.txt", "/etc/passwd", "C:/windows/x.txt", "a\\..\\b.txt"])
def test_path_traversal_is_quarantined(name: str) -> None:
    info = zipfile.ZipInfo("placeholder")
    info.filename = name  # keep the hostile raw name: the constructor would rewrite separators
    info.orig_filename = name
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(info, b"x")

    assert _reasons(buffer.getvalue()) == ("QUARANTINED", ScreeningReason.PATH_TRAVERSAL)


def test_symbolic_link_entry_is_quarantined() -> None:
    info = zipfile.ZipInfo("link")
    info.external_attr = 0o120777 << 16
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(info, b"target")

    assert _reasons(buffer.getvalue()) == ("QUARANTINED", ScreeningReason.PATH_TRAVERSAL)


def test_corrupt_archive_is_quarantined() -> None:
    archive = zip_bytes({"a.txt": b"abc" * 100})
    assert _reasons(archive[:40]) == ("QUARANTINED", ScreeningReason.ARCHIVE_UNREADABLE)


def test_unsupported_archive_format_is_quarantined() -> None:
    assert _reasons(b"\x1f\x8b\x08\x00rest") == ("QUARANTINED", ScreeningReason.ARCHIVE_UNSUPPORTED)


@pytest.mark.parametrize(
    ("kind", "content"),
    [
        ("PDF", b"plain text"),
        ("CSV", b"%PDF-1.7 body"),
        ("TEXT", b"MZ\x90\x00\x03\x00"),
        ("JSON", b"{not json"),
        ("TEXT", zip_bytes({"a.txt": b"a"})),
    ],
)
def test_type_mismatch_fails(kind: str, content: bytes) -> None:
    assert _reasons(content, kind=kind) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)


def test_executable_inside_archive_fails() -> None:
    archive = zip_bytes({"tool.txt": b"MZ\x90\x00\x03\x00"})
    assert _reasons(archive) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)


def test_credential_inside_content_fails() -> None:
    secret = ("gh" + "p_" + "a1B2" * 10).encode()
    for content in (b"token " + secret, zip_bytes({"a.txt": secret})):
        assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize(
    "text",
    [
        "DB_PASS" + "WORD=changeme",
        "Our DB is postgres://admin:" + "S3cret@db/x",
        "pass" + "word = hunter22",
        "api_" + "key: a1b2c3d4",
        "Use DB_PASS" + "WORD=changeme in the test system.",
        "see https://example.test/export?api_" + "key=abc",
    ],
)
def test_a_credential_written_in_running_text_fails(text: str) -> None:
    assert _reasons(f"first line\n{text}\n".encode()) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize(
    "text",
    [
        "Password: minimum 12 characters, changed every 90 days.",
        "properties:\n  password:\n    type: string\n  api_key: string\n",
        "Set DB_PASSWORD=${DB_PASSWORD} or DB_PASSWORD=<your value>.",
        "if password == expected: accept",
        "def connect(password=None, show_password=True): ...",
        "The host is https://[your-host]/api?page=2&sort=name, write to it@example.test.",
        "Every invoice token is counted; tokens: 1200.",
    ],
)
def test_prose_and_data_models_that_only_name_a_password_pass(text: str) -> None:
    assert _reasons(text.encode())[0] == "SCAN_PASS"


@pytest.mark.parametrize(
    "unit", ["SECRET=", "A_SECRET", "a.a.a.", "eyJ-", "eyJaaaaaaaaa.", "password=", "a://", "x@", "PASSWORD =\t"]
)
def test_the_search_for_credentials_stays_linear(unit: str) -> None:
    from time import perf_counter

    from agents.scenario_factory.intake.secrets import content_holds_secret

    def seconds(size: int) -> float:
        content = (unit * (size // len(unit))).encode()
        started = perf_counter()
        content_holds_secret(content)
        return perf_counter() - started

    assert seconds(1024 * 1024) < 20


def _pdf(filters: bytes, body: bytes) -> bytes:
    return b"%PDF-1.7\n1 0 obj\n<< " + filters + b" >>\nstream\n" + body + b"\nendstream\nendobj\n"


def test_encoded_credential_fails() -> None:
    secret = ("gh" + "p_" + "a1B2" * 10).encode()
    flate = _pdf(b"/Filter /FlateDecode", zlib.compress(b"(" + secret + b") Tj"))
    for content in (
        flate,
        _pdf(b"/Filter /Fl#61teDecode", zlib.compress(secret)),
        _pdf(b"/Filter [/ASCII85Decode /FlateDecode]", base64.a85encode(zlib.compress(secret)) + b"~>"),
        _pdf(b"", b"<" + secret.hex().encode() + b"> Tj"),
        b"note: " + base64.b64encode(secret),
        base64.b64encode(base64.b64encode(secret)),
        zip_bytes({"a.pdf": flate}),
    ):
        assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


def test_content_that_cannot_be_decoded_is_quarantined() -> None:
    for content in (
        _pdf(b"/Filter /LZWDecode", b"x"),
        _pdf(b"/Filter /FlateDecode", b"not compressed"),
        _pdf(b"/Filter 5 0 R", b"x"),
        b"%PDF-1.7\ntrailer\n<< /Encrypt 3 0 R >>\n",
        # A reader skips the comment and finds the stream; here its dictionary would be missed.
        b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\n% note\nstream\n" + zlib.compress(b"x") + b"\nendstream\n",
    ):
        assert _reasons(content) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)
    bomb = _pdf(b"/Filter /FlateDecode", zlib.compress(b"a" * 4096))
    limits = ScreeningLimits(max_total_uncompressed_bytes=1024)
    assert _reasons(bomb, limits=limits) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)


def test_clean_encoded_documents_pass() -> None:
    for content in (
        _pdf(b"/Filter /FlateDecode", zlib.compress(b"(Invoice 1) Tj <48656c6c6f> Tj")),
        _pdf(b"/Subtype /Image /Filter /DCTDecode", b"\xff\xd8\xff\xe0 pixels"),
        _pdf(b"", b"(a data stream of invoices) Tj"),
        b"id;hash\n1;" + base64.b64encode(b"an ordinary value of a column"),
    ):
        assert _reasons(content) == ("SCAN_PASS", "")


def test_malware_verdict_quarantines_and_stores_nothing() -> None:
    outcome = run_intake(upload(eicar_marker()), store=_RecordingStore())

    (source,) = outcome.manifest.sources
    assert source.validation_status == "QUARANTINED"
    assert source.artifact_ref is None
    assert outcome.findings["src-1"] == (ScreeningReason.MALWARE_DETECTED,)


@pytest.mark.parametrize(
    ("scanner", "reason"),
    [
        (None, ScreeningReason.SCANNER_ABSENT),
        (FailingScannerDouble(), ScreeningReason.SCANNER_FAILED),
        (FixedScannerDouble(MalwareVerdict.UNCERTAIN), ScreeningReason.SCANNER_UNCERTAIN),
        (FixedScannerDouble(MalwareVerdict.CLEAN, digest="sha256:" + "0" * 64), ScreeningReason.SCANNER_UNCERTAIN),
    ],
)
def test_missing_failing_or_uncertain_scanner_quarantines(scanner: object, reason: ScreeningReason) -> None:
    outcome = run_intake(upload(), scanner=scanner, store=_RecordingStore())

    assert outcome.manifest.sources[0].validation_status == "QUARANTINED"
    assert outcome.findings["src-1"] == (reason,)
