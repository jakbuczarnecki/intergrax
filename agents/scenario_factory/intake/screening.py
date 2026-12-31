# © Artur Czarnecki. All rights reserved.

"""Deterministic upload screening (threat T-R2-07): type, archive and secret checks.

Content is only read, never executed or extracted to disk. Encoded text (see :mod:`.decoding`) is
decoded within the size limit for the secret check; instruction-like text is not judged here,
because every upload stays untrusted data. Archive members are streamed in
fixed-size pieces and limits are applied to the bytes actually produced, not to declared sizes.
Malware detection is not done here: see :mod:`.scanner`.
"""

from __future__ import annotations

import codecs
import io
import stat
import zipfile
import zlib
from dataclasses import dataclass
from enum import StrEnum

from agents.scenario_factory.canonical import CanonicalizationError, parse_json_strict

from .decoding import DecodeBudget, Undecodable, encoded_readings
from .manifest import SourceKind, ValidationStatus
from .secrets import content_holds_secret

_READ_BYTES = 64 * 1024
_PDF_MAGIC = b"%PDF-"
_PDF_HEADER_WINDOW = 1024
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_OTHER_ARCHIVE_MAGICS = (
    b"\x1f\x8b",
    b"BZh",
    b"\xfd7zXZ\x00",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!\x1a\x07",
    b"\x28\xb5\x2f\xfd",
)
_ARCHIVE_KINDS = frozenset({"SYNTHETIC_FIXTURE", "OTHER"})
_ZIP_METHODS = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
_TEXT_MEDIA_TYPES: dict[str, str] = {"CSV": "text/csv", "JSON": "application/json"}


class ScreeningReason(StrEnum):
    EMPTY = "EMPTY"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    SECRET_IN_CONTENT = "SECRET_IN_CONTENT"
    ARCHIVE_UNSUPPORTED = "ARCHIVE_UNSUPPORTED"
    ARCHIVE_UNREADABLE = "ARCHIVE_UNREADABLE"
    ARCHIVE_ENCRYPTED = "ARCHIVE_ENCRYPTED"
    ENTRY_COUNT = "ENTRY_COUNT"
    TOTAL_SIZE = "TOTAL_SIZE"
    COMPRESSION_RATIO = "COMPRESSION_RATIO"
    NESTED_ARCHIVE = "NESTED_ARCHIVE"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"
    MALWARE_DETECTED = "MALWARE_DETECTED"
    UNDECODABLE_CONTENT = "UNDECODABLE_CONTENT"
    SCANNER_ABSENT = "SCANNER_ABSENT"
    SCANNER_FAILED = "SCANNER_FAILED"
    SCANNER_UNCERTAIN = "SCANNER_UNCERTAIN"


@dataclass(frozen=True, slots=True)
class ScreeningLimits:
    max_upload_bytes: int = 10 * 1024 * 1024
    max_sources: int = 20
    max_entries: int = 100
    max_total_uncompressed_bytes: int = 20 * 1024 * 1024
    max_compression_ratio: int = 100
    #: Below this expanded size the ratio is not judged: small repetitive documents are normal.
    ratio_floor_bytes: int = 64 * 1024


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    status: ValidationStatus
    reasons: tuple[ScreeningReason, ...]
    media_type: str | None = None


class _Rejected(Exception):
    def __init__(self, reason: ScreeningReason, status: ValidationStatus = "QUARANTINED") -> None:
        super().__init__(reason.value)
        self.reason = reason
        self.status: ValidationStatus = status


def _is_archive(head: bytes) -> bool:
    return head.startswith(_ZIP_MAGICS + _OTHER_ARCHIVE_MAGICS) or head[257:262] == b"ustar"


def _is_pdf(head: bytes) -> bool:
    """Readers also open a PDF whose header stands further on; such a file is refused, not read as text."""
    if head.startswith(_PDF_MAGIC):
        return True
    if _PDF_MAGIC in head[:_PDF_HEADER_WINDOW]:
        raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
    return False


def _decode_text(content: bytes) -> str:
    if b"\x00" in content:
        raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL") from exc


def _unsafe_entry_name(info: zipfile.ZipInfo) -> bool:
    # ``orig_filename`` is the raw name: ``filename`` is already rewritten by the standard library.
    name = info.orig_filename
    if not name or "\x00" in name or "\\" in name or ":" in name or name.startswith("/"):
        return True
    if ".." in name.split("/"):
        return True
    return stat.S_ISLNK(info.external_attr >> 16)


def _screen_member(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, used: int, limits: ScreeningLimits, budget: DecodeBudget
) -> int:
    """Stream one member; return its expanded size."""
    size = 0
    is_pdf = False
    text = codecs.getincrementaldecoder("utf-8")()
    pieces: list[bytes] = []
    with archive.open(info) as member:
        head = member.read(_READ_BYTES)
        if _is_archive(head):
            raise _Rejected(ScreeningReason.NESTED_ARCHIVE)
        is_pdf = _is_pdf(head)
        piece = head
        while piece:
            size += len(piece)
            if used + size > limits.max_total_uncompressed_bytes:
                raise _Rejected(ScreeningReason.TOTAL_SIZE)
            if size > limits.ratio_floor_bytes and size > info.compress_size * limits.max_compression_ratio:
                raise _Rejected(ScreeningReason.COMPRESSION_RATIO)
            if not is_pdf:
                if b"\x00" in piece:
                    raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
                try:
                    text.decode(piece)
                except UnicodeDecodeError as exc:
                    raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL") from exc
            pieces.append(piece)
            piece = member.read(_READ_BYTES)
    if not is_pdf:
        try:
            text.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL") from exc
    _screen_document(b"".join(pieces), budget)
    return size


def _screen_zip(content: bytes, limits: ScreeningLimits) -> None:
    budget = DecodeBudget(limits.max_total_uncompressed_bytes)
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > limits.max_entries:
                raise _Rejected(ScreeningReason.ENTRY_COUNT)
            _screen_secrets(archive.comment)
            for info in members:
                _screen_secrets(info.orig_filename.encode("utf-8", errors="replace"))
                _screen_secrets(info.comment)
                _screen_secrets(info.extra)
            names: set[str] = set()
            for info in members:
                if _unsafe_entry_name(info) or info.orig_filename in names:
                    raise _Rejected(ScreeningReason.PATH_TRAVERSAL)
                names.add(info.orig_filename)
                if info.flag_bits & 0x1:
                    raise _Rejected(ScreeningReason.ARCHIVE_ENCRYPTED)
                if info.compress_type not in _ZIP_METHODS:
                    raise _Rejected(ScreeningReason.ARCHIVE_UNSUPPORTED)
            if sum(info.file_size for info in members) > limits.max_total_uncompressed_bytes:
                raise _Rejected(ScreeningReason.TOTAL_SIZE)
            total = 0
            for info in members:
                total += _screen_member(archive, info, total, limits, budget)
            if total > limits.ratio_floor_bytes and total > len(content) * limits.max_compression_ratio:
                raise _Rejected(ScreeningReason.COMPRESSION_RATIO)
            # Raw bytes: local headers and whatever lies before, between or after the entries.
            _screen_secrets(content)
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, RuntimeError, NotImplementedError, ValueError) as exc:
        raise _Rejected(ScreeningReason.ARCHIVE_UNREADABLE) from exc


def _screen_secrets(content: bytes) -> None:
    if content_holds_secret(content):
        raise _Rejected(ScreeningReason.SECRET_IN_CONTENT, "SCAN_FAIL")


def _screen_document(content: bytes, budget: DecodeBudget) -> None:
    """The secret check of one document as it is and in every decoded reading of it."""
    _screen_secrets(content)
    try:
        for reading in encoded_readings(content, budget):
            _screen_secrets(reading)
    except Undecodable as exc:
        raise _Rejected(ScreeningReason.UNDECODABLE_CONTENT) from exc


def _screen(content: bytes, kind: SourceKind, limits: ScreeningLimits) -> str:
    """Return the media type of accepted content or raise :class:`_Rejected`."""
    if not content:
        raise _Rejected(ScreeningReason.EMPTY, "SCAN_FAIL")
    if content.startswith(_ZIP_MAGICS):
        if kind not in _ARCHIVE_KINDS:
            raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
        _screen_zip(content, limits)
        return "application/zip"
    if _is_archive(content[:512]):
        raise _Rejected(ScreeningReason.ARCHIVE_UNSUPPORTED)
    # A document that is also a readable ZIP is a polyglot.
    if zipfile.is_zipfile(io.BytesIO(content)):
        raise _Rejected(ScreeningReason.TYPE_MISMATCH)
    if _is_pdf(content):
        if kind != "PDF" and kind not in _ARCHIVE_KINDS:
            raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
        _screen_document(content, DecodeBudget(limits.max_total_uncompressed_bytes))
        return "application/pdf"
    if kind == "PDF":
        raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL")
    text = _decode_text(content)
    if kind == "JSON":
        try:
            parse_json_strict(text)
        except (CanonicalizationError, RecursionError) as exc:
            raise _Rejected(ScreeningReason.TYPE_MISMATCH, "SCAN_FAIL") from exc
    _screen_document(content, DecodeBudget(limits.max_total_uncompressed_bytes))
    return _TEXT_MEDIA_TYPES.get(kind, "text/plain")


def screen_upload(content: bytes, *, kind: SourceKind, limits: ScreeningLimits) -> ScreeningResult:
    """Structural screening of one upload that is already within ``max_upload_bytes``."""
    if len(content) > limits.max_upload_bytes:
        return ScreeningResult("QUARANTINED", (ScreeningReason.TOTAL_SIZE,))
    try:
        media_type = _screen(content, kind, limits)
    except _Rejected as rejected:
        return ScreeningResult(rejected.status, (rejected.reason,))
    return ScreeningResult("SCAN_PASS", (), media_type)
