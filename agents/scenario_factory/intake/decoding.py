# © Artur Czarnecki. All rights reserved.

"""Bounded readings of encoded text in one document, for the secret check (standard library only).

PDF streams and hex strings and base64 runs are decoded so that they can be checked. Image data is
not text and is left as it is. What a document asks to be decoded and cannot be, within the shared
byte budget, raises :class:`Undecodable`. Glyph-coded PDF text (font CMaps) is not decoded.
"""

from __future__ import annotations

import base64
import binascii
import re
import zlib
from collections.abc import Iterator

_PDF_MAGIC = b"%PDF-"
_STREAM = re.compile(rb">>\s*stream\r?\n")
#: The keyword anywhere else, for example after a comment: its dictionary cannot be read here.
_STRAY_STREAM = re.compile(rb"\bstream[ \t]*[\r\n]")
_OBJECT = re.compile(rb"\bobj\b")
_NAME_ESCAPE = re.compile(rb"#([0-9A-Fa-f]{2})")
_FILTER = re.compile(rb"/Filter\s*(\[[^\]]*\]|/[A-Za-z0-9]+|[^/>\s][^/>]*)")
_ENCRYPT = re.compile(rb"/Encrypt\s*(?:\d+\s+\d+\s+R|<<)")
_HEX_STRING = re.compile(rb"(?<!<)<([0-9A-Fa-f\s]{2,})>")
_BASE64_RUN = re.compile(rb"[A-Za-z0-9+/_-]{16,}(?:\r?\n[A-Za-z0-9+/_-]+)*")
_FLATE = frozenset({b"FlateDecode", b"Fl"})
_ASCII_HEX = frozenset({b"ASCIIHexDecode", b"AHx"})
_ASCII_85 = frozenset({b"ASCII85Decode", b"A85"})
_IMAGE = frozenset({b"DCTDecode", b"DCT", b"JPXDecode", b"CCITTFaxDecode", b"CCF", b"JBIG2Decode"})


class Undecodable(Exception):
    """Encoded content that cannot be checked: unsupported, damaged or over the budget."""


class DecodeBudget:
    """Bytes that may still be produced by decoding, shared by every document of one upload."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def take(self, size: int) -> None:
        if size > self.left:
            raise Undecodable("decoded content exceeds the limit")
        self.left -= size


def encoded_readings(content: bytes, budget: DecodeBudget) -> Iterator[bytes]:
    """Every decoded reading of ``content``; nothing is yielded for plain content."""
    documents = [content]
    if content.startswith(_PDF_MAGIC):
        if _ENCRYPT.search(content):
            raise Undecodable("the document is encrypted")
        for stream in _pdf_streams(content, budget):
            yield stream
            documents.append(stream)
        hex_strings = b"\n".join(_hex(match.group(1), budget) for d in documents for match in _HEX_STRING.finditer(d))
        if hex_strings:
            yield hex_strings
            documents.append(hex_strings)
    first = b"\n".join(_base64(document, budget) for document in documents)
    if first.strip():
        yield first
        # One more level: base64 of base64.
        nested = _base64(first, budget)
        if nested.strip():
            yield nested


def _pdf_streams(content: bytes, budget: DecodeBudget) -> Iterator[bytes]:
    position = 0
    while (start := _STREAM.search(content, position)) is not None:
        end = content.find(b"endstream", start.end())
        if end < 0:
            raise Undecodable("a stream does not end")
        _refuse_stray_stream(content, position, start.start())
        objects = [match.end() for match in _OBJECT.finditer(content, position, start.start())]
        dictionary = content[objects[-1] if objects else position : start.start()]
        position = end + len(b"endstream")
        filters = _filters(dictionary)
        if not filters:
            continue  # plain bytes are checked as part of the document
        data = content[start.end() : end]
        for name in filters:
            if name in _IMAGE:
                break
            data = _apply(name, data, budget)
        else:
            yield data
    _refuse_stray_stream(content, position, len(content))


def _refuse_stray_stream(content: bytes, start: int, end: int) -> None:
    if _STRAY_STREAM.search(content, start, end) is not None:
        raise Undecodable("a stream does not follow its dictionary directly")


def _filters(dictionary: bytes) -> list[bytes]:
    names = _NAME_ESCAPE.sub(lambda m: bytes([int(m.group(1), 16)]), dictionary)
    match = _FILTER.search(names)
    if match is None:
        return []
    value = match.group(1)
    if not value.startswith((b"/", b"[")):
        raise Undecodable("the stream filter is not a name")
    return re.findall(rb"/([A-Za-z0-9]+)", value)


def _apply(name: bytes, data: bytes, budget: DecodeBudget) -> bytes:
    if name in _FLATE:
        decoder = zlib.decompressobj()
        try:
            decoded = decoder.decompress(data, budget.left + 1)
        except zlib.error as exc:
            raise Undecodable("a compressed stream is damaged") from exc
        budget.take(len(decoded))
        if not decoder.eof:
            raise Undecodable("a compressed stream is truncated")
        return decoded
    if name in _ASCII_HEX:
        return _hex(data.partition(b">")[0], budget)
    if name in _ASCII_85:
        body = data.strip().removeprefix(b"<~").partition(b"~>")[0]
        try:
            decoded = base64.a85decode(body)
        except (ValueError, OverflowError) as exc:
            raise Undecodable("an ASCII85 stream is damaged") from exc
        budget.take(len(decoded))
        return decoded
    raise Undecodable("the stream filter is not supported")


def _hex(data: bytes, budget: DecodeBudget) -> bytes:
    digits = b"".join(data.split())
    try:
        decoded = binascii.unhexlify(digits + b"0" * (len(digits) % 2))
    except binascii.Error as exc:
        raise Undecodable("a hex string is damaged") from exc
    budget.take(len(decoded))
    return decoded


def _base64(document: bytes, budget: DecodeBudget) -> bytes:
    """Decoded base64 runs, read from each of the four alignments of a run."""
    readings: list[bytes] = []
    for match in _BASE64_RUN.finditer(document):
        run = b"".join(match.group(0).split()).translate(bytes.maketrans(b"-_", b"+/"))
        for offset in range(4):
            part = run[offset:]
            decoded = base64.b64decode(part[: len(part) - len(part) % 4])
            if offset == 0:
                budget.take(len(decoded))
            readings.append(decoded)
    return b"\n".join(readings)
