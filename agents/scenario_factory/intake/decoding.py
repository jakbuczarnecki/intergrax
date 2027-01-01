# © Artur Czarnecki. All rights reserved.

"""Bounded readings of encoded text in one document, for the secret check (standard library only).

PDF streams and hex strings and base64 runs are decoded so that they can be checked, and the text
that a PDF shows in pieces is read joined. Image data is not text and is left as it is. What a
document asks to be decoded and cannot be, within the shared byte budget, raises :class:`Undecodable`.
A document or an archive inside a document raises it too: only one level is read.
Glyph-coded PDF text (font CMaps) and text placed glyph by glyph are not read.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
import zipfile
import zlib
from collections.abc import Iterator
from itertools import accumulate

PDF_MAGIC = b"%PDF-"
ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_OTHER_ARCHIVE_MAGICS = (
    b"\x1f\x8b\x08",
    b"BZh",
    b"\xfd7zXZ\x00",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!\x1a\x07",
    b"\x28\xb5\x2f\xfd",
)
#: How far behind the start of decoded text the short mark of an archive is looked for.
_GLUED_BYTES = 64
#: Marks too long to stand in an image by chance; of gzip and bzip2 with more of the header than their short mark.
_ARCHIVE_ANYWHERE = re.compile(
    rb"PK\x03\x04|\xfd7zXZ\x00|7z\xbc\xaf\x27\x1c|Rar!\x1a\x07|\x28\xb5\x2f\xfd|BZh[1-9]1AY&SY"
    rb"|\x1f\x8b\x08[\x00-\x1f].{4}[\x00\x02\x04][\x00-\x0d\xff]",
    re.DOTALL,
)
#: Readers accept the header this far into a file.
_PDF_HEADER_WINDOW = 1024
_PDF_HEADER = re.compile(rb"%PDF-\d")
_PDF_STRUCTURE = re.compile(rb"\b(?:obj|endstream|startxref|trailer)\b")
_STREAM = re.compile(rb">>\s*stream\r?\n")
#: The keyword anywhere else, for example after a comment: its dictionary cannot be read here.
_STRAY_STREAM = re.compile(rb"\bstream[ \t]*[\r\n]")
_PARENTHESIS = re.compile(rb"[()\\%]")
_LINE_END = re.compile(rb"[\r\n]|\Z")
_STRUCTURE = re.compile(rb"(?P<comment>%[^\r\n]*+)|\(|(?P<open><<)|(?P<close>>>)|(?P<object>\bobj\b)")
_SHOWN = re.compile(
    rb"%[^\r\n]*+|\(|<<|(?<!<)<(?P<hex>[^<>()]*+)>|(?P<open>\[)|(?P<close>\])"
    rb"|(?P<gap>-\d{3,}+)|(?P<line>['\"])|(?P<move>\b(?:T[dDm]|BT|ET)\b|\bT\*)"
)
_IMAGE_DATA = re.compile(rb"\bID[\s\x00]")
_IMAGE_END = re.compile(rb"[\s\x00]EI\b")
_STRING_ESCAPE = re.compile(rb"\\(?:([0-7]{1,3})|(\r\n|\r|\n)|(.))", re.DOTALL)
_CONTROLS = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
_NAME_ESCAPE = re.compile(rb"#([0-9A-Fa-f]{2})")
_FILTER_KEY = re.compile(rb"/Filter\b")
_FILTER_LIST = re.compile(rb"\[(?:[\s\x00]*+/[A-Za-z0-9]++)*+[\s\x00]*+\]")
#: Short key names belong to inline images, yet some readers follow them in a stream dictionary too.
_SHORT_KEY = re.compile(rb"/(?:F|DP)(?![^\s\x00/<>\[\](){}%])")
_FILTER = re.compile(rb"/Filter\s*(\[[^\]]*\]|/[A-Za-z0-9]+|[^/>\s][^/>]*)")
_PARAMETERS_KEY = re.compile(rb"/DecodeParms\b")
_PARAMETERS = re.compile(rb"/DecodeParms\s*(\[[^\]]*\]|<<[^<>]*>>|[^\[<\s][^/>]*)")
#: A comment in front of the value is refused as it stands; searching for its end would take quadratic time.
_ENCRYPT = re.compile(rb"/Encrypt[\s\x00]*+(?:\d|<<|%)")
_HEX_STRING = re.compile(rb"(?<!<)<([0-9A-Fa-f\s\x00]{2,})>")
#: White space of the PDF format; unlike the one of Python it holds the zero byte.
_WHITE_SPACE = b"\x00\t\n\x0b\x0c\r "
_NOT_HEX = re.compile(rb"[^0-9A-Fa-f]")
#: The sample sizes and the most colour components a PNG prediction can be declared with.
_SAMPLE_BITS = frozenset({1, 2, 4, 8, 16})
_MAX_COLORS = 32
#: Lines of one run, also as a JSON string writes them: the line end as ``\n`` and the slash as ``\/``.
_BASE64_LINE_END = rb"[ \t]*(?:\r?\n|(?:\\r)?\\n)[ \t]*"
#: Possessive: a repeated choice that may step back costs hundreds of bytes of memory for every character.
_BASE64_LINE = rb"(?:[A-Za-z0-9+/_-]++|\\/)++"
_BASE64_RUN = re.compile(
    rb"(?=(?:[A-Za-z0-9+/_-]|\\/){16})" + _BASE64_LINE + rb"(?:" + _BASE64_LINE_END + _BASE64_LINE + rb")*+"
)
_BASE64_ALPHABET = bytes.maketrans(b"-_", b"+/")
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


def is_archive(head: bytes) -> bool:
    return head.startswith(ZIP_MAGICS + _OTHER_ARCHIVE_MAGICS) or head[257:262] == b"ustar"


def is_displaced_pdf(content: bytes) -> bool:
    """A PDF whose header stands further on; text that only names the header is none."""
    return (
        not content.startswith(PDF_MAGIC)
        and _PDF_HEADER.search(content[:_PDF_HEADER_WINDOW]) is not None
        and _PDF_STRUCTURE.search(content) is not None
    )


def _holds_container(decoded: bytes) -> bool:
    """A document or an archive in decoded text, also behind characters that were glued in front of it."""
    return (
        is_archive(decoded)
        or decoded.startswith(PDF_MAGIC)
        or is_displaced_pdf(decoded)
        or _ARCHIVE_ANYWHERE.search(decoded) is not None
        # The shorter marks are looked for at the start only.
        or any(magic in decoded[:_GLUED_BYTES] for magic in _OTHER_ARCHIVE_MAGICS)
    )


def _refuse_container(content: bytes) -> None:
    if _holds_container(content) or zipfile.is_zipfile(io.BytesIO(content)):
        raise Undecodable("a document or an archive stands inside the document")


def _holds_document(joined: bytes) -> bool:
    """Strings or encoded lines read as one: a document in one of them may stand behind any length of others."""
    return _PDF_HEADER.search(joined) is not None and _PDF_STRUCTURE.search(joined) is not None


def _refuse_in_strings(joined: bytes) -> None:
    if _holds_document(joined):
        raise Undecodable("a document or an archive stands inside the document")
    _refuse_container(joined)


def encoded_readings(content: bytes, budget: DecodeBudget) -> Iterator[bytes]:
    """Every decoded reading of ``content``; nothing is yielded for plain content."""
    documents = [content]
    shown: tuple[list[bytes], list[bytes]] = ([], [])
    if content.startswith(PDF_MAGIC):
        if _ENCRYPT.search(_unescaped_names(content)):
            raise Undecodable("the document is encrypted")
        # Titles, notes and form fields are strings outside the streams.
        outside = _literals(_without_streams(content))
        if outside:
            _refuse_in_strings(outside)
            yield outside
            documents.append(outside)
        for stream, encoded in _pdf_streams(content, budget):
            for pieces, body in zip(shown, (stream, _without_inline_images(stream)), strict=True):
                pieces.extend(_shown_text(body))
            strings = _literals(stream)
            if strings:
                _refuse_in_strings(strings)
                yield strings
            if encoded:
                yield stream
                documents.append(stream)
        for text in {b"".join(pieces).strip() for pieces in shown} - {b""}:
            # The pieces joined may be what no piece is alone.
            _refuse_in_strings(text)
            yield text
            documents.append(text)
        hex_strings = b"\n".join(_hex(match.group(1), budget) for d in documents for match in _HEX_STRING.finditer(d))
        if hex_strings:
            _refuse_in_strings(hex_strings)
            yield hex_strings
            documents.append(hex_strings)
    # One alignment at a time: the four readings together are three times as long as the text.
    for offset in range(4):
        first = b"\n".join(_base64(document, budget, offset) for document in documents)
        if not first.strip():
            continue
        yield first
        # One more level: base64 of base64.
        for inner in range(4):
            nested = _base64(first, budget, inner)
            if nested.strip():
                yield nested


def _unescaped_names(data: bytes) -> bytes:
    return _NAME_ESCAPE.sub(lambda m: bytes([int(m.group(1), 16)]), data)


def _pdf_streams(content: bytes, budget: DecodeBudget) -> Iterator[tuple[bytes, bool]]:
    """Every stream that is not image data, decoded, and whether it was encoded."""
    position = 0
    while (start := _STREAM.search(content, position)) is not None:
        end = content.find(b"endstream", start.end())
        if end < 0:
            raise Undecodable("a stream does not end")
        _refuse_stray_stream(content, position, start.start())
        dictionary = _stream_dictionary(content, position, start.start())
        position = end + len(b"endstream")
        filters = _filters(dictionary)
        data = content[start.end() : end]
        for applied, name in enumerate(filters):
            if name in _IMAGE:
                if applied:
                    # What the filters before the image gave can still be text.
                    _refuse_container(data)
                    yield data, True
                break
            data = _apply(name, data, budget)
            if name in _FLATE:
                data = _without_predictor(data, dictionary, filters)
        else:
            _refuse_container(data)
            yield data, bool(filters)
    _refuse_stray_stream(content, position, len(content))


def _without_streams(content: bytes) -> bytes:
    kept: list[bytes] = []
    position = 0
    while (start := _STREAM.search(content, position)) is not None:
        end = content.find(b"endstream", start.end())
        if end < 0:
            raise Undecodable("a stream does not end")
        kept.append(content[position : start.end()])
        position = end
    return b"".join(kept) + content[position:]


def _literals(document: bytes) -> bytes:
    """Every string of the document, unescaped, one on a line."""
    return b"\n".join(
        _literal(value) for kind, value, _ in _tokens(_STRUCTURE, document, 0, len(document)) if kind == "string"
    )


def _refuse_stray_stream(content: bytes, start: int, end: int) -> None:
    if _STRAY_STREAM.search(content, start, end) is not None or content.find(b"endstream", start, end) >= 0:
        raise Undecodable("a stream does not follow its dictionary directly")


def _tokens(pattern: re.Pattern[bytes], data: bytes, start: int, end: int) -> Iterator[tuple[str, bytes, int]]:
    """Each string as ``string`` and each named group of ``pattern`` outside comments and strings.

    With every token comes the position after it.
    """
    closings = _closings(data, start, end)
    position = start
    while (match := pattern.search(data, position, end)) is not None:
        position = match.end()
        if match.group() == b"(":
            closing = closings.get(match.start())
            if closing is not None:
                position = closing + 1
                yield "string", data[match.end() : closing], position
        elif match.lastgroup is not None:
            yield match.lastgroup, match.group(match.lastgroup), position


def _closings(data: bytes, start: int, end: int) -> dict[int, int]:
    """Where each parenthesis closes, found in one pass: a string that never ends costs nothing."""
    closings: dict[int, int] = {}
    opened: list[int] = []
    position = start
    while (match := _PARENTHESIS.search(data, position, end)) is not None:
        position = match.end()
        token = match.group()
        if token == b"(":
            opened.append(match.start())
        elif token == b")":
            if opened:
                closings[opened.pop()] = match.start()
        elif token == b"\\" and opened:
            position += 1
        elif token == b"%" and not opened:
            line_end = _LINE_END.search(data, position, end)
            position = end if line_end is None else line_end.end()
    return closings


def _stream_dictionary(content: bytes, start: int, end: int) -> bytes:
    """The dictionary that closes at ``end``, with its names unescaped and its strings emptied.

    It must open right after its object starts and stay open until ``end``: an ``obj`` inside the
    dictionary would otherwise hide what stands before it. A comment is refused: the keys are searched
    without regard to it.
    """
    begin, depth, closed, commented = -1, 0, False, False
    pieces: list[bytes] = []
    for kind, text, position in _tokens(_STRUCTURE, content, start, end):
        if kind == "object":
            if depth != 0:
                raise Undecodable("an object starts inside a dictionary")
            begin, depth, closed, commented = position, 0, False, False
            pieces.clear()
        elif kind == "string" and begin >= 0:
            pieces.append(content[begin : position - 1 - len(text)])
            begin = position - 1
        elif kind == "open":
            depth += 1
        elif kind == "close":
            depth -= 1
            closed = closed or depth <= 0
        elif kind == "comment":
            commented = True
    if begin < 0 or closed or commented or depth != 1:
        raise Undecodable("a stream dictionary is ambiguous")
    pieces.append(content[begin:end])
    dictionary = _unescaped_names(b"".join(pieces))
    if _SHORT_KEY.search(dictionary):
        raise Undecodable("a stream dictionary uses a short key name")
    return dictionary


def _filters(dictionary: bytes) -> list[bytes]:
    keys = len(_FILTER_KEY.findall(dictionary))
    if keys == 0:
        return []
    # Counted before the search, which takes quadratic time on many keys without an end.
    match = _FILTER.search(dictionary) if keys == 1 else None
    if match is None:
        raise Undecodable("the stream filter is given more than once or cannot be read")
    value = match.group(1)
    if not value.startswith(b"/") and _FILTER_LIST.fullmatch(value) is None:
        raise Undecodable("the stream filter is not a name or a list of names")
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


def _number(parameters: bytes, name: bytes, default: int) -> int:
    values = re.findall(rb"/" + name + rb"\b\s*([^/>\]]*)", parameters)
    if not values:
        return default
    if len(values) > 1 or not values[0].strip().isdigit() or len(values[0].strip()) > 6:
        raise Undecodable("a decode parameter cannot be read")
    return int(values[0])


def _without_predictor(data: bytes, dictionary: bytes, filters: list[bytes]) -> bytes:
    """Undo the PNG row prediction a compressed stream declares; any other prediction is refused."""
    keys = len(_PARAMETERS_KEY.findall(dictionary))
    if keys == 0:
        return data
    # Counted before the search, which takes quadratic time on many keys without an end.
    if keys > 1:
        raise Undecodable("the decode parameters cannot be read")
    match = _PARAMETERS.search(dictionary)
    parameters = b"" if match is None else match.group(1)
    readable = parameters.startswith((b"[", b"<<", b"null")) and re.search(rb"\d[\s\x00]+R\b", parameters) is None
    if not readable:
        raise Undecodable("the decode parameters cannot be read")
    predictor = _number(parameters, b"Predictor", 1)
    if predictor == 1:
        return data
    if not 10 <= predictor <= 15 or sum(name in _FLATE for name in filters) != 1:
        raise Undecodable("the stream prediction is not supported")
    colors, sample = _number(parameters, b"Colors", 1), _number(parameters, b"BitsPerComponent", 8)
    if not 1 <= colors <= _MAX_COLORS or sample not in _SAMPLE_BITS:
        raise Undecodable("a decode parameter is outside the format")
    bits = colors * sample
    row_bytes = (bits * _number(parameters, b"Columns", 1) + 7) // 8
    # The sizes are the document's own claim, so they never decide how much memory is taken.
    if row_bytes == 0 or (data and row_bytes >= len(data)):
        raise Undecodable("the declared row does not fit the stream")
    step = (bits + 7) // 8
    above = bytes(row_bytes)
    rows: list[bytes] = []
    for start in range(0, len(data), row_bytes + 1):
        above = _png_row(data[start], data[start + 1 : start + 1 + row_bytes], above, step)
        rows.append(above)
    return b"".join(rows)


def _png_row(tag: int, row: bytes, above: bytes, step: int) -> bytes:
    if tag == 0:
        return row
    if tag == 1:
        out = bytearray(len(row))
        for channel in range(step):
            out[channel::step] = bytes(value & 255 for value in accumulate(row[channel::step]))
        return bytes(out)
    if tag == 2:
        return bytes((value + up) & 255 for value, up in zip(row, above, strict=False))
    if tag not in (3, 4):
        raise Undecodable("a predicted row cannot be read")
    out = bytearray(len(row))
    for index, value in enumerate(row):
        left = out[index - step] if index >= step else 0
        up = above[index]
        if tag == 3:
            guess = (left + up) // 2
        else:
            corner = above[index - step] if index >= step else 0
            estimate = left + up - corner
            guess = min((left, up, corner), key=lambda near: abs(estimate - near))
        out[index] = (value + guess) & 255
    return bytes(out)


def _without_inline_images(stream: bytes) -> bytes:
    """The stream without the bytes of its inline images, which can look like comments or strings.

    Both forms are read, because the keywords of an image can also stand inside a string.
    """
    kept: list[bytes] = []
    position = 0
    while (start := _IMAGE_DATA.search(stream, position)) is not None:
        end = _IMAGE_END.search(stream, start.end() - 1)
        if end is None:
            break
        kept.append(stream[position : start.end()])
        position = end.start()
    return b"".join(kept) + stream[position:] if kept else stream


def _shown_text(stream: bytes) -> Iterator[bytes]:
    """The strings a content stream shows, joined where a reader sees them joined.

    ``[(pass) -10 (word)] TJ`` and ``(pass) Tj (word) Tj`` show one word; a wide gap is a space and
    a move of the text position is a new line.
    """
    in_array = False
    for kind, value, _ in _tokens(_SHOWN, stream, 0, len(stream)):
        if kind == "string":
            yield _literal(value)
        elif kind == "hex":
            # Readers skip what is no digit.
            digits = _NOT_HEX.sub(b"", value)
            yield binascii.unhexlify(digits + b"0" * (len(digits) % 2))
        elif kind in ("open", "close"):
            in_array = kind == "open"
        elif kind == "gap" and in_array:
            yield b" "
        elif kind in ("move", "line"):
            yield b"\n"


def _literal(value: bytes) -> bytes:
    def unescaped(match: re.Match[bytes]) -> bytes:
        octal, continuation, char = match.groups()
        if octal is not None:
            return bytes([int(octal, 8) & 255])
        return b"" if continuation is not None else _CONTROLS.get(char, char)

    return _STRING_ESCAPE.sub(unescaped, value)


def _hex(data: bytes, budget: DecodeBudget) -> bytes:
    digits = data.translate(None, _WHITE_SPACE)
    try:
        decoded = binascii.unhexlify(digits + b"0" * (len(digits) % 2))
    except binascii.Error as exc:
        raise Undecodable("a hex string is damaged") from exc
    budget.take(len(decoded))
    return decoded


def _base64(document: bytes, budget: DecodeBudget, offset: int) -> bytes:
    """Decoded base64 runs, read from one of the four alignments of a run.

    The budget counts the first alignment: the others give the same number of bytes and are not kept beside it.
    """
    readings: list[bytes] = []
    for match in _BASE64_RUN.finditer(document):
        run = match.group(0).translate(_BASE64_ALPHABET, b" \t\r\n")
        for joint, left in ((b"\\r", b""), (b"\\n", b""), (b"\\/", b"/")):
            run = run.replace(joint, left)
        decoded = base64.b64decode(run[offset : len(run) - (len(run) - offset) % 4])
        if offset == 0:
            budget.take(len(decoded))
        if _holds_container(decoded) or _holds_document(decoded):
            raise Undecodable("a document or an archive stands inside the document")
        readings.append(decoded)
    return b"\n".join(readings)
