# © Artur Czarnecki. All rights reserved.

"""Deterministic single-page PDF of text lines, with Polish letters; no dependency, no clock."""

from __future__ import annotations

from collections.abc import Sequence

_GLYPHS = {
    "Ą": "Aogonek", "Ć": "Cacute", "Ę": "Eogonek", "Ł": "Lslash", "Ń": "Nacute",
    "Ó": "Oacute", "Ś": "Sacute", "Ź": "Zacute", "Ż": "Zdotaccent", "ą": "aogonek",
    "ć": "cacute", "ę": "eogonek", "ł": "lslash", "ń": "nacute", "ó": "oacute",
    "ś": "sacute", "ź": "zacute", "ż": "zdotaccent",
}  # fmt: skip
_CODES = {char: 128 + index for index, char in enumerate(_GLYPHS)}


def _encode(text: str) -> bytes:
    out = bytearray()
    for char in text:
        code = _CODES.get(char, ord(char))
        if char not in _CODES and not 32 <= code <= 126:
            raise ValueError(f"character {char!r} is outside the fixture alphabet")
        if char in "()\\":
            out.append(ord("\\"))
        out.append(code)
    return bytes(out)


def _to_unicode() -> bytes:
    pairs = [(code, code) for code in range(32, 127)]
    pairs += [(code, ord(char)) for char, code in _CODES.items()]
    blocks = []
    for start in range(0, len(pairs), 100):
        chunk = pairs[start : start + 100]
        rows = "".join(f"<{code:02X}> <{point:04X}>\n" for code, point in chunk)
        blocks.append(f"{len(chunk)} beginbfchar\n{rows}endbfchar\n")
    return (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CMapName /Fixture def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        + "".join(blocks)
        + "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")


def _stream(content: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content)


def render_pdf(lines: Sequence[tuple[int, int, str]]) -> bytes:
    """``(x, y, text)`` in points on an A4 page. Equal input gives equal bytes."""
    text = b"".join(b"BT /F1 10 Tf %d %d Td (%s) Tj ET\n" % (x, y, _encode(value)) for x, y, value in lines)
    differences = " ".join(f"/{name}" for name in _GLYPHS.values())
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        _stream(text),
        (
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R /Encoding "
            f"<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [128 {differences}] >> >>"
        ).encode("ascii"),
        _stream(_to_unicode()),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start)
    return bytes(out)
