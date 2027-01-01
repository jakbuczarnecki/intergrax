# © Artur Czarnecki. All rights reserved.

"""Text PDF exports: one record per text line of a page. Tables are not reconstructed.

The PDF is parsed by the platform: a :class:`DocumentParser` of the integration catalog that the
host supplies. A page without a text layer (a scan) is refused: nothing read here comes from a picture.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from intergrax.integrations.contracts.base import IntegrationDependencyError
from intergrax.integrations.contracts.document_parser import DocumentParser, ParsedDocumentFragment

from .dataset import CellValue, DataRecord, DataTable, SourcePointer
from .errors import ExportRefused, IntakeRefusalCode
from .tabular import ExportLimits, build_table, limit_refusal, malformed

_END_MARK = b"%%EOF"
_TAIL_BYTES = 1024


def _unavailable(place: str) -> ExportRefused:
    return ExportRefused(
        IntakeRefusalCode.PARSER_UNAVAILABLE,
        what="this host has no working PDF parser",
        place=place,
        action="configure a document parser of the platform or export as CSV or XLSX",
    )


def _parse(content: bytes, parser: DocumentParser, place: str) -> Sequence[ParsedDocumentFragment]:
    """The platform parser reads a file, so a private copy exists for the time of this call only."""
    with tempfile.TemporaryDirectory(prefix="sfx-pdf-") as folder:
        path = Path(folder) / "export.pdf"
        path.write_bytes(content)
        try:
            return parser.parse_file(str(path))
        except IntegrationDependencyError as exc:
            raise _unavailable(place) from exc
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            if isinstance(exc.__cause__, ImportError):
                raise _unavailable(place) from exc
            raise malformed("the PDF cannot be read", place, "export again without a password") from exc


def read_pdf(
    content: bytes, *, table: str, source_id: str, digest: str, limits: ExportLimits, parser: DocumentParser | None
) -> DataTable:
    place = f"source {source_id!r}"
    if parser is None or not parser.is_available():
        raise _unavailable(place)
    # A parser may repair a cut file and return fewer pages without a word.
    if _END_MARK not in content[-_TAIL_BYTES:]:
        raise malformed("the PDF is cut off", place)
    pages = _parse(content, parser, place)
    if not pages:
        raise malformed("the PDF has no readable pages", place)
    if len(pages) > limits.max_pages:
        raise limit_refusal("too many pages", place)
    records: list[DataRecord] = []
    for page_number, page in enumerate(pages, start=1):
        if page.metadata.get("page") != page_number - 1 or page.metadata.get("total_pages") != len(pages):
            raise malformed("the parser did not return every page", f"{place}, page {page_number}")
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        if not lines:
            raise ExportRefused(
                IntakeRefusalCode.EXPORT_UNSUPPORTED,
                what="a page has no text layer",
                place=f"{place}, page {page_number}",
                action="export a text PDF, CSV or XLSX; scans are not read",
            )
        for row, line in enumerate(lines, start=1):
            if len(line) > limits.max_cell_chars:
                raise limit_refusal("a line is too long", f"{place}, page {page_number}")
            if len(records) >= limits.max_rows:
                raise limit_refusal("too many lines", f"{place}, page {page_number}")
            pointer = SourcePointer(source_id, digest, page=page_number, row=row)
            records.append(DataRecord(pointer, (CellValue(line),)))
    return build_table(f"{table}.pages", (("text", ()),), records)
