# © Artur Czarnecki. All rights reserved.

"""Text PDF exports: one record per text line of a page. Tables are not reconstructed.

A page without a text layer (a scan) is refused: nothing reads images here.
"""

from __future__ import annotations

import io
import zlib

from .dataset import CellValue, DataRecord, DataTable, SourcePointer
from .errors import ExportRefused, IntakeRefusalCode
from .tabular import ExportLimits, build_table, limit_refusal, malformed


def read_pdf(content: bytes, *, table: str, source_id: str, digest: str, limits: ExportLimits) -> DataTable:
    place = f"source {source_id!r}"
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as exc:
        raise ExportRefused(
            IntakeRefusalCode.PARSER_UNAVAILABLE,
            what="no PDF parser is installed",
            place=place,
            action="install the PDF parser or export as CSV or XLSX",
        ) from exc
    records: list[DataRecord] = []
    page_number = 0
    try:
        reader = PdfReader(io.BytesIO(content), strict=True)
        if reader.is_encrypted:
            raise malformed("the PDF is encrypted", place, "export without a password")
        if len(reader.pages) > limits.max_pages:
            raise limit_refusal("too many pages", place)
        for page_number, page in enumerate(reader.pages, start=1):
            lines = [line.strip() for line in page.extract_text().splitlines() if line.strip()]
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
    except (PyPdfError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, zlib.error) as exc:
        raise malformed("the PDF is damaged", f"{place}, page {page_number or 1}") from exc
    if not records:
        raise malformed("the PDF has no pages", place)
    return build_table(f"{table}.pages", (("text", ()),), records)
