# © Artur Czarnecki. All rights reserved.

"""Synthetic customer exports built in memory, and the helper that imports them (tests only)."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime

import openpyxl
from intergrax.integrations.contracts.document_parser import DocumentParser
from intergrax.integrations.providers.document_parser.pymupdf.bundle import create_pymupdf_document_parser

from agents.scenario_factory.intake import (
    ExportControls,
    ExportImport,
    ExportLimits,
    ExportSource,
    IntakeScope,
    SourceIntakeService,
    import_exports,
)
from agents.scenario_factory.tests.intake.support import SCOPE, MarkerScannerDouble, content_store, upload

ORDERS_CSV = (
    b"order_id;customer;order_date;amount [PLN]\n"
    b"A-1;Alfa;2027-01-05;1234,56\n"
    b"A-2;Beta;2027-02-07;0,10\n"
    b"\n"
    b"A-3;=HYPERLINK(1);2027-03-09;-0,30\n"
)

#: The real parser of the platform (declared extra ``parsing-pdf``).
PDF_PARSER: DocumentParser = create_pymupdf_document_parser()

_KIND = {"CSV": "CSV", "XLSX": "OTHER", "PDF": "PDF", "INVOICE_XML": "TEXT"}


def source(
    content: bytes, fmt: str, *, label: str = "orders", source_id: str = "src-1", **options: object
) -> ExportSource:
    sent = upload(content, source_id=source_id, source_kind=_KIND[fmt])
    return ExportSource(label=label, format=fmt, upload=sent, **options)  # type: ignore[arg-type]


def run(
    *sources: ExportSource,
    controls: ExportControls | None = None,
    limits: ExportLimits | None = None,
    scope: IntakeScope = SCOPE,
    pdf_parser: DocumentParser | None = PDF_PARSER,
) -> ExportImport:
    service = SourceIntakeService(content_store=content_store(), scanner=MarkerScannerDouble())
    return import_exports(
        service,
        authorized=scope,
        requested=scope,
        sources=sources,
        controls=controls,
        limits=limits,
        pdf_parser=pdf_parser,
    )


def xlsx(*rows: tuple[object, ...], sheet: str = "Sheet1") -> bytes:
    book = openpyxl.Workbook()
    page = book.worksheets[0]
    page.title = sheet
    for row in rows:
        page.append(list(row))
    for cells in page.iter_rows():
        for cell in cells:
            if isinstance(cell.value, datetime):
                cell.number_format = "yyyy-mm-dd"
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def patched_xlsx(content: bytes, part: str, old: str, new: str) -> bytes:
    """The same package with one text of one part replaced."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(content)) as given, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as made:
        for name in given.namelist():
            body = given.read(name)
            if name == part:
                assert old.encode() in body
                body = body.replace(old.encode(), new.encode())
            made.writestr(name, body)
    return buffer.getvalue()


def pdf(*pages: tuple[str, ...]) -> bytes:
    """A small text PDF, one list of lines per page."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * index} 0 R" for index in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, lines in enumerate(pages):
        stream = "BT /F1 12 Tf 72 720 Td " + " ".join(f"({line}) Tj 0 -14 Td" for line in lines) + " ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * index} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return bytes(out)


def ubl(*amounts: str, net: str, currency: str = "PLN", line_currency: str = "PLN") -> bytes:
    lines = "".join(
        f"<cac:InvoiceLine><cbc:ID>{index}</cbc:ID>"
        f'<cbc:InvoicedQuantity unitCode="C62">2</cbc:InvoicedQuantity>'
        f'<cbc:LineExtensionAmount currencyID="{line_currency}">{amount}</cbc:LineExtensionAmount>'
        f"<cac:Item><cbc:Name>item {index}</cbc:Name></cac:Item></cac:InvoiceLine>"
        for index, amount in enumerate(amounts, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2" '
        'xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2" '
        'xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">'
        "<cbc:ID>FV/1</cbc:ID><cbc:IssueDate>2027-01-10</cbc:IssueDate>"
        f"<cbc:DocumentCurrencyCode>{currency}</cbc:DocumentCurrencyCode>"
        f'<cac:LegalMonetaryTotal><cbc:LineExtensionAmount currencyID="{currency}">{net}</cbc:LineExtensionAmount>'
        f'<cbc:PayableAmount currencyID="{currency}">{net}</cbc:PayableAmount></cac:LegalMonetaryTotal>'
        f"{lines}</Invoice>"
    ).encode()


def ksef(*amounts: str, net: str, kind: str = "VAT") -> bytes:
    lines = "".join(
        f"<FaWiersz><NrWierszaFa>{index}</NrWierszaFa><P_7>usluga {index}</P_7><P_8A>szt</P_8A><P_8B>1</P_8B>"
        f"<P_9A>{amount}</P_9A><P_11>{amount}</P_11></FaWiersz>"
        for index, amount in enumerate(amounts, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Faktura xmlns="http://crd.gov.pl/wzor/2023/06/29/12648/">'
        f"<Fa><KodWaluty>PLN</KodWaluty><P_1>2027-01-10</P_1><P_2>FA/7</P_2><P_13_1>{net}</P_13_1>"
        f"<P_15>{net}</P_15><RodzajFaktury>{kind}</RodzajFaktury>{lines}</Fa></Faktura>"
    ).encode()
