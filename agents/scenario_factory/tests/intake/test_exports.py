# © Artur Czarnecki. All rights reserved.

"""SFP-S7-03: each format is ingested with pointers, faults are refused with their place, totals match."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest
from intergrax.integrations.contracts.base import IntegrationDependencyError
from intergrax.integrations.contracts.document_parser import ParsedDocumentFragment

from agents.scenario_factory.intake import (
    ControlTotal,
    ExportControls,
    ExportLimits,
    ExportRefused,
    IntakeRefusalCode,
    IntakeRefused,
)
from agents.scenario_factory.tests.intake.export_samples import (
    ORDERS_CSV,
    ksef,
    patched_xlsx,
    pdf,
    run,
    source,
    ubl,
    xlsx,
)

pytestmark = pytest.mark.unit

_ORDERS = (("order_id", "amount [PLN]", "day"), ("A-1", 1234.56, datetime(2027, 1, 5)), ("A-2", 0.1, None))


def _total(result: object, column: str) -> tuple[str | None, Decimal]:
    found = next(item for item in result.data.totals if item.column == column)  # type: ignore[attr-defined]
    return found.unit, found.total


def _refusal(code: IntakeRefusalCode, *sources: object, **options: object) -> ExportRefused:
    with pytest.raises(ExportRefused) as refused:
        run(*sources, **options)  # type: ignore[arg-type]
    assert refused.value.code is code, str(refused.value)
    return refused.value


def test_csv_records_point_to_their_row_and_totals_are_exact() -> None:
    result = run(source(ORDERS_CSV, "CSV", decimal_separator=","))

    table = result.data.tables[0]
    assert [record.pointer.row for record in table.records] == [2, 3, 5]
    assert table.records[0].pointer.content_digest == result.manifest.sources[0].content_digest
    assert table.column_index("amount") == 3
    assert _total(result, "amount") == ("PLN", Decimal("1234.36"))


def test_csv_formula_cells_stay_text() -> None:
    result = run(source(ORDERS_CSV, "CSV", decimal_separator=","))

    formula = result.data.tables[0].records[2].values[1]
    assert (formula.text, formula.kind) == ("=HYPERLINK(1)", "FORMULA")
    assert result.data.tables[0].columns[1].column_type == "FORMULA"


def test_xlsx_records_point_to_sheet_and_row_and_money_stays_decimal() -> None:
    result = run(source(xlsx(*_ORDERS, sheet="Orders"), "XLSX"))

    table = result.data.tables[0]
    assert table.name == "orders.Orders"
    assert [(record.pointer.sheet, record.pointer.row) for record in table.records] == [("Orders", 2), ("Orders", 3)]
    assert table.records[0].values[2].text == "2027-01-05"
    assert _total(result, "amount") == ("PLN", Decimal("1234.66"))


def test_xlsx_binary_number_spelling_becomes_the_shown_decimal_and_formulas_stay_text() -> None:
    book = xlsx(("amount", "sum"), (1.1, "=SUM(A2:A2)"))
    book = patched_xlsx(book, "xl/worksheets/sheet1.xml", "<v>1.1</v>", "<v>1.1000000000000001</v>")

    row = run(source(book, "XLSX")).data.tables[0].records[0]

    assert row.values[0].text == "1.1"
    assert (row.values[1].text, row.values[1].kind) == ("=SUM(A2:A2)", "FORMULA")


def test_pdf_lines_point_to_their_page() -> None:
    result = run(source(pdf(("invoice 1", "total 10"), ("second page",)), "PDF"))

    records = result.data.tables[0].records
    assert [(item.pointer.page, item.pointer.row) for item in records] == [(1, 1), (1, 2), (2, 1)]
    assert records[2].values[0].text == "second page"


@pytest.mark.parametrize(
    ("content", "line"),
    [
        (ubl("10.10", "0.20", net="10.30"), "/Invoice/InvoiceLine[2]"),
        (ksef("10.10", "0.20", net="10.30"), "/Faktura/Fa/FaWiersz[2]"),
    ],
)
def test_invoice_lines_point_to_their_element_and_add_up(content: bytes, line: str) -> None:
    result = run(source(content, "INVOICE_XML"))

    lines = result.data.table("orders.lines")
    assert lines is not None and lines.records[1].pointer.element == line
    assert _total(result, "net_amount") == ("PLN", Decimal("10.30"))


def test_files_of_one_label_are_one_table() -> None:
    result = run(
        source(ubl("1.00", net="1.00"), "INVOICE_XML"),
        source(ubl("2.00", net="2.00"), "INVOICE_XML", source_id="src-2"),
    )

    lines = result.data.table("orders.lines")
    assert lines is not None
    assert [record.pointer.source_id for record in lines.records] == ["src-1", "src-2"]


def test_the_digest_follows_the_content() -> None:
    first = run(source(ORDERS_CSV, "CSV", decimal_separator=","))
    same = run(source(ORDERS_CSV, "CSV", decimal_separator=","))
    other = run(source(ORDERS_CSV.replace(b"1234,56", b"1234,57"), "CSV", decimal_separator=","))

    assert first.data.digest == same.data.digest != other.data.digest


def test_control_totals_of_the_source_must_match() -> None:
    controls = ExportControls(rows={"orders": 3}, totals=(ControlTotal("orders", "amount", Decimal("1234.36"), "PLN"),))
    run(source(ORDERS_CSV, "CSV", decimal_separator=","), controls=controls)

    for wrong in (
        ExportControls(rows={"orders": 4}),
        ExportControls(totals=(ControlTotal("orders", "amount", Decimal("1234.37"), "PLN"),)),
        ExportControls(totals=(ControlTotal("orders", "amount", Decimal("1234.36"), "EUR"),)),
        ExportControls(totals=(ControlTotal("orders", "missing", Decimal(1), "PLN"),)),
    ):
        _refusal(IntakeRefusalCode.EXPORT_TOTALS, source(ORDERS_CSV, "CSV", decimal_separator=","), controls=wrong)


def test_totals_are_per_stated_currency_and_a_missing_currency_is_refused() -> None:
    controls = ExportControls(currency_columns={"orders": "cur"})
    result = run(source(b"amount,cur\n1.5,PLN\n2,EUR\n", "CSV"), controls=controls)
    assert {(item.unit, item.total) for item in result.data.totals} == {("PLN", Decimal("1.5")), ("EUR", Decimal(2))}

    refused = _refusal(IntakeRefusalCode.EXPORT_TOTALS, source(b"amount,cur\n1.5,\n", "CSV"), controls=controls)
    assert "row 2" in refused.place


def test_invoice_lines_that_do_not_add_up_are_refused() -> None:
    _refusal(IntakeRefusalCode.EXPORT_TOTALS, source(ubl("10.00", net="11.00"), "INVOICE_XML"))
    _refusal(IntakeRefusalCode.EXPORT_TOTALS, source(ksef("10.00", net="11.00"), "INVOICE_XML"))


@pytest.mark.parametrize(
    ("content", "place"),
    [
        (b"a,b\n1,2\n1\n", "row 3"),
        (b'a,b\n1,"2\n', "row"),
        (b"a,a\n1,2\n", "row 1"),
        (b"a,b;c\n1,2\n", "source"),
    ],
)
def test_malformed_csv_is_refused_with_the_place(content: bytes, place: str) -> None:
    refused = _refusal(IntakeRefusalCode.EXPORT_MALFORMED, source(content, "CSV"))
    assert place in refused.place


def test_malformed_xlsx_is_refused_with_the_place() -> None:
    book = xlsx(("a",), (1,))
    broken = patched_xlsx(book, "xl/worksheets/sheet1.xml", "</sheetData>", "")
    assert "sheet1.xml" in _refusal(IntakeRefusalCode.EXPORT_MALFORMED, source(broken, "XLSX")).place

    error = patched_xlsx(book, "xl/worksheets/sheet1.xml", '<c r="A2" t="n"><v>1</v>', '<c r="A2" t="e"><v>#REF!</v>')
    assert "row 2" in _refusal(IntakeRefusalCode.EXPORT_MALFORMED, source(error, "XLSX")).place


def test_truncated_and_scanned_pdf_are_refused() -> None:
    _refusal(IntakeRefusalCode.EXPORT_MALFORMED, source(pdf(("line",))[:60], "PDF"))
    refused = _refusal(IntakeRefusalCode.EXPORT_UNSUPPORTED, source(pdf(("text",), ()), "PDF"))
    assert "page 2" in refused.place


class _ParserDouble:
    """Answers with the given pages or error and remembers where the file was."""

    def __init__(self, answer: Sequence[ParsedDocumentFragment] | Exception, available: bool = True) -> None:
        self.answer, self.available = answer, available
        self.seen: list[Path] = []

    def parser_id(self) -> str:
        return "double"

    def is_available(self) -> bool:
        return self.available

    def parse_file(self, source: str) -> Sequence[ParsedDocumentFragment]:
        assert Path(source).read_bytes().startswith(b"%PDF")
        self.seen.append(Path(source))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _page(number: int, total: int) -> ParsedDocumentFragment:
    return ParsedDocumentFragment(text="line", metadata={"page": number, "total_pages": total})


def _no_module() -> RuntimeError:
    error = RuntimeError("optional group is not installed")
    error.__cause__ = ModuleNotFoundError("langchain_community")
    return error


@pytest.mark.parametrize(
    "parser",
    [
        None,
        _ParserDouble([], available=False),
        _ParserDouble(IntegrationDependencyError("PyMuPDF is missing", integration_name="pymupdf")),
        _ParserDouble(_no_module()),
    ],
)
def test_a_host_without_a_pdf_parser_says_so(parser: _ParserDouble | None) -> None:
    _refusal(IntakeRefusalCode.PARSER_UNAVAILABLE, source(pdf(("line",)), "PDF"), pdf_parser=parser)


@pytest.mark.parametrize("pages", [[], [_page(0, 2)], [_page(0, 2), _page(0, 2)], [_page(1, 2), _page(0, 2)]])
def test_a_page_the_parser_left_out_is_not_passed_over(pages: list[ParsedDocumentFragment]) -> None:
    _refusal(IntakeRefusalCode.EXPORT_MALFORMED, source(pdf(("a",), ("b",)), "PDF"), pdf_parser=_ParserDouble(pages))


@pytest.mark.parametrize("answer", [[_page(0, 1)], RuntimeError("broken"), OSError("unreadable")])
def test_no_copy_of_the_pdf_stays_on_the_disk(answer: Sequence[ParsedDocumentFragment] | Exception) -> None:
    parser = _ParserDouble(answer)
    sent = source(pdf(("line",)), "PDF")
    if isinstance(answer, Exception):
        refused = _refusal(IntakeRefusalCode.EXPORT_MALFORMED, sent, pdf_parser=parser)
        assert str(parser.seen[0]) not in str(refused)
    else:
        run(sent, pdf_parser=parser)
    assert [path.parent.exists() for path in parser.seen] == [False]


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"<Invoice><cbc:ID></Invoice>", IntakeRefusalCode.EXPORT_MALFORMED),
        (b"<Order/>", IntakeRefusalCode.EXPORT_UNSUPPORTED),
        (ksef("1", net="1", kind="KOR"), IntakeRefusalCode.EXPORT_UNSUPPORTED),
        (ubl("1.00", net="1.00", line_currency="EUR"), IntakeRefusalCode.EXPORT_MALFORMED),
        (ubl("1.00", net="NaN"), IntakeRefusalCode.EXPORT_MALFORMED),
        (b'<!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><a>&x;</a>', IntakeRefusalCode.EXPORT_UNSUPPORTED),
        (
            b'<!DOCTYPE a [<!ENTITY x "xxxxxxxxxx"><!ENTITY y "&x;&x;&x;&x;">]><a>&y;</a>',
            IntakeRefusalCode.EXPORT_UNSUPPORTED,
        ),
        (b"<a>" * 60 + b"</a>" * 60, IntakeRefusalCode.EXPORT_LIMIT),
    ],
)
def test_hostile_and_malformed_xml_is_refused(content: bytes, code: IntakeRefusalCode) -> None:
    _refusal(code, source(content, "INVOICE_XML"))


def test_oversized_files_are_refused_with_the_place() -> None:
    limits = ExportLimits(max_rows=1, max_columns=2, max_cell_chars=5, max_pages=1, max_sheets=1)

    assert "row 3" in _refusal(IntakeRefusalCode.EXPORT_LIMIT, source(b"a\n1\n2\n", "CSV"), limits=limits).place
    _refusal(IntakeRefusalCode.EXPORT_LIMIT, source(b"a,b,c\n1,2,3\n", "CSV"), limits=limits)
    _refusal(IntakeRefusalCode.EXPORT_LIMIT, source(b"a\n123456\n", "CSV"), limits=limits)
    _refusal(IntakeRefusalCode.EXPORT_LIMIT, source(xlsx(("a",), (1,), (2,)), "XLSX"), limits=limits)
    _refusal(IntakeRefusalCode.EXPORT_LIMIT, source(pdf(("a",), ("b",)), "PDF"), limits=limits)
    with pytest.raises(IntakeRefused) as refused:
        run(source(b"a\n" + b"1\n" * (6 * 1024 * 1024), "CSV"))
    assert refused.value.code is IntakeRefusalCode.SIZE_LIMIT and "upload 1" in str(refused.value)


def test_secrets_and_the_wrong_kind_stop_the_import() -> None:
    secret = b"a,b\npassword,Zq8!vN3#kLp0\npassword=Zq8!vN3#kLp0,1\n"
    assert "SECRET" in str(_refusal(IntakeRefusalCode.EXPORT_SCREENING, source(secret, "CSV")))
    _refusal(IntakeRefusalCode.EXPORT_SCREENING, source(xlsx(("a",)), "CSV"))
