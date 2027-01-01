# © Artur Czarnecki. All rights reserved.

"""SFP-S7-07: the synthetic replica keeps schema and distributions and discloses nothing of the source."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.intake import (
    CellValue,
    Column,
    DataRecord,
    DataSet,
    DataTable,
    ExportRefused,
    ExportSource,
    FieldClassificationRecord,
    FieldDeclaration,
    IntakeRefusalCode,
    IntakeRefused,
    Replica,
    SourcePointer,
    check_replica,
    classify,
    make_replica,
)
from agents.scenario_factory.tests.intake import test_dataplane as dataplane

from .support import upload

COLUMNS = (
    Column("region", "TEXT"),
    Column("status", "TEXT"),
    Column("priority", "TEXT"),
    Column("amount", "DECIMAL", ("PLN",)),
    Column("booked", "DATE"),
    Column("remark", "TEXT"),
    Column("currency", "TEXT"),
    Column("owner", "TEXT"),
)
REMARK = "ticket opened after call number"


def _rows(count: int = 200) -> list[list[str]]:
    chance = random.Random(7)
    return [
        [
            chance.choice(["Mazowsze", "Pomorze"]),
            chance.choice(["open", "closed"]),
            chance.choice(["low", "high"]),
            f"{chance.randint(100, 9000)}.{chance.randint(10, 99)}",
            (date(2025, 1, 1) + timedelta(days=chance.randint(0, 300))).isoformat(),
            f"{REMARK} {index}",
            "PLN",
            f"Jan Kowalski {index}",
        ]
        for index in range(count)
    ]


def _dataset(rows: list[list[str]], columns: tuple[Column, ...] = COLUMNS) -> DataSet:
    kinds = {"DECIMAL": "NUMBER", "DATE": "DATE"}
    records = tuple(
        DataRecord(
            SourcePointer("source:ledger", "a" * 64, row=number),
            tuple(
                CellValue(text, kinds.get(column.column_type, "TEXT") if text else "EMPTY")  # type: ignore[arg-type]
                for column, text in zip(columns, row, strict=True)
            ),
        )
        for number, row in enumerate(rows, start=1)
    )
    return DataSet.sealed(
        tenant_id="tenant-alfa",
        workspace_id="workspace-main",
        mission_id="mission:one",
        tables=(DataTable("cases", columns, records),),
        totals=(),
    )


def _classification(data: DataSet, personal: tuple[str, ...] = ("owner",)) -> FieldClassificationRecord:
    person = PrincipalRef(principal_id="owner-1", actor_kind="HUMAN")
    declared = [
        FieldDeclaration(table.name, column.name, "PERSONAL" if column.name in personal else "NOT_PERSONAL", person)
        for table in data.tables
        for column in table.columns
    ]
    return classify(data, declared=declared)


def _made(rows: list[list[str]], **options: object) -> tuple[DataSet, FieldClassificationRecord, Replica]:
    source = _dataset(rows)
    classification = _classification(source)
    return source, classification, make_replica(source, classification, seed=11)


def _column(data: DataSet, name: str) -> list[str]:
    table = data.tables[0]
    position = [column.name for column in table.columns].index(name)
    return [record.values[position].text for record in table.records]


def _refusal(source: DataSet, personal: tuple[str, ...] = ("owner",)) -> ExportRefused:
    with pytest.raises(ExportRefused) as refused:
        make_replica(source, _classification(source, personal), seed=11)
    return refused.value


def test_schema_and_declared_distributions_are_kept_within_the_stated_tolerance() -> None:
    source, classification, replica = _made(_rows())
    made, record = replica.data, replica.record
    assert [(t.name, t.columns, len(t.records)) for t in made.tables] == [("cases", COLUMNS, 200)]
    assert record.tolerance_bp == 500 and record.disclosure_check == "PASSED"
    assert check_replica(source, classification, made) == ()
    for name in ("region", "status", "priority"):
        before = sorted(Counter(_column(source, name)).values())
        after = sorted(Counter(_column(made, name)).values())
        assert all(abs(a - b) * 10_000 <= record.tolerance_bp * 200 for a, b in zip(before, after, strict=True))
    shares = [(c.source_share_bp, c.replica_share_bp) for column in record.tables[0].columns for c in column.classes]
    assert shares and all(abs(a - b) <= record.tolerance_bp for a, b in shares)
    median = sorted(float(text) for text in _column(source, "amount"))[100]
    assert abs(sum(float(text) <= median for text in _column(made, "amount")) - 101) <= 20
    assert made.totals[0].count == 200 and made.totals[0].unit == "PLN"


def test_the_replica_states_that_it_is_synthetic_and_where_it_comes_from_without_values() -> None:
    source, classification, replica = _made(_rows())
    record = replica.record
    assert record.data_label == "SYNTHETIC"
    assert record.source_dataset_digest == source.digest
    assert record.replica_dataset_digest == replica.data.digest
    assert record.schema_digest.startswith("sha256:") and record.verify_digest()
    stated = record.model_dump_json()
    for value in ("Mazowsze", "Pomorze", "closed", "Kowalski", REMARK, _column(source, "amount")[0]):
        assert value not in stated
    assert make_replica(source, classification, seed=11).data == replica.data
    assert make_replica(source, classification, seed=12).data.digest != replica.data.digest


def test_no_source_value_occurs_in_the_replica() -> None:
    source, _, replica = _made(_rows())
    known = {value.text for table in source.tables for row in table.records for value in row.values}
    cells = [value.text for table in replica.data.tables for row in table.records for value in row.values]
    assert not known & set(cells)


def test_a_unique_value_and_identifying_dates_and_amounts_do_not_survive() -> None:
    rows = _rows()
    rows[3][0] = "Wyspa Samotna"
    rows[4][3] = "987654321.55"
    rows[5][4] = "1931-02-03"
    source, classification, replica = _made(rows)
    text = replica.data.tables[0].records
    assert "Samotna" not in repr(text) and "987654321" not in repr(text) and "1931-02-03" not in repr(text)
    assert max(float(value) for value in _column(replica.data, "amount")) < 10_000
    assert min(_column(replica.data, "booked")) > max(_column(source, "booked"))
    assert check_replica(source, classification, replica.data) == ()


def test_a_rare_combination_of_ordinary_values_does_not_occur() -> None:
    rows = _rows()
    wanted = ("Pomorze", "closed", "high")
    for row in rows:
        if tuple(row[:3]) == wanted:
            row[2] = "low"
    rows[0][:3] = list(wanted)
    source, classification, replica = _made(rows)
    made = replica.data
    assert check_replica(source, classification, made) == ()
    # The label of a value is found by its share: build the label triples the source has only once.
    names = ("region", "status", "priority")
    labels = {}
    for name in names:
        ranked = [value for value, _ in Counter(_column(source, name)).most_common()]
        made_ranked = sorted(set(_column(made, name)), key=lambda label: label.rsplit("-", 1)[-1])
        labels[name] = dict(zip(ranked, made_ranked, strict=True))
    forbidden = tuple(labels[name][value] for name, value in zip(names, wanted, strict=True))
    assert forbidden not in set(zip(*(_column(made, name) for name in names), strict=True))


def test_personal_unclassified_constant_and_free_text_columns_keep_nothing() -> None:
    source, classification, replica = _made(_rows())
    treatments = {column.name: column for column in replica.record.tables[0].columns}
    assert treatments["owner"].treatment == "PLACEHOLDER" and treatments["owner"].classes == ()
    assert treatments["remark"].treatment == "TOKEN"
    assert len(set(_column(replica.data, "remark"))) == 200
    assert len(set(_column(replica.data, "currency"))) == 1 and _column(replica.data, "currency")[0] != "PLN"
    rows = _rows()
    for row in rows:
        row[3] = "1500.00"
    constant = _made(rows)[2]
    assert {c.name: c.treatment for c in constant.record.tables[0].columns}["amount"] == "PLACEHOLDER"
    assert "1500.00" not in _column(constant.data, "amount")
    unclassified = make_replica(source, classify(source, declared=_only_region(source)), seed=11)
    kept = {c.name for c in unclassified.record.tables[0].columns if c.treatment != "PLACEHOLDER"}
    assert kept == {"region"}


def _only_region(data: DataSet) -> list[FieldDeclaration]:
    person = PrincipalRef(principal_id="owner-1", actor_kind="HUMAN")
    return [FieldDeclaration(data.tables[0].name, "region", "NOT_PERSONAL", person)]


def test_a_very_small_source_is_refused() -> None:
    refused = _refusal(_dataset(_rows(29)))
    assert refused.code is IntakeRefusalCode.REPLICA_SOURCE_TOO_SMALL
    assert "table 'cases'" in str(refused) and "larger export" in str(refused)


def test_too_rare_a_source_is_refused_instead_of_weakened() -> None:
    nothing_cleared = _refusal(_dataset(_rows()), tuple(column.name for column in COLUMNS))
    assert nothing_cleared.code is IntakeRefusalCode.REPLICA_SOURCE_TOO_RARE
    rows = _rows(30)
    for index in range(4):
        rows[index][0] = f"lonely-{index}"
    assert _refusal(_dataset(rows)).code is IntakeRefusalCode.REPLICA_SOURCE_TOO_RARE
    sparse = _rows(40)
    for row in sparse[3:]:
        row[3] = ""
    refused = _refusal(_dataset(sparse))
    assert refused.code is IntakeRefusalCode.REPLICA_SOURCE_TOO_RARE and "amount" in str(refused)
    assert "lonely" not in str(refused)


def test_a_classification_of_other_data_or_a_changed_data_set_is_refused() -> None:
    source = _dataset(_rows())
    other = _classification(_dataset(_rows(60)))
    changed = replace(source, digest="0" * 64)
    for data, classification in ((source, other), (changed, _classification(source))):
        with pytest.raises(ExportRefused) as refused:
            make_replica(data, classification, seed=11)
        assert refused.value.code is IntakeRefusalCode.REPLICA_SOURCE_INVALID


def _tampered(data: DataSet, column: str, texts: list[str]) -> DataSet:
    table = data.tables[0]
    position = [item.name for item in table.columns].index(column)
    records = tuple(
        replace(
            record,
            values=record.values[:position]
            + (CellValue(text, record.values[position].kind),)
            + record.values[position + 1 :],
        )
        for record, text in zip(table.records, texts, strict=True)
    )
    return replace(data, tables=(replace(table, records=records),))


@pytest.mark.parametrize(
    ("column", "leak", "finding"),
    [
        ("region", "Mazowsze", "a source value"),
        ("owner", "JAN KOWALSKI 0", "a source value"),
        ("region", "somewhere near the lake", "not a synthetic label"),
        ("region", "syn-t1-c1-1", "outside the tolerance"),
        ("region", "syn-t1-c1-9", "a class the source does not have"),
    ],
)
def test_the_check_catches_a_leaking_replica(column: str, leak: str, finding: str) -> None:
    source, classification, replica = _made(_rows())
    texts = _column(replica.data, column)
    texts = [leak] * len(texts) if finding == "outside the tolerance" else [leak, *texts[1:]]
    found = check_replica(source, classification, _tampered(replica.data, column, texts))
    assert any(finding in item for item in found), found
    assert all("Kowalski" not in item and "Mazowsze" not in item for item in found)


def test_the_check_catches_a_source_amount_a_source_date_and_a_missing_row() -> None:
    source, classification, replica = _made(_rows())
    for column in ("amount", "booked"):
        texts = [_column(source, column)[0], *_column(replica.data, column)[1:]]
        found = check_replica(source, classification, _tampered(replica.data, column, texts))
        assert any("a source value" in item for item in found)
    table = replica.data.tables[0]
    short = replace(replica.data, tables=(replace(table, records=table.records[1:]),))
    assert check_replica(source, classification, short)


def test_the_check_catches_a_rare_combination_and_the_generator_result_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    for row in rows:
        if tuple(row[:2]) == ("Pomorze", "closed"):
            row[1] = "open"
    rows[0][:2] = ["Pomorze", "closed"]
    source, classification, replica = _made(rows)
    # The replica with the rare pair planted on every matching row of one side.
    region, status = _column(replica.data, "region"), _column(replica.data, "status")
    pomorze = min(Counter(region), key=lambda label: region.count(label) if label else 0)
    closed = min(Counter(status), key=lambda label: status.count(label))
    planted = [closed if region[index] == pomorze else value for index, value in enumerate(status)]
    found = check_replica(source, classification, _tampered(replica.data, "status", planted))
    assert any("rare combination" in item for item in found), found
    monkeypatch.setattr(
        "agents.scenario_factory.intake.replica.check_replica", lambda *_: ("table 'cases': a source value",)
    )
    with pytest.raises(ExportRefused) as refused:
        make_replica(source, classification, seed=11)
    assert refused.value.code is IntakeRefusalCode.REPLICA_DISCLOSURE


def test_a_replica_of_customer_data_needs_a_still_valid_processing_record(tmp_path: Path) -> None:
    world = dataplane._World(tmp_path)
    world.plane.register(dataplane._REF, dataplane._record())
    body = "region,status\n" + "".join(f"north,{'open' if index % 2 else 'closed'}\n" for index in range(40))
    imported = world.plane.import_exports(
        dataplane._REF,
        environment_class="CUSTOMER_SANDBOX",
        requested=dataplane._REQUESTED,
        sources=[ExportSource(label="orders", format="CSV", upload=upload(body.encode(), source_kind="TEXT"))],
        principal=dataplane._HUMAN,
    )
    cleared = replace(imported, classification=_classification(imported.data, ()))
    assert world.plane.replica(dataplane._REF, cleared, seed=1).record.source_dataset_digest == imported.data.digest
    world.plane.delete(dataplane._REF, principal=dataplane._HUMAN)
    with pytest.raises(IntakeRefused) as closed:
        world.plane.replica(dataplane._REF, cleared, seed=1)
    assert closed.value.code is IntakeRefusalCode.PROCESSING_CLOSED
