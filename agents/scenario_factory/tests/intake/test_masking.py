# © Artur Czarnecki. All rights reserved.

"""SFP-S7-04: no unmasked personal field reaches a model, a log or a report; unclassified is personal."""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path
from typing import Literal

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.discovery.assumptions import assist_turn
from agents.scenario_factory.discovery.interview import next_question, start_discovery
from agents.scenario_factory.intake.classification import (
    FieldClassificationRecord,
    FieldDeclaration,
    LabelledField,
    classify,
    measure_detection,
)
from agents.scenario_factory.intake.dataset import CellValue, Column, DataRecord, DataSet, DataTable, SourcePointer
from agents.scenario_factory.intake.errors import IntakeRefused
from agents.scenario_factory.intake.masking import MASK, Masker, masked_logger, masking
from agents.scenario_factory.intake.patterns import holds_personal_pattern
from agents.scenario_factory.intake.processing_contracts import FieldPermission
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.discovery.conftest import HUMAN, NOW, ScriptedLLM, build_problem

pytestmark = pytest.mark.unit

_NAME = "Zofia Testowa"
_MAIL = "zofia.testowa@example.com"
_NOTE = "lives next to the blue bakery"
_ORDER = "ORD-77"
_PERSONAL = (_NAME, _MAIL, _NOTE)
_ROOT = Path(__file__).resolve().parents[2]


def _data(columns: dict[str, str] | None = None) -> DataSet:
    cells = columns or {"client": _NAME, "contact": _MAIL, "remark": _NOTE, "order_ref": _ORDER}
    table = DataTable(
        name="orders",
        columns=tuple(Column(name=name, column_type="TEXT") for name in cells),
        records=(
            DataRecord(
                pointer=SourcePointer(source_id="src-1", content_digest="sha256:" + "0" * 64, row=2),
                values=tuple(CellValue(text) for text in cells.values()),
            ),
        ),
    )
    return DataSet.sealed(tenant_id="tenant-a", workspace_id="ws-a", mission_id="m-1", tables=(table,), totals=())


def _declared(column: str, field_class: str, actor_kind: Literal["HUMAN", "AGENT"] = "HUMAN") -> FieldDeclaration:
    person = c.PrincipalRef(principal_id="user-1", actor_kind=actor_kind)
    return FieldDeclaration("orders", column, field_class, person)  # type: ignore[arg-type]


def _classified(data: DataSet) -> FieldClassificationRecord:
    return classify(data, [_declared("order_ref", "NOT_PERSONAL")])


def _masker(data: DataSet | None = None, *permissions: FieldPermission) -> Masker:
    data = data or _data()
    return Masker.from_data(data, _classified(data), permissions)


def _clean(text: str) -> None:
    assert [value for value in _PERSONAL if value.casefold() in text.casefold()] == []


def test_a_field_nobody_cleared_is_personal() -> None:
    data = _data()
    record = _classified(data)

    assert {item.column: item.field_class for item in record.fields} == {
        "client": "UNCLASSIFIED",
        "contact": "PERSONAL",
        "remark": "UNCLASSIFIED",
        "order_ref": "NOT_PERSONAL",
    }
    assert record.is_personal("orders", "client") and record.is_personal("orders", "never-seen")
    assert not record.is_personal("orders", "order_ref")
    assert record.dataset_digest == data.digest
    assert record.verify_digest() is record


def test_only_a_person_clears_a_field_and_a_detected_one_is_not_cleared() -> None:
    data = _data()

    assert classify(data, [_declared("contact", "NOT_PERSONAL")]).is_personal("orders", "contact")
    with pytest.raises(IntakeRefused, match="only a person"):
        classify(data, [_declared("client", "NOT_PERSONAL", actor_kind="AGENT")])
    with pytest.raises(IntakeRefused, match="unknown field"):
        classify(data, [_declared("nothing", "NOT_PERSONAL")])


def test_the_model_input_holds_no_personal_field() -> None:
    llm = ScriptedLLM()
    problem = build_problem(problem_text_untrusted=f"{_NAME} ({_MAIL.upper()}) says: {_NOTE}. Order {_ORDER}.")
    scope = SfxScope("tenant-a", "ws-a")
    record = start_discovery(scope, problem, artifact_id="discovery-1", created_by=HUMAN, created_at=NOW)
    question = next_question(scope, problem, record)
    assert question is not None

    with masking(_masker()):
        assist_turn(llm, problem, question, f"Call {_NAME.lower()} at +48 600 123 456 about {_ORDER}")

    sent = "\n".join(str(message.content) for message in llm.calls[0])
    _clean(sent)
    assert "600 123 456" not in sent
    assert MASK in sent and _ORDER in sent


def test_the_model_input_masks_shapes_without_a_bound_masker() -> None:
    llm = ScriptedLLM()
    problem = build_problem()
    scope = SfxScope("tenant-a", "ws-a")
    record = start_discovery(scope, problem, artifact_id="discovery-1", created_by=HUMAN, created_at=NOW)
    question = next_question(scope, problem, record)
    assert question is not None

    assist_turn(llm, problem, question, f"write to {_MAIL}, id 02070803628")

    sent = str(llm.calls[0][-1].content)
    assert _MAIL not in sent and "02070803628" not in sent


def test_logs_hold_no_personal_field(caplog: pytest.LogCaptureFixture) -> None:
    logger = masked_logger("agents.scenario_factory.tests.masking")
    caplog.set_level(logging.DEBUG)

    with masking(_masker()):
        logger.warning("refused row of %s: %s", _NAME, {"mail": _MAIL})
        logger.info(f"note: {_NOTE}")
        try:
            raise ValueError(f"bad value {_NAME}")
        except ValueError:
            logger.exception("row %d failed", 2)

    formatted = logging.Formatter().format
    _clean("\n".join(formatted(record) for record in caplog.records))
    _clean(caplog.text)
    assert "row 2 failed" in caplog.text and "ValueError" in caplog.text


def test_only_the_processing_record_lifts_the_masking_for_its_use() -> None:
    permission = FieldPermission(table="orders", column="contact", uses=("REPORT",))
    masker = _masker(None, permission)

    assert masker.mask(_MAIL, "REPORT") == _MAIL
    assert (masker.mask(_MAIL, "LOG"), masker.mask(_MAIL, "MODEL_CALL")) == (MASK, MASK)
    assert masker.mask("other@example.com", "REPORT") == MASK


def test_a_permitted_value_that_also_stands_in_a_withheld_field_stays_withheld() -> None:
    data = _data({"client": _NAME, "payer": _NAME, "order_ref": _ORDER})
    masker = _masker(data, FieldPermission(table="orders", column="client", uses=("REPORT",)))

    assert masker.mask(_NAME, "REPORT") == MASK


def test_a_classification_of_other_data_is_refused() -> None:
    with pytest.raises(IntakeRefused, match="another data set"):
        Masker.from_data(_data({"client": "someone"}), _classified(_data()))


@pytest.mark.parametrize("unit", ["a", "a@", "a.", "1 ", "+1 ", "PL12 ", "123-", "x@y."])
def test_long_hostile_text_is_masked_in_linear_time(unit: str) -> None:
    assert _masker().mask(unit * (200_000 // len(unit)), "LOG")


_LABELLED = (
    LabelledField("email", ("anna@example.com",), True),
    LabelledField("telefon", ("+48 600 123 456",), True),
    LabelledField("customer_name", ("Anna Testowa",), True),
    LabelledField("konto", ("PL61 1090 1014 0000 0712 1981 2874",), True),
    LabelledField("pesel", ("02070803628",), True),
    LabelledField("kontrahent", ("Anna Testowa",), True),
    LabelledField("uwagi", ("neighbour of the blue bakery",), True),
    LabelledField("amount", ("10.50",), False),
    LabelledField("order_ref", ("ORD-1",), False),
    LabelledField("serial", ("12345678901",), False),
)


def test_detection_quality_is_measured_with_its_misses() -> None:
    quality = measure_detection(_LABELLED)

    assert (quality.fields, quality.personal, quality.detected) == (10, 7, 5)
    assert quality.missed == ("kontrahent", "uwagi")
    assert quality.false_alarms == ("serial",)
    with pytest.raises(IntakeRefused, match="not measured"):
        measure_detection(_LABELLED[-3:])


def test_free_text_without_a_shape_is_not_found() -> None:
    # The known limit without a data set: a name or an address is not recognised by its shape.
    assert not holds_personal_pattern("Anna Testowa, Long Street 4, born on the first of May")


def _calls(name: str) -> list[str]:
    found = []
    for path in _ROOT.rglob("*.py"):
        relative = path.relative_to(_ROOT).as_posix()
        if relative.startswith("tests/"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == name:
                found.append(relative)
    return sorted(set(found))


def test_there_is_one_model_boundary_and_one_way_to_a_logger() -> None:
    # The connection test of a model asks one fixed question and is given no data to mask.
    assert _calls("generate_messages") == ["discovery/assumptions.py", "model_configuration/platform.py"]
    connection_test = (_ROOT / "model_configuration/platform.py").read_text(encoding="utf-8")
    assert connection_test.count("ChatMessage(") == 1
    assert 'ChatMessage(role="user", content=_TEST_QUESTION)' in connection_test
    # The command line only sets up the platform log; it writes no record through it.
    # The connection only puts a filter on the loggers of the HTTP library; it writes no record either.
    assert _calls("getLogger") == ["cli/main.py", "execution/connection_http.py", "intake/masking.py"]
    connection = (_ROOT / "execution/connection_http.py").read_text(encoding="utf-8")
    assert set(re.findall(r"\blogger\.(\w+)", connection)) == {"addFilter", "removeFilter"}
