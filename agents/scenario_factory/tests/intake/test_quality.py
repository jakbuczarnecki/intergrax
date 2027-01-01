# © Artur Czarnecki. All rights reserved.

"""SFP-S7-06: a profile below a declared threshold blocks diagnosis; nothing unmeasured passes."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.intake import DataSet
from agents.scenario_factory.intake.quality import (
    DiagnosisBlocked,
    DiagnosisRefusalCode,
    profile_data,
    require_diagnosable,
)
from agents.scenario_factory.intake.quality_contracts import (
    CompletenessThreshold,
    DataQualityProfile,
    DuplicateThreshold,
    JoinThreshold,
    PeriodThreshold,
    QualityMeasurement,
    QualityThresholds,
)
from agents.scenario_factory.tests.intake.export_samples import run, source

pytestmark = pytest.mark.unit

_ORDERS = b"order_id,customer_id,order_date\nA-1,C-1,2027-01-05\nA-2,C-2,2027-02-06\nA-2,C-9,2027-02-07\n"
_CUSTOMERS = b"customer_id,name\nC-1,Alfa-Secret\nC-2,\n"


def _data(orders: bytes = _ORDERS) -> DataSet:
    return run(
        source(orders, "CSV", label="orders"), source(_CUSTOMERS, "CSV", label="customers", source_id="src-2")
    ).data


def _profile(thresholds: QualityThresholds, data: DataSet | None = None) -> DataQualityProfile:
    return profile_data(
        data or _data(),
        thresholds,
        work_item_id="wi-1",
        scenario_id="scn-1",
        version=1,
        created_at="2027-01-01T00:00:00Z",
        created_by=c.PrincipalRef(principal_id="sfx-factory", actor_kind="SYSTEM"),
    )


def _thresholds(**limits: Any) -> QualityThresholds:
    return QualityThresholds(**limits)


def _value(profile: DataQualityProfile, dimension: str, subject: str | None) -> QualityMeasurement:
    return next(m for m in profile.measurements if (m.dimension, m.subject) == (dimension, subject))


def _full(**changed: int) -> QualityThresholds:
    limits = {"completeness": 5000, "duplicates": 3334, "join": 6666, "period": 6666, **changed}
    return _thresholds(
        completeness=(CompletenessThreshold(table="customers", column="name", minimum_bp=limits["completeness"]),),
        duplicates=(DuplicateThreshold(table="orders", key_columns=("order_id",), maximum_bp=limits["duplicates"]),),
        joins=(
            JoinThreshold(
                table="orders",
                column="customer_id",
                to_table="customers",
                to_column="customer_id",
                minimum_bp=limits["join"],
            ),
        ),
        periods=(
            PeriodThreshold(
                table="orders", column="order_date", start="2027-01-01", end="2027-03-31", minimum_bp=limits["period"]
            ),
        ),
    )


def _blocked(profile: DataQualityProfile, data: DataSet) -> DiagnosisBlocked:
    with pytest.raises(DiagnosisBlocked) as blocked:
        require_diagnosable(profile, data)
    return blocked.value


def test_the_profile_measures_the_four_dimensions_and_is_bound_to_the_data_digest() -> None:
    data = _data()

    profile = _profile(_full(), data)

    assert profile.dataset_digest == data.digest
    assert _value(profile, "COMPLETENESS", "customers.name").value_bp == 5000
    assert _value(profile, "DUPLICATE_ROWS", "orders").value_bp == 0
    assert _value(profile, "KEY_DUPLICATES", "orders.order_id").value_bp == 3334
    assert _value(profile, "JOINABILITY", "orders.customer_id -> customers.customer_id").value_bp == 6666
    assert _value(profile, "PERIOD_COVERAGE", "orders.order_date 2027-01-01..2027-03-31").value_bp == 6666
    require_diagnosable(profile, data)
    assert b"Alfa-Secret" not in profile.model_dump_json().encode()


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"completeness": 5001}, "COMPLETENESS of customers.name is 5000 bp"),
        ({"duplicates": 3333}, "KEY_DUPLICATES of orders.order_id is 3334 bp, above"),
        ({"join": 6667}, "JOINABILITY of orders.customer_id"),
        ({"period": 6667}, "PERIOD_COVERAGE of orders.order_date"),
    ],
)
def test_below_a_declared_threshold_diagnosis_is_blocked_with_the_reason(changed: dict[str, int], reason: str) -> None:
    data = _data()

    blocked = _blocked(_profile(_full(**changed), data), data)

    assert blocked.code is DiagnosisRefusalCode.BELOW_THRESHOLD
    assert len(blocked.reasons) == 1
    assert reason in blocked.reasons[0]


def test_a_value_that_was_not_measured_is_reported_so_and_never_passes() -> None:
    data = _data(b"order_id,customer_id,order_date\nA-1,C-1,05.01.2027\n")
    thresholds = _thresholds(
        completeness=(CompletenessThreshold(table="orders", column="amount", minimum_bp=0),),
        periods=(
            PeriodThreshold(table="orders", column="order_date", start="2027-01-01", end="2027-01-31", minimum_bp=0),
        ),
    )

    profile = _profile(thresholds, data)

    for item in (
        _value(profile, "COMPLETENESS", "orders.amount"),
        _value(profile, "PERIOD_COVERAGE", "orders.order_date 2027-01-01..2027-01-31"),
        _value(profile, "JOINABILITY", None),
        _value(profile, "KEY_DUPLICATES", None),
    ):
        assert (item.status, item.value_bp) == ("NOT_MEASURED", None)
        assert item.not_measured_reason
    blocked = _blocked(profile, data)
    assert len(blocked.reasons) == 2
    assert all("was not measured" in reason for reason in blocked.reasons)


def test_a_table_without_rows_is_not_measured() -> None:
    data = _data(b"order_id,customer_id,order_date\n")

    profile = _profile(_thresholds(), data)

    assert _value(profile, "COMPLETENESS", "orders.order_id").status == "NOT_MEASURED"


def test_a_measurement_cannot_claim_a_number_and_not_measured_at_once() -> None:
    with pytest.raises(ValidationError):
        QualityMeasurement(
            dimension="COMPLETENESS",
            subject="t.c",
            status="NOT_MEASURED",
            value_bp=10_000,
            not_measured_reason="x",
            threshold_bp=None,
        )


def test_without_a_declared_threshold_there_is_no_diagnosis() -> None:
    data = _data()

    assert _blocked(_profile(_thresholds(), data), data).code is DiagnosisRefusalCode.NO_THRESHOLDS


def test_a_profile_of_other_data_or_with_altered_values_is_refused() -> None:
    profile = _profile(_full())
    changed = _data(_ORDERS + b"A-3,C-1,2027-03-01\n")
    assert _blocked(profile, changed).code is DiagnosisRefusalCode.STALE_PROFILE

    data = _data()
    strict = _profile(_full(join=10_000), data)
    forged = strict.model_copy(update={"measurements": _profile(_full(), data).measurements})
    forged = forged.model_copy(update={"canonical_digest": canonical_digest(forged)})
    assert _blocked(forged, data).code is DiagnosisRefusalCode.STALE_PROFILE


def test_two_limits_on_one_subject_are_refused() -> None:
    limit = CompletenessThreshold(table="orders", column="order_id", minimum_bp=1)

    with pytest.raises(ValidationError):
        _thresholds(completeness=(limit, limit.model_copy(update={"minimum_bp": 0})))
