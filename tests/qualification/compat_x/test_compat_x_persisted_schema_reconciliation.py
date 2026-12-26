# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P27: every persisted-schema detector finding is assessed by its exact (module_path, class_name)."""

from __future__ import annotations

import dataclasses
from functools import cache

import pytest
from tests.qualification.compat_x._compat_x_closed_world import build_closed_world_report
from tests.qualification.compat_x._compat_x_persisted_schema_reconciliation import (
    EXPECTED_OPEN_BLOCKER_KEYS,
    NOT_A_PERSISTED_SCHEMA,
    OPEN_BLOCKER,
    OPEN_BLOCKER_KEYS,
    PERSISTED_SCHEMA_FINDING_RECONCILIATION,
    PERSISTED_WITHOUT_VERSION_FINDING_COUNT,
    RECONCILED_KEYS,
    live_finding_keys,
    reconciliation_violations,
)

_SC = "intergrax/runtime/adaptive/agent_design_search/search_controller.py"
_SIX_NAMED = (
    "ArmMeasurement",
    "AdasAccountingSettings",
    "AdasEconomicsSettings",
    "AdasAdmissionContext",
    "AdasSelectionSettings",
    "AdasPublicationSettings",
)
_SIX_OLDER = (
    ("intergrax/agent_distribution/agent_contract_authority.py", "AgentPackageContractAuthorityService"),
    ("intergrax/agent_distribution/agent_contract_authority.py", "PackageAgentContractAuthorityError"),
    ("intergrax/agent_distribution/runtime_revision_service.py", "RuntimeRevisionService"),
    ("intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py", "SQLiteProviderInvocationStore"),
    (
        "intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py",
        "DocumentStoreSuspendedExecutionOperationStore",
    ),
    ("intergrax/runtime/nexus/orchestration/long_running_bridge.py", "RuntimeEventPublisher"),
)


@cache
def _live() -> tuple[tuple[str, str], ...]:
    return live_finding_keys(build_closed_world_report().raw_candidates)


def test_the_live_findings_equal_the_reconciliation_table() -> None:
    assert reconciliation_violations(_live()) == []
    assert set(_live()) == {row.key for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION}


def test_the_pinned_count_is_derived_from_the_table() -> None:
    assert PERSISTED_WITHOUT_VERSION_FINDING_COUNT == len(PERSISTED_SCHEMA_FINDING_RECONCILIATION) == len(_live())
    assert len(RECONCILED_KEYS) + len(OPEN_BLOCKER_KEYS) == PERSISTED_WITHOUT_VERSION_FINDING_COUNT


def test_a_durable_unversioned_schema_stays_an_open_blocker_not_a_reconciled_row() -> None:
    assert OPEN_BLOCKER_KEYS == EXPECTED_OPEN_BLOCKER_KEYS
    assert {row.assessment for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION} <= {NOT_A_PERSISTED_SCHEMA, OPEN_BLOCKER}
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[0]
    blocker = dataclasses.replace(row, assessment=OPEN_BLOCKER)
    table = (blocker, *PERSISTED_SCHEMA_FINDING_RECONCILIATION[1:])
    assert f"open_blocker:{row.module_path}::{row.class_name}" in reconciliation_violations(_live(), table)


def test_the_six_older_findings_are_assessed_individually() -> None:
    rows = {row.key: row for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION}
    for key in _SIX_OLDER:
        row = rows[key]
        assert row.reason and row.evidence and row.carrier_record and row.carrier_store
        assert row.carrier_version_status


def test_the_six_named_classes_are_not_a_persisted_schema_and_never_called_never_persisted() -> None:
    rows = {row.key: row for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION}
    for name in _SIX_NAMED:
        row = rows[(_SC, name)]
        assert row.assessment == NOT_A_PERSISTED_SCHEMA
        assert row.reason.startswith("not a persisted schema")
        assert row.carrier_version_status.startswith("versioned")
    for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION:
        assert "never persisted" not in row.reason.lower()


# ------------------------------------------------------------------ negatives


def test_negative_one_more_unversioned_class_is_unreconciled() -> None:
    extra = (*_live(), ("intergrax/runtime/adaptive/agent_design_search/new_report.py", "NewReportRecord"))
    assert any(v.startswith("unreconciled_finding:") for v in reconciliation_violations(extra))


def test_negative_a_reconciled_name_in_another_module_is_not_covered() -> None:
    moved = tuple(
        ("intergrax/runtime/other/arm.py", name) if (path, name) == (_SC, "ArmMeasurement") else (path, name)
        for path, name in _live()
    )
    violations = reconciliation_violations(moved)
    assert "unreconciled_finding:intergrax/runtime/other/arm.py::ArmMeasurement" in violations
    assert f"stale_row:{_SC}::ArmMeasurement" in violations


def test_negative_a_swap_at_equal_count_is_red() -> None:
    swapped = (*(k for k in _live() if k != (_SC, "_ArmMeter")), (_SC, "NotInTheTable"))
    assert len(swapped) == len(_live())
    violations = reconciliation_violations(swapped)
    assert f"stale_row:{_SC}::_ArmMeter" in violations
    assert f"unreconciled_finding:{_SC}::NotInTheTable" in violations


def test_negative_a_stale_row_is_red() -> None:
    fewer = tuple(k for k in _live() if k != (_SC, "AdasTrialHistoryPort"))
    assert f"stale_row:{_SC}::AdasTrialHistoryPort" in reconciliation_violations(fewer)


@pytest.mark.parametrize("field", ["reason", "evidence"])
def test_negative_a_row_without_reason_or_evidence_is_red(field: str) -> None:
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[3]
    broken = dataclasses.replace(row, **{field: "" if field == "reason" else ()})
    table = (*PERSISTED_SCHEMA_FINDING_RECONCILIATION[:3], broken, *PERSISTED_SCHEMA_FINDING_RECONCILIATION[4:])
    assert f"missing_reason_or_evidence:{row.module_path}::{row.class_name}" in reconciliation_violations(
        _live(), table
    )


def test_negative_an_evidence_line_that_moved_is_red() -> None:
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[3]
    ref = dataclasses.replace(row.evidence[0], line=row.evidence[0].line + 1)
    broken = dataclasses.replace(row, evidence=(ref, *row.evidence[1:]))
    table = (*PERSISTED_SCHEMA_FINDING_RECONCILIATION[:3], broken, *PERSISTED_SCHEMA_FINDING_RECONCILIATION[4:])
    assert any(v.startswith("evidence_moved:") for v in reconciliation_violations(_live(), table))


@pytest.mark.parametrize(
    "mutation",
    [
        (
            "    parallel_work: int | None\n",
            "    parallel_work: int | None\n\n    def to_dict(self):\n        return asdict(self)\n",
        ),
        (None, "\nPAYLOAD = json.dumps(asdict(ArmMeasurement(1.0, 1)))\n"),
    ],
)
def test_negative_a_reconciled_class_that_starts_being_serialized_is_red(mutation: tuple[str | None, str]) -> None:
    old, new = mutation

    def read(path: str) -> str:
        from tests.qualification.compat_x._compat_x_persisted_schema_reconciliation import _read_repo_source

        source = _read_repo_source(path)
        if path != _SC:
            return source
        if old is None:
            return source + new
        assert old in source
        return source.replace(old, new, 1)

    violations = reconciliation_violations(_live(), read_source=read)
    assert any(v.startswith(f"reconciled_class_serialized:{_SC}::ArmMeasurement") for v in violations)


def _row_tag(row: object) -> str:
    return f"{row.module_path}::{row.class_name}"  # type: ignore[attr-defined]


def test_negative_a_duplicate_row_is_red() -> None:
    table = (*PERSISTED_SCHEMA_FINDING_RECONCILIATION, PERSISTED_SCHEMA_FINDING_RECONCILIATION[0])
    assert f"duplicate_row:{_row_tag(table[0])}" in reconciliation_violations(_live(), table)


def test_negative_a_duplicate_live_finding_is_red() -> None:
    assert "duplicate_live_finding" in reconciliation_violations((*_live(), _live()[0]))


def test_negative_a_bad_kind_is_red() -> None:
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[0]
    table = (dataclasses.replace(row, kind="not_a_kind"), *PERSISTED_SCHEMA_FINDING_RECONCILIATION[1:])
    assert f"bad_kind:{_row_tag(row)}" in reconciliation_violations(_live(), table)


def test_negative_a_bad_assessment_is_red() -> None:
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[0]
    table = (dataclasses.replace(row, assessment="fine"), *PERSISTED_SCHEMA_FINDING_RECONCILIATION[1:])
    assert f"bad_assessment:{_row_tag(row)}" in reconciliation_violations(_live(), table)


@pytest.mark.parametrize("field", ["carrier_record", "carrier_store", "carrier_version_status"])
def test_negative_a_row_without_carrier_is_red(field: str) -> None:
    row = PERSISTED_SCHEMA_FINDING_RECONCILIATION[0]
    table = (dataclasses.replace(row, **{field: " "}), *PERSISTED_SCHEMA_FINDING_RECONCILIATION[1:])
    assert f"missing_carrier:{_row_tag(row)}" in reconciliation_violations(_live(), table)


def test_the_bundle_version_evidence_is_the_bundle_line_not_the_envelope() -> None:
    by_name = {row.class_name: row for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION}
    for name in ("AdasAdmissionContext", "AdasSelectionSettings"):
        lines = {(ref.path.rsplit("/", 1)[-1], ref.line) for ref in by_name[name].evidence}
        assert ("contracts.py", 2021) in lines
        assert ("contracts.py", 453) not in lines


def test_the_accounting_carrier_claim_is_limited_to_the_owner_accounting() -> None:
    by_name = {row.class_name: row for row in PERSISTED_SCHEMA_FINDING_RECONCILIATION}
    for name in ("AdasAccountingSettings", "AdasBudgetAccountingPort"):
        status = by_name[name].carrier_version_status
        assert "owner accounting only" in status
        assert "sqlite_aggregate_accounting.py" in status
        assert "AFS-W3-22-P69" in status
