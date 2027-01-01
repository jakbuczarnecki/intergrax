# © Artur Czarnecki. All rights reserved.

"""SFP-S15-02: the product path goes through source intake."""

from __future__ import annotations

import pytest

from agents.scenario_factory.intake import IntakeScope, MalwareScanner, SourceIntakeService
from agents.scenario_factory.takeover.errors import TakeoverRefusalCode, TakeoverRefused
from agents.scenario_factory.takeover.records import ScenarioTakeoverRecord
from agents.scenario_factory.takeover.service import Description, take_over_upload
from agents.scenario_factory.tests.intake.support import (
    MarkerScannerDouble,
    MemoryContentStoreDouble,
    eicar_marker,
)
from agents.scenario_factory.tests.takeover.support import PERSON, SCOPE, description

pytestmark = pytest.mark.unit


def _upload(
    document: Description, *, scanner: MalwareScanner | None, store: MemoryContentStoreDouble
) -> ScenarioTakeoverRecord:
    return take_over_upload(
        intake=SourceIntakeService(content_store=store, scanner=scanner),
        authorized=SCOPE,
        requested=SCOPE,
        scenario_name="returns_handling",
        given_by=PERSON,
        documents=(document,),
    )


def test_a_scanned_document_becomes_a_record() -> None:
    scanner = MarkerScannerDouble()

    record = _upload(description(), scanner=scanner, store=MemoryContentStoreDouble())

    assert record.content_screening == "MALWARE_SCAN_CLEAN"
    assert scanner.calls == 1


@pytest.mark.parametrize("malicious", [False, True])
def test_without_a_clean_verdict_there_is_no_record(malicious: bool) -> None:
    document = Description(source_id="a", origin="a.md", content=eicar_marker() if malicious else b"Plain words.\n")
    scanner = MarkerScannerDouble() if malicious else None

    with pytest.raises(TakeoverRefused) as refused:
        _upload(document, scanner=scanner, store=MemoryContentStoreDouble())
    assert refused.value.code in {TakeoverRefusalCode.SCREENING_FAILED, TakeoverRefusalCode.SOURCE_CODE}


def test_code_is_refused_before_intake_sees_it() -> None:
    scanner = MarkerScannerDouble()

    with pytest.raises(TakeoverRefused) as refused:
        _upload(description("def f():\n    pass\n"), scanner=scanner, store=MemoryContentStoreDouble())
    assert refused.value.code is TakeoverRefusalCode.SOURCE_CODE
    assert scanner.calls == 0


def test_another_tenant_is_refused() -> None:
    with pytest.raises(Exception, match="sfx.intake.tenant_mismatch"):
        take_over_upload(
            intake=SourceIntakeService(content_store=MemoryContentStoreDouble(), scanner=MarkerScannerDouble()),
            authorized=SCOPE,
            requested=IntakeScope(tenant_id="tenant-b", workspace_id="ws-1", mission_id="mission-1"),
            scenario_name="returns_handling",
            given_by=PERSON,
            documents=(description(),),
        )
