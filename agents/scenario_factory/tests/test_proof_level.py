# © Artur Czarnecki. All rights reserved.

"""SFP-S10-06: a document that states a level without its evidence is refused."""

from __future__ import annotations

import base64
import json

import pytest

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import ScenarioAdmissionDossier
from agents.scenario_factory.contracts.base import ArtifactVersionRef
from agents.scenario_factory.dossier.export import DossierExport
from agents.scenario_factory.proof_level import (
    ProofClaim,
    ProofLevelRefused,
    require_claims,
    require_proven,
    require_proven_bytes,
)
from agents.scenario_factory.reporting.bundle import PocPackage
from agents.scenario_factory.services import SfxResult
from agents.scenario_factory.value.contracts import CommercialHandoff
from agents.scenario_factory.value.service import render_handoff

DIGEST = "sha256:" + "a" * 64


def ref(schema_id: str, digest: str = DIGEST) -> str:
    return f"sfx-record:{schema_id}:{digest}"


RUN = ref("sfx.sandbox_run_result.v1")
VERDICT = ref("sfx.scenario_evaluation_verdict.v1")


def run_report(*refs: str, tests: int = 1) -> dict[str, object]:
    return {"evidence_refs": list(refs), "test_results": [{"test_id": "t"}] * tests}


def version(schema_id: str) -> dict[str, object]:
    return {"schema_id": schema_id, "canonical_digest": DIGEST}


def refused(schema_id: str, document: object, code: str = "sfx.proof.evidence_missing") -> None:
    with pytest.raises(ProofLevelRefused) as error:
        require_proven(schema_id, document)
    assert error.value.code == code


def test_a_run_report_with_its_evidence_passes() -> None:
    require_proven("sfx.scenario_run_report.v1", run_report(RUN, VERDICT))
    require_proven("sfx.scenario_run_report.v1", run_report(RUN, tests=0))


@pytest.mark.parametrize("refs", [(), (VERDICT,), (RUN,), ("sfx-record:sfx.sandbox_run_result.v1:sha256:1", VERDICT)])
def test_a_run_report_stating_a_level_without_its_evidence_is_refused(refs: tuple[str, ...]) -> None:
    refused("sfx.scenario_run_report.v1", run_report(*refs))


@pytest.mark.parametrize("level", ["TECHNICAL", "BUSINESS", "VALUE_ESTIMATE", "REALIZED_VALUE"])
def test_a_stated_level_anywhere_needs_evidence(level: str) -> None:
    document = {"items": [{"proof_level": level, "evidence_refs": []}]}
    refused("sfx.comparison_view.v1", document)


def test_a_lower_kind_of_evidence_does_not_carry_a_higher_level() -> None:
    value = ref("sfx.scenario_value_report.v1")
    require_claims([ProofClaim("VALUE_ESTIMATE", (value,), "x")])
    with pytest.raises(ProofLevelRefused):
        require_claims([ProofClaim("REALIZED_VALUE", (value, RUN, VERDICT), "x")])


def test_an_unknown_level_and_an_unknown_schema_are_refused() -> None:
    refused("sfx.comparison_view.v1", {"proof_level": "GUARANTEED"}, "sfx.proof.level_unknown")
    refused("sfx.offer.v1", {}, "sfx.proof.unclassified_export")
    refused("sfx.scenario_run_report.v1", {"evidence_refs": []}, "sfx.proof.document")
    refused("sfx.scenario_run_report.v1", [], "sfx.proof.document")
    with pytest.raises(ProofLevelRefused):
        require_proven_bytes("sfx.comparison_view.v1", b'{"a":1,"a":2}')


def test_a_value_report_and_a_dossier_need_what_they_rest_on() -> None:
    report = {"run_report_refs": [version("sfx.scenario_run_report.v1")], "assumptions": [{}]}
    require_proven("sfx.scenario_value_report.v1", report)
    refused("sfx.scenario_value_report.v1", {**report, "assumptions": []}, "sfx.proof.document")
    refused("sfx.scenario_value_report.v1", {**report, "run_report_refs": [version("sfx.scenario_blueprint.v1")]})
    dossier = {"qualification_record_refs": [version("sfx.scenario_qualification_record.v1")]}
    require_proven("sfx.scenario_admission_dossier.v1", dossier)
    refused("sfx.scenario_admission_dossier.v1", {"qualification_record_refs": []})
    refused("sfx.dossier_request.v1", {"dossier": {"qualification_record_refs": []}})


def handoff(numbers: list[str], value_ref: str | None) -> dict[str, object]:
    return {
        "shown": [{"run_id": "r", "numbers": [{"sources": [ref("sfx.scenario_run_report.v1"), VERDICT]}]}],
        "value_numbers": [{"sources": numbers}],
        "value_report_ref": None if value_ref is None else version(value_ref),
    }


def test_a_handoff_states_a_value_only_with_its_value_report() -> None:
    require_proven("sfx.commercial_handoff.v1", handoff([RUN], "sfx.scenario_value_report.v1"))
    refused("sfx.commercial_handoff.v1", handoff([RUN], None))
    refused("sfx.commercial_handoff.v1", handoff([RUN], "sfx.scenario_run_report.v1"))
    unproven = {**handoff([], None), "value_numbers": [], "shown": [{"run_id": "r", "numbers": []}]}
    refused("sfx.commercial_handoff.v1", unproven)


PACKAGED = (
    ref("sfx.sandbox_run_result.v1", canonical_digest({"kind": "run"})),
    ref("sfx.scenario_evaluation_verdict.v1", canonical_digest({"kind": "verdict"})),
)


def package_files(report_refs: tuple[str, ...]) -> tuple[tuple[str, bytes], ...]:
    records = {
        "run_report": run_report(*report_refs),
        "run_result": {"kind": "run"},
        "evaluation_verdict": {"kind": "verdict"},
    }
    return tuple((f"records/{name}.json", json.dumps(value).encode()) for name, value in records.items())


def test_a_package_is_refused_without_the_records_behind_its_report() -> None:
    good = PACKAGED
    PocPackage(files=package_files(good), digest=DIGEST)
    for files in (package_files((RUN, VERDICT)), package_files(good)[:2], ()):
        with pytest.raises(ProofLevelRefused):
            PocPackage(files=files, digest=DIGEST)


def test_a_packaged_view_is_checked_by_what_it_holds() -> None:
    files = [{"path": path, "content_base64": base64.b64encode(data).decode()} for path, data in package_files((RUN,))]
    refused("sfx.poc_package_view.v1", {"files": files})
    refused("sfx.poc_package_view.v1", {"files": [{"path": "a", "content_base64": "!"}]}, "sfx.proof.document")


def test_a_service_result_and_a_dossier_export_are_checked() -> None:
    document = run_report()
    with pytest.raises(ProofLevelRefused):
        SfxResult("sfx.run_report", "sfx.scenario_run_report.v1", DIGEST, record=document)
    with pytest.raises(ProofLevelRefused):
        SfxResult(
            "sfx.canonicalize", "sfx.scenario_run_report.v1", DIGEST, canonical_bytes=json.dumps(document).encode()
        )
    SfxResult("sfx.validate", "sfx.offer.v1", DIGEST)
    with pytest.raises(ProofLevelRefused):
        DossierExport(
            ScenarioAdmissionDossier.model_construct(),
            None,  # type: ignore[arg-type]
            b'{"qualification_record_refs":[]}',
        )


def test_the_text_of_a_briefing_is_checked() -> None:
    foreign = ArtifactVersionRef(
        schema_id="sfx.scenario_run_report.v1", artifact_id="a", version=1, canonical_digest=DIGEST
    )
    briefing = CommercialHandoff.model_construct(shown=(), value_numbers=(), value_report_ref=foreign)
    with pytest.raises(ProofLevelRefused):
        render_handoff(briefing)
