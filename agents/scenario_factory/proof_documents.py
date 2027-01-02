# © Artur Czarnecki. All rights reserved.

"""Which proof levels each exported document states, read from its own content.

Every schema the factory can emit is named here: with a rule, or as level free. A new record or
view is in neither, so ``proof_level.require_proven`` refuses it and the export path test fails.
A rule yields ``(level, evidence references, place)``.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable, Iterator, Mapping
from typing import Final

from .canonical import canonical_digest, parse_json_strict

Claim = tuple[str, tuple[str, ...], str]


class DocumentRefused(ValueError):
    """A member a rule reads is missing or has the wrong form."""


def _object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise DocumentRefused(f"{name} is missing or not an object")
    return value


def _array(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)):
        raise DocumentRefused(f"{name} is missing or not an array")
    return tuple(value)


def _texts(value: object, name: str) -> tuple[str, ...]:
    return tuple(item for item in _array(value, name) if isinstance(item, str))


def _version_ref(value: object, name: str) -> str:
    ref = _object(value, name)
    return f"sfx-record:{ref.get('schema_id')}:{ref.get('canonical_digest')}"


def _run_report(document: Mapping[str, object]) -> Iterator[Claim]:
    refs = _texts(document.get("evidence_refs"), "evidence_refs")
    yield "TECHNICAL", refs, "outcome"
    if _array(document.get("test_results"), "test_results"):
        yield "BUSINESS", refs, "test_results"


def _value_report(document: Mapping[str, object]) -> Iterator[Claim]:
    runs = _array(document.get("run_report_refs"), "run_report_refs")
    if not runs or not _array(document.get("assumptions"), "assumptions"):
        raise DocumentRefused("a value estimate needs run reports and stated assumptions")
    # The report itself is the value estimate; it rests on the run reports it names.
    for ref in runs:
        yield "TECHNICAL", (_version_ref(ref, "run_report_refs"),), "estimate"


def _findings_report(document: Mapping[str, object]) -> Iterator[Claim]:
    yield "TECHNICAL", _texts(document.get("evidence_refs"), "evidence_refs"), "totals"


def _next_step(document: Mapping[str, object]) -> Iterator[Claim]:
    for item in _array(document.get("candidates"), "candidates"):
        candidate = _object(item, "candidates")
        yield "TECHNICAL", _texts(candidate.get("evidence_refs"), "evidence_refs"), "candidates"


def _sources(numbers: object, name: str) -> tuple[str, ...]:
    refs: list[str] = []
    for number in _array(numbers, name):
        refs.extend(_texts(_object(number, name).get("sources"), f"{name}/sources"))
    return tuple(refs)


def _commercial_handoff(document: Mapping[str, object]) -> Iterator[Claim]:
    for item in _array(document.get("shown"), "shown"):
        run = _object(item, "shown")
        refs = _sources(run.get("numbers"), "shown/numbers")
        yield "TECHNICAL", refs, f"run {run.get('run_id')}"
        yield "BUSINESS", refs, f"run {run.get('run_id')}"
    ref = document.get("value_report_ref")
    if _array(document.get("value_numbers"), "value_numbers") or ref is not None:
        named = () if ref is None else (_version_ref(ref, "value_report_ref"),)
        yield "VALUE_ESTIMATE", named, "value_numbers"


def _dossier(document: Mapping[str, object]) -> Iterator[Claim]:
    refs = _array(document.get("qualification_record_refs"), "qualification_record_refs")
    yield "TECHNICAL", tuple(_version_ref(ref, "qualification_record_refs") for ref in refs), "qualification"


def _dossier_assembly(document: Mapping[str, object]) -> Iterator[Claim]:
    """The result of assembling carries the request schema; the dossier is inside."""
    if document.get("dossier") is not None:
        yield from _dossier(_object(document["dossier"], "dossier"))


def _proposal_package(document: Mapping[str, object]) -> Iterator[Claim]:
    """Every statement says its proof level (or that it has none) and names its source record."""
    for item in _array(document.get("statements"), "statements"):
        statement = _object(item, "statements")
        if "proof_level" not in statement:
            raise DocumentRefused("a statement does not say its proof level")
        _object(statement.get("source_ref"), "statements/source_ref")
    # A stated level is checked with its evidence by the validator itself.
    yield from ()


def _proposal_export_view(document: Mapping[str, object]) -> Iterator[Claim]:
    """The exported proposal carries the package it was made from."""
    yield from _proposal_package(_object(document["package"], "package"))


def _package_record(files: Mapping[str, bytes], name: str) -> Mapping[str, object]:
    content = files.get(f"records/{name}.json")
    if content is None:
        raise DocumentRefused(f"the package has no records/{name}.json")
    try:
        return _object(parse_json_strict(content), name)
    except (ValueError, RecursionError) as error:
        raise DocumentRefused(f"records/{name}.json is not a strict JSON object") from error


def package_claims(files: Mapping[str, bytes]) -> Iterator[Claim]:
    """The run report of a package, resting on the run result and verdict packaged with it."""
    report = _package_record(files, "run_report")
    refs = set(_texts(report.get("evidence_refs"), "evidence_refs"))
    for level, name, schema_id in (
        ("TECHNICAL", "run_result", "sfx.sandbox_run_result.v1"),
        ("BUSINESS", "evaluation_verdict", "sfx.scenario_evaluation_verdict.v1"),
    ):
        # The packaged bytes are canonical and hold no digest member, so it is computed from them.
        ref = f"sfx-record:{schema_id}:{canonical_digest(_package_record(files, name))}"
        yield level, (ref,) if ref in refs else (), f"records/{name}.json"


def _package_view(document: Mapping[str, object]) -> Iterator[Claim]:
    files: dict[str, bytes] = {}
    for item in _array(document.get("files"), "files"):
        entry = _object(item, "files")
        path, content = entry.get("path"), entry.get("content_base64")
        if not isinstance(path, str) or not isinstance(content, str):
            raise DocumentRefused("a packaged file has no path or content")
        try:
            files[path] = base64.b64decode(content, validate=True)
        except (binascii.Error, ValueError) as error:
            raise DocumentRefused("a packaged file is not base64") from error
    yield from package_claims(files)


DOCUMENT_RULES: Final[Mapping[str, Callable[[Mapping[str, object]], Iterator[Claim]]]] = {
    "sfx.commercial_handoff.v1": _commercial_handoff,
    "sfx.diagnostic_findings_report.v1": _findings_report,
    "sfx.dossier_request.v1": _dossier_assembly,
    "sfx.poc_package_view.v1": _package_view,
    "sfx.next_step_proposal.v1": _next_step,
    "sfx.next_step_page.v1": _next_step,
    "sfx.proposal_package.v1": _proposal_package,
    "sfx.proposal_export_view.v1": _proposal_export_view,
    "sfx.proposal_view.v1": _proposal_export_view,
    "sfx.scenario_admission_dossier.v1": _dossier,
    "sfx.scenario_run_report.v1": _run_report,
    "sfx.scenario_value_report.v1": _value_report,
}

#: Inputs, design artifacts, primary evidence records and listings: they state no level of their own.
LEVEL_FREE_SCHEMAS: Final[frozenset[str]] = frozenset(
    {
        "sfx.action_approval_ref.v1",
        "sfx.action_outcome.v1",
        "sfx.action_proposal.v1",
        "sfx.opportunity_page.v1",
        "sfx.measurement_plan_page.v1",
        "sfx.customer_map_page.v1",
        "sfx.customer_closing_view.v1",
        "sfx.rediagnosis_view.v1",
        "sfx.run_list.v1",
        "sfx.schedule_approval.v1",
        "sfx.deployment_view.v1",
        "sfx.approval_list_view.v1",
        "sfx.approval_package_view.v1",
        "sfx.artifact_list_view.v1",
        "sfx.audit_export_approval_ref.v1",
        "sfx.audit_export_package.v1",
        "sfx.autonomy_envelope.v1",
        "sfx.autonomy_grant_query.v1",
        "sfx.autonomy_grant_record.v1",
        "sfx.autonomy_grant_request.v1",
        "sfx.autonomy_grant_revocation.v1",
        "sfx.back_test_run_record.v1",
        "sfx.autonomy_grant_status.v1",
        "sfx.blueprint_diff.v1",
        "sfx.business_problem_statement.v1",
        "sfx.business_scenario_specification.v1",
        "sfx.candidate_comparison.v1",
        "sfx.candidate_comparison_report.v1",
        "sfx.candidate_iteration.v1",
        "sfx.candidate_list_view.v1",
        "sfx.candidate_metric_declaration.v1",
        "sfx.capability_resolution_report.v1",
        "sfx.case_message.v1",
        "sfx.catalog_list_package_request.v1",
        "sfx.catalog_list_request.v1",
        "sfx.catalog_lookup_request.v1",
        "sfx.catalog_set_state_request.v1",
        "sfx.commercial_handoff_request.v1",
        "sfx.comparison_list_view.v1",
        "sfx.comparison_view.v1",
        "sfx.connection_qualification.v1",
        "sfx.customer_audit_manifest.v1",
        "sfx.customer_closure_approval_ref.v1",
        "sfx.customer_closure_progress.v1",
        "sfx.customer_closure_proof.v1",
        "sfx.customer_closure_request.v1",
        "sfx.customer_model_view.v1",
        "sfx.customer_profile.v1",
        "sfx.customer_data_deletion_proof.v1",
        "sfx.customer_data_holding.v1",
        "sfx.customer_data_processing_record.v1",
        "sfx.customer_domain_model.v1",
        "sfx.customer_map.v1",
        "sfx.diagnosis_delta.v1",
        "sfx.rediagnosis_request.v1",
        "sfx.customer_scenario_register.v1",
        "sfx.data_quality_profile.v1",
        "sfx.delivery_view.v1",
        "sfx.deployment_record.v1",
        "sfx.diagnosis_schedule.v1",
        "sfx.incident_record.v1",
        "sfx.diagnostic_finding.v1",
        "sfx.discovery_record.v1",
        "sfx.discovery_turn_view.v1",
        "sfx.dossier_export_request.v1",
        "sfx.engineering_build.v1",
        "sfx.engineering_handoff_request.v1",
        "sfx.engineering_job_record.v1",
        "sfx.engineering_submission.v1",
        "sfx.evidence_view.v1",
        "sfx.existing_scenario_list.v1",
        "sfx.family_asset_entry.v1",
        "sfx.family_domain_model.v1",
        "sfx.family_instantiation.v1",
        "sfx.family_reuse_record.v1",
        "sfx.field_classification.v1",
        "sfx.integration_setup_plan.v1",
        "sfx.integration_use.v1",
        "sfx.integration_use_approval.v1",
        "sfx.integration_use_view.v1",
        "sfx.interview_view.v1",
        "sfx.lifecycle_query.v1",
        "sfx.lifecycle_stream.v1",
        "sfx.link_declaration_view.v1",
        "sfx.link_proposals_view.v1",
        "sfx.metric_declaration_list_view.v1",
        "sfx.link_graph.v1",
        "sfx.measurement_plan.v1",
        "sfx.mission_command.v1",
        "sfx.mission_list_view.v1",
        "sfx.mission_record.v1",
        "sfx.mission_run_receipt.v1",
        "sfx.mission_status.v1",
        "sfx.mission_step.v1",
        "sfx.model_configuration.v1",
        "sfx.model_configuration_view.v1",
        "sfx.model_test_view.v1",
        "sfx.opportunity_assessment.v1",
        "sfx.opportunity_build_entry.v1",
        "sfx.opportunity_criteria.v1",
        "sfx.opportunity_decision.v1",
        "sfx.opportunity_portfolio.v1",
        "sfx.opportunity_sighting.v1",
        "sfx.pending_approval_list_view.v1",
        "sfx.poc_bundle.v1",
        "sfx.production_alert.v1",
        "sfx.production_evaluation_record.v1",
        "sfx.production_indicator_plan.v1",
        "sfx.proposal_approval_ref.v1",
        "sfx.regeneration_comparison_record.v1",
        "sfx.register_page_view.v1",
        "sfx.rejection_list_view.v1",
        "sfx.rejection_view.v1",
        "sfx.result_receipt_page_view.v1",
        "sfx.result_withdrawal_view.v1",
        "sfx.root_cause_record.v1",
        "sfx.rule_check_list_view.v1",
        "sfx.safety_report.v1",
        "sfx.sandbox_run_list_view.v1",
        "sfx.sandbox_run_record.v1",
        "sfx.sandbox_run_result.v1",
        "sfx.scenario_approval_ref.v1",
        "sfx.scenario_blueprint.v1",
        "sfx.scenario_catalog_entry.v1",
        "sfx.scenario_clone_lineage.v1",
        "sfx.scenario_clone_request.v1",
        "sfx.scenario_evaluation_report.v1",
        "sfx.scenario_evaluation_verdict.v1",
        "sfx.scenario_lifecycle_record.v1",
        "sfx.scenario_list_view.v1",
        "sfx.scenario_link_declaration.v1",
        "sfx.scenario_owner_declaration.v1",
        "sfx.scenario_qualification_record.v1",
        "sfx.result_receipt.v1",
        "sfx.scenario_result.v1",
        "sfx.scenario_takeover_record.v1",
        "sfx.scenario_test_plan.v1",
        "sfx.scenario_value_request.v1",
        "sfx.sef_intent_draft.v1",
        "sfx.sef_job_ref.v1",
        "sfx.semantic_mapping.v1",
        "sfx.session_opened.v1",
        "sfx.sfx_session_state.v1",
        "sfx.solution_strategy_comparison.v1",
        "sfx.source_intake_manifest.v1",
        "sfx.specification_preview_view.v1",
        "sfx.specification_validation.v1",
        "sfx.statement_source_list_view.v1",
        "sfx.step_list_view.v1",
        "sfx.strategy_criteria.v1",
        "sfx.strategy_decision.v1",
        "sfx.synthetic_replica_record.v1",
        "sfx.system_inventory.v1",
        "sfx.usage_cost_statement.v1",
        "sfx.usage_reconciliation.v1",
        "sfx.version_comparison_view.v1",
        "sfx.version_list_view.v1",
    }
)
