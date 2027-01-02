# © Artur Czarnecki. All rights reserved.

"""SFP-S10-06: an export path that goes round the proof level validator fails here.

The production sources are scanned, so a path added later is found: every place that writes a
file, every type or function shaped like an export and every schema id must be listed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from agents.scenario_factory.proof_documents import DOCUMENT_RULES, LEVEL_FREE_SCHEMAS

_ROOT = Path(__file__).resolve().parents[1]
_SHAPED_TYPE = re.compile(r"(Package|Export|Report|Handoff|Dossier|Assessment|Comparison|Estimate|Briefing)\Z")
_SHAPED_FUNCTION = re.compile(r"_?(render|export)")
_SCHEMA_ID = re.compile(r"[\"'](sfx\.[a-z_0-9]+\.v[0-9]+)[\"']")
_MODE = re.compile(r"[rwaxbt+]{1,3}\Z")

#: Exports that check for themselves: their source calls the validator.
GUARDED = {
    "audit_export/service.py::CustomerAuditExport",
    "dossier/export.py::DossierExport",
    "reporting/bundle.py::PocPackage",
    "reporting/reporter.py::BusinessRunReport",
    "services/layer.py::SfxResult",
    "value/service.py::render_handoff",
    "discovery/root_cause.py::render_root_cause",
    "value/opportunity.py::render_opportunity_assessment",
    "resolution/strategy.py::render_strategy_comparison",
    "discovery/finding_report.py::render_findings_report",
    "proposal/export.py::ProposalExport",
    "proposal/render.py::render_proposal_package",
}
#: Paths that only pass on what a guarded type holds.
COVERED = {
    "audit_export/service.py::AuditExportService.export": "returns CustomerAuditExport",
    "audit_export/service.py::CustomerAuditExport.write": "writes a checked CustomerAuditExport",
    "cli/main.py::_render": "prints an SfxResult",
    "customer/closing.py::CustomerClosing._export": "returns the closing progress; writes a CustomerAuditExport",
    "customer/closing.py::_deliver": "writes a checked CustomerAuditExport",
    "dossier/export.py::DossierExportService.export": "returns DossierExport",
    "dossier/operations.py::dossier_handlers._export": "returns SfxResult",
    "proposal/export.py::ProposalExport.write": "writes a checked ProposalExport",
    "proposal/export.py::ProposalExportService.export": "returns ProposalExport",
    "reporting/bundle.py::PocPackage.write": "writes a checked PocPackage",
    "reporting/render.py::render_markdown": "takes a checked BusinessRunReport",
    "services/package_export.py::export_package": "builds a PocPackage and returns SfxResult",
    "services/proposal_doors.py::_export": "returns ProposalExportView, which the result rule checks",
    "services/proposal_doors.py::_exports": "builds the export service; writes nothing",
}
#: Not a way out for a statement: types of records (checked by schema) and workspace files.
NOT_AN_EXPORT = {
    "discovery/finding_report.py::DiagnosticFindingsReport",
    "resolution/strategy.py::SolutionStrategyComparison",
    "value/opportunity.py::OpportunityAssessment",
    "candidates/contracts.py::CandidateComparison",
    "candidates/contracts.py::CandidateComparisonReport",
    "contracts/design.py::CapabilityResolutionReport",
    "contracts/evidence.py::ScenarioAdmissionDossier",
    "contracts/evidence.py::ScenarioRunReport",
    "contracts/evidence.py::ScenarioValueReport",
    "contracts/evidence.py::ValueEstimate",
    "contracts/schema_export.py::export_schemas",
    "contracts/schema_export.py::render_schema",
    "discovery/evaluation.py::DiscoveryEvaluationReport",
    "engineering/scaffold.py::_bind_runtime_contract",
    "engineering/scaffold.py::_generate",
    "engineering/scaffold.py::_publish",
    "engineering/scaffold.py::_use_blueprint_package_name",
    "evaluation/contracts.py::ScenarioEvaluationReport",
    "execution/ports.py::DeliveredPackage",
    "intake/read_pdf.py::_parse",
    "proposal/contracts.py::ProposalPackage",
    "safety/dependencies.py::_audit",
    "safety/results.py::SafetyReport",
    "safety/sast.py::semgrep_findings",
    "safety/snapshot.py::take_snapshot",
    "takeover/repository.py::_write",
    "takeover/repository.py::write_records",
    "takeover/scenario_list.py::main",
    "takeover/scenario_list.py::render_page",
    "value/contracts.py::CommercialHandoff",
    "value/model.py::Estimate",
}


def _writes(call: ast.Call) -> bool:
    function = call.func
    if isinstance(function, ast.Attribute):
        name = function.attr
        base = function.value.id if isinstance(function.value, ast.Name) else ""
    else:
        name, base = (function.id if isinstance(function, ast.Name) else ""), ""
    if name in ("write_text", "write_bytes", "rename", "renames"):
        return True
    if base == "shutil" and name in ("copy", "copy2", "copyfile", "copytree", "move", "make_archive"):
        return True
    if base == "os" and name == "replace":
        return True
    if name not in ("open", "ZipFile"):
        return False
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    modes = [item.value for item in values if isinstance(item, ast.Constant) and isinstance(item.value, str)]
    return any(_MODE.match(mode) and set(mode) & set("wax+") for mode in modes)


def _scan(root: Path) -> tuple[set[str], set[str], dict[str, str]]:
    """Export sites, schema ids and the source of every definition."""
    sites: set[str] = set()
    schema_ids: set[str] = set()
    sources: dict[str, str] = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if "tests" in path.relative_to(root).parts or path.name in ("proof_level.py", "proof_documents.py"):
            continue
        text = path.read_text(encoding="utf-8")
        schema_ids.update(_SCHEMA_ID.findall(text))
        pending: list[tuple[ast.AST, str]] = [(ast.parse(text), "")]
        while pending:
            node, owner = pending.pop()
            for child in ast.iter_child_nodes(node):
                name = owner
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{owner}.{child.name}" if owner else child.name
                    sources[f"{relative}::{name}"] = ast.get_source_segment(text, child) or ""
                    shape = _SHAPED_TYPE.search if isinstance(child, ast.ClassDef) else _SHAPED_FUNCTION.match
                    if shape(child.name):
                        sites.add(f"{relative}::{name}")
                if isinstance(child, ast.Call) and _writes(child):
                    sites.add(f"{relative}::{owner}")
                pending.append((child, name))
    return sites, schema_ids, sources


def _unlisted(root: Path) -> tuple[set[str], set[str]]:
    sites, schema_ids, _ = _scan(root)
    listed = GUARDED | set(COVERED) | NOT_AN_EXPORT
    return sites - listed, schema_ids - set(DOCUMENT_RULES) - LEVEL_FREE_SCHEMAS


def test_every_export_site_and_schema_is_listed() -> None:
    sites, schema_ids = _unlisted(_ROOT)
    assert not sites, f"new export path: put the proof level validator on it and list it: {sorted(sites)}"
    assert not schema_ids, f"new schema: give it a rule or list it as level free: {sorted(schema_ids)}"


def test_the_lists_hold_nothing_that_is_gone() -> None:
    sites, _, sources = _scan(_ROOT)
    assert (set(COVERED) | NOT_AN_EXPORT) - sites == set()
    assert GUARDED - set(sources) == set()


def test_every_guarded_export_calls_the_validator() -> None:
    _, _, sources = _scan(_ROOT)
    for site in GUARDED:
        assert re.search(r"\brequire_(proven|proven_bytes|proven_package|claims)\(", sources[site]), site


def test_a_newly_added_export_path_is_found(tmp_path: Path) -> None:
    (tmp_path / "offer.py").write_text(
        'SCHEMA = "sfx.offer.v1"\n'
        "class OfferPackage:\n"
        "    def save(self, target):\n"
        "        target.write_bytes(b'')\n"
        "def export_offer(target):\n"
        "    with target.open('w') as stream:\n"
        "        stream.write('')\n",
        encoding="utf-8",
    )
    sites, schema_ids = _unlisted(tmp_path)
    assert sites == {"offer.py::OfferPackage", "offer.py::OfferPackage.save", "offer.py::export_offer"}
    assert schema_ids == {"sfx.offer.v1"}


def test_the_schema_lists_do_not_overlap() -> None:
    assert set(DOCUMENT_RULES) & LEVEL_FREE_SCHEMAS == set()
