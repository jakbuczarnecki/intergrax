# © Artur Czarnecki. All rights reserved.

"""The proposal package as one readable text; it adds no statement of its own about the customer."""

from __future__ import annotations

from typing import Final

from ..proof_level import require_proven
from .commitment import require_no_commitment
from .contracts import PartName, ProposalPackage
from .service import package_texts

_TITLES: Final[dict[PartName, str]] = {
    "FINDINGS": "Findings",
    "ASSESSMENT": "Opportunity assessment",
    "ALTERNATIVES": "Alternatives",
    "EVALUATION_PLAN": "Evaluation plan",
}


def _one_line(text: str) -> str:
    return " ".join(text.split())


def render_proposal_package(package: ProposalPackage) -> str:
    """The same package always gives the same text."""
    package.verify_digest()
    require_proven(package.SCHEMA_ID, package.model_dump(mode="json", by_alias=True))
    require_no_commitment(package_texts(package))
    lines = [f"Proposal for scenario {package.scenario_id}, version {package.version}", package.commitment_notice]
    if package.environment_class is not None:
        lines.append(f"Environment class of the diagnostic run: {package.environment_class}")
    for part in package.parts:
        lines += ["", _TITLES[part.part], part.note]
        for item in package.statements:
            if item.part != part.part:
                continue
            ref = item.source_ref
            lines.append(f"- {_one_line(item.text)}")
            lines.extend(f"    {detail.name}: {_one_line(detail.value)}" for detail in item.details)
            lines.append(f"    proof level: {item.proof_level or 'none (stated, not shown by a run)'}")
            lines.append(
                f"    source: {ref.schema_id} {ref.artifact_id} v{ref.version} {ref.canonical_digest}"
                f" {item.source_member}"
            )
    return "\n".join(lines) + "\n"
