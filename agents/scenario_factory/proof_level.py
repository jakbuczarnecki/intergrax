# © Artur Czarnecki. All rights reserved.

"""The one proof level validator (SFP-S10-06, HP-2).

No report, package, dossier or handoff leaves the factory with a level above its evidence.
Every export path calls ``require_proven`` (or a helper of it). The levels a document states are
derived from its content by the rules of its schema (``proof_documents``); a member named
``proof_level`` anywhere in a document is a stated level as well. A document of an unknown schema
is refused, so a new export cannot leave unchecked.

The check is structural: a level needs a reference to a record of a kind that can carry it.
Resolving that reference against the store belongs to the service that builds the statement.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, get_args

from .canonical import parse_json_strict
from .proof_documents import DOCUMENT_RULES, LEVEL_FREE_SCHEMAS, DocumentRefused, package_claims

ProofLevel = Literal["TECHNICAL", "BUSINESS", "VALUE_ESTIMATE", "REALIZED_VALUE"]
PROOF_LEVELS: Final[tuple[str, ...]] = get_args(ProofLevel)

#: The record kinds that can carry each level. Nothing writes a realized value report before SFP-S10-05,
#: so that level is refused until then.
EVIDENCE_OF_LEVEL: Final[Mapping[str, frozenset[str]]] = {
    "TECHNICAL": frozenset(
        {"sfx.sandbox_run_result.v1", "sfx.scenario_run_report.v1", "sfx.scenario_qualification_record.v1"}
    ),
    "BUSINESS": frozenset({"sfx.scenario_evaluation_verdict.v1", "sfx.scenario_evaluation_report.v1"}),
    "VALUE_ESTIMATE": frozenset({"sfx.scenario_value_report.v1", "sfx.value_estimate.v1"}),
    "REALIZED_VALUE": frozenset({"sfx.realized_value_report.v1"}),
}
_EVIDENCE_REF = re.compile(r"sfx-record:(sfx\.[a-z_]+\.v[0-9]+):sha256:[0-9a-f]{64}\Z")


class ProofLevelRefused(ValueError):
    """An export states more than its evidence shows, or cannot be checked; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ProofClaim:
    """One stated level, the references offered for it and the place that states it."""

    level: str
    evidence_refs: tuple[str, ...]
    where: str


def require_claims(claims: Iterable[ProofClaim]) -> None:
    for claim in claims:
        kinds = EVIDENCE_OF_LEVEL.get(claim.level)
        if kinds is None:
            raise ProofLevelRefused(
                "sfx.proof.level_unknown",
                f"{claim.where} states the level {claim.level!r}; use one of {', '.join(PROOF_LEVELS)}",
            )
        matches = (_EVIDENCE_REF.match(ref) for ref in claim.evidence_refs)
        if not any(match is not None and match.group(1) in kinds for match in matches):
            raise ProofLevelRefused(
                "sfx.proof.evidence_missing",
                f"{claim.where} states {claim.level} without its evidence; "
                f"reference a record of {', '.join(sorted(kinds))} or lower the level",
            )


def require_proven(schema_id: str, document: object) -> None:
    """Check one exported document of ``schema_id`` (its JSON form)."""
    rule = DOCUMENT_RULES.get(schema_id)
    if rule is None and schema_id not in LEVEL_FREE_SCHEMAS:
        raise ProofLevelRefused(
            "sfx.proof.unclassified_export",
            f"{schema_id} has no proof level rule; add one to proof_documents before exporting it",
        )
    if not isinstance(document, Mapping):
        raise ProofLevelRefused("sfx.proof.document", f"the {schema_id} document is not an object")
    require_claims(_stated_claims(schema_id, document))
    if rule is None:
        return
    try:
        derived = tuple(ProofClaim(level, refs, f"{schema_id} {where}") for level, refs, where in rule(document))
    except DocumentRefused as refused:
        raise ProofLevelRefused("sfx.proof.document", f"{schema_id}: {refused}") from refused
    require_claims(derived)


def require_proven_package(files: Mapping[str, bytes]) -> None:
    """Check the files of a package: its run report and the records that report rests on."""
    try:
        claims = tuple(ProofClaim(level, refs, place) for level, refs, place in package_claims(files))
    except DocumentRefused as refused:
        raise ProofLevelRefused("sfx.proof.document", f"package: {refused}") from refused
    require_claims(claims)
    require_proven_bytes("sfx.scenario_run_report.v1", files["records/run_report.json"])


def require_proven_bytes(schema_id: str, content: bytes) -> None:
    try:
        document = parse_json_strict(content)
    except (ValueError, RecursionError) as error:
        raise ProofLevelRefused("sfx.proof.document", f"the {schema_id} bytes are not strict JSON") from error
    require_proven(schema_id, document)


def _stated_claims(schema_id: str, document: Mapping[str, object]) -> Iterable[ProofClaim]:
    """Every ``proof_level`` member, with the ``evidence_refs`` beside it."""
    pending: list[tuple[object, str]] = [(document, "")]
    while pending:
        node, pointer = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend((item, f"{pointer}/{index}") for index, item in enumerate(node))
        if not isinstance(node, Mapping):
            continue
        pending.extend((value, f"{pointer}/{key}") for key, value in node.items())
        level = node.get("proof_level")
        if level is None:
            continue
        refs = node.get("evidence_refs")
        texts = tuple(ref for ref in refs if isinstance(ref, str)) if isinstance(refs, (list, tuple)) else ()
        yield ProofClaim(str(level), texts, f"{schema_id} at {pointer or '/'}")
