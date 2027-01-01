# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Receipt evidence over the execution artifact store (IIS-W6-06, IIS-W6-07).

A receipt is the existing artifact reference. The result only cites it; the digest, tenant, run,
attempt and producing tool are read from the artifact store, which owns them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.artifact_ref import ArtifactDigestMismatchError
from intergrax.contracts.decision_identity import DecisionExecutionLineage, DecisionIdentity
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_verification_stage import (
    VerificationStageRegistration,
    VerificationStageUnavailableError,
)
from intergrax.contracts.evidence_claims import EvidenceReferenceId
from intergrax.runtime.decision_verification_stages.receipt import CitedReceipt, ReceiptVerificationStage
from intergrax.runtime.execution.council_deliberation import EvidenceAdmission
from intergrax.runtime.nexus.artifacts.citation import ARTIFACT_REFERENCE_EVIDENCE_KEY
from intergrax.runtime.nexus.artifacts.context_reference import ArtifactReferenceToken
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore

_MALFORMED = CitedReceipt(reference="malformed artifact reference", digest="")


def cited_artifact_digests(result: AgentExecutionResult) -> set[str]:
    """Content digests of the well-formed artifact references a result cites.

    The digest is the Council's evidence id: a reference marker is not a valid ``EvidenceReferenceId``.
    """
    digests: set[str] = set()
    for entry in result.evidence:
        if ARTIFACT_REFERENCE_EVIDENCE_KEY not in entry:
            continue
        try:
            digests.add(ArtifactReferenceToken.model_validate(entry[ARTIFACT_REFERENCE_EVIDENCE_KEY]).content_digest)
        except ValidationError:
            continue
    return digests


def artifact_evidence_admission(store: ArtifactStore) -> EvidenceAdmission:
    """Council evidence admission over the run's own artifacts (IIS-W4-05); anything else is excluded."""
    resolver = ArtifactStoreReceiptDigestResolver(store)

    def _proves(artifact: Artifact, identity: DecisionIdentity, digest: str) -> bool:
        if artifact.content_digest != digest:
            return False
        marker = ArtifactReferenceToken(
            tenant_id=artifact.tenant_id,
            artifact_class=artifact.artifact_class,
            artifact_id=artifact.artifact_id,
            version=artifact.version,
            content_digest=digest,
        ).to_marker()
        return resolver.digest_of(marker, tenant_id=identity.tenant_id, execution=identity.execution) == digest

    def _admit(identity: DecisionIdentity, reference: EvidenceReferenceId) -> str | None:
        tenant = identity.tenant_id
        try:
            for latest in store.list_for_run(tenant, str(identity.execution.run_id)):
                versions = store.list_versions(tenant, latest.artifact_id)
                if any(_proves(artifact, identity, str(reference)) for artifact in versions):
                    return None
        except Exception:
            return "evidence_store_unavailable"
        return "unknown_evidence_reference"

    return _admit


@dataclass(frozen=True, slots=True)
class ArtifactCitedReceiptProvider:
    """Reads ``{"artifact_ref": <ArtifactReferenceToken>}`` entries of the result's evidence."""

    def extract(self, candidate: CandidateDecision[AgentExecutionResult]) -> Sequence[CitedReceipt]:
        cited: list[CitedReceipt] = []
        for entry in candidate.artifact.content.evidence:
            if ARTIFACT_REFERENCE_EVIDENCE_KEY not in entry:
                continue
            try:
                token = ArtifactReferenceToken.model_validate(entry[ARTIFACT_REFERENCE_EVIDENCE_KEY])
            except ValidationError:
                cited.append(_MALFORMED)
                continue
            cited.append(CitedReceipt(reference=token.to_marker(), digest=token.content_digest))
        return tuple(cited)


@dataclass(frozen=True, slots=True)
class ArtifactStoreReceiptDigestResolver:
    """Digest of a tool-produced artifact of this tenant, task, run and attempt; else ``None``."""

    store: ArtifactStore

    def is_available(self) -> bool:
        # The store port has no health probe; a failing read is reported by ``digest_of``.
        return True

    def digest_of(
        self,
        reference: str,
        *,
        tenant_id: str,
        execution: DecisionExecutionLineage,
    ) -> str | None:
        try:
            token = ArtifactReferenceToken.from_marker(reference)
        except ValueError:
            return None
        if token.tenant_id != tenant_id:
            return None
        try:
            artifact = self.store.get_version(tenant_id, token.artifact_id, token.version)
        except (KeyError, ArtifactDigestMismatchError):
            return None
        except Exception as exc:
            raise VerificationStageUnavailableError("artifact store is unreadable") from exc
        lineage = artifact.lineage
        producer = artifact.producer
        if lineage is None or producer is None or not producer.created_by_tool_id:
            return None
        bound = (
            artifact.tenant_id == tenant_id
            and artifact.artifact_class is token.artifact_class
            and artifact.run_id == str(execution.run_id)
            and lineage.run_id == str(execution.run_id)
            and lineage.task_id == str(execution.task_id)
            and lineage.attempt_id == str(execution.attempt_id)
        )
        return artifact.content_digest if bound else None


def compose_artifact_receipt_stage(
    store: ArtifactStore,
) -> VerificationStageRegistration[AgentExecutionResult]:
    """The required ``receipt`` stage for ``GoalCriterionVerificationRecipe.deterministic_stages``."""
    stage = ReceiptVerificationStage(
        receipts=ArtifactCitedReceiptProvider(),
        resolver=ArtifactStoreReceiptDigestResolver(store),
    )
    return VerificationStageRegistration(kind=stage.kind, stage=stage, required=True)
