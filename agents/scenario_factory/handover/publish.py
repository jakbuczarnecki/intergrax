# © Artur Czarnecki. All rights reserved.

"""A source publishes a versioned result and withdraws it (SFP-S16-04)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from intergrax.collaborative_work.content_storage import ArtifactContentStore, StoreArtifactContentRequest
from intergrax.contracts.validation import compute_sha256_content_digest

from ..contracts import PrincipalRef
from ..contracts.base import ArtifactVersionRef
from ..intake.dataplane import CustomerDataPlane
from ..intake.processing_ref import ProcessingRef
from ..persistence import SfxArtifactStore, SfxScope
from ..proof_level import PROOF_LEVELS, ProofClaim, ProofLevel, require_claims, require_proven
from .contracts import ProcessingKey, ResultReceipt, ScenarioResult
from .errors import HandoverRefused
from .gate import require_offered
from .store import all_receipts, all_results, append, envelope, read_result, result_id, specification

#: Evidence that comes out of a sandbox or a laboratory run: a result that rests on it is simulated.
_SIMULATED_EVIDENCE = frozenset({"sfx.sandbox_run_result.v1", "sfx.scenario_run_report.v1"})


@dataclass(frozen=True, slots=True)
class Dependent:
    """A scenario a withdrawal reaches: what used the result and what it already did."""

    scenario_id: str
    steps: tuple[tuple[str, str], ...]
    #: Finished effects are never undone here; they are shown. Empty means none was recorded.
    recorded_effects: tuple[str, ...]


class ResultPublisher:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        content: ArtifactContentStore,
        clock: Callable[[], datetime],
        plane: CustomerDataPlane | None = None,
    ) -> None:
        self._records = records
        self._content = content
        self._clock = clock
        self._plane = plane

    def publish(
        self,
        scope: SfxScope,
        source: str,
        output_id: str,
        result_key: str,
        *,
        body: bytes,
        media_type: str,
        data_origin: str,
        simulated: bool,
        published_by: PrincipalRef,
        run_id: str | None = None,
        evidence: Sequence[ArtifactVersionRef] = (),
        proof_level: ProofLevel | None = None,
        processing: ProcessingRef | None = None,
        replaces_version: int | None = None,
    ) -> ScenarioResult:
        """The same content and level again is the stored version; a change names the version it replaces."""
        require_offered(self._records, scope, source, output_id)
        spec = specification(self._records, scope, source)
        for ref in evidence:
            self._records.require_reference(scope, source, ref)
        upstream = self._used_by(scope, source, run_id)
        refs = tuple(f"sfx-record:{ref.schema_id}:{ref.canonical_digest}" for ref in evidence)
        if proof_level is not None:
            require_claims([ProofClaim(proof_level, refs, f"result {source}.{output_id}")])
        self._require_not_above(proof_level, upstream)
        key = self._processing_key(scope, processing, upstream)
        digest = compute_sha256_content_digest(body)
        simulated = (
            simulated
            or data_origin == "SYNTHETIC"
            or any(ref.schema_id in _SIMULATED_EVIDENCE for ref in evidence)
            or any(item.simulated for item in upstream)
        )
        head = read_result(self._records, scope, source, output_id, result_key)
        if head is not None and head.state == "PUBLISHED":
            same = (head.content_digest, head.proof_level, head.simulated) == (digest, proof_level, simulated)
            if same and head.processing == key:
                return head
        if head is not None and replaces_version != head.version:
            raise HandoverRefused(
                "sfx.handover.result_conflict",
                f"{source}.{output_id} {result_key} exists as version {head.version}; name it in replaces_version",
            )
        self._store(scope, processing, body, media_type, published_by)
        record = ScenarioResult.sealed(
            **envelope(
                self._records,
                scope,
                work_item_id=spec.work_item_id,
                scenario_id=source,
                artifact_id=result_id(source, output_id, result_key),
                by=published_by,
                at=self._clock(),
            ),
            output_id=output_id,
            result_key=result_key,
            state="PUBLISHED",
            content_digest=digest,
            media_type=media_type,
            data_origin=data_origin,
            simulated=simulated,
            processing=key,
            proof_level=proof_level,
            evidence_refs=refs,
            upstream=tuple(item.artifact_ref() for item in upstream),
            specification_ref=spec.artifact_ref(),
            withdrawn_versions=() if head is None else head.withdrawn_versions,
            withdrawal_reason=None,
        )
        require_proven(ScenarioResult.SCHEMA_ID, record.model_dump(mode="json"))
        append(self._records, scope, record)
        return record

    def withdraw(
        self,
        scope: SfxScope,
        source: str,
        output_id: str,
        result_key: str,
        *,
        reason: str,
        withdrawn_by: PrincipalRef,
    ) -> tuple[Dependent, ...]:
        """Withdraw every version and name everyone who used one; may be repeated."""
        if withdrawn_by.actor_kind != "HUMAN":
            raise HandoverRefused("sfx.handover.not_a_person", "a person withdraws a result")
        head = read_result(self._records, scope, source, output_id, result_key)
        if head is None:
            raise HandoverRefused("sfx.handover.unknown_result", f"{source}.{output_id} {result_key} was not published")
        if head.state != "WITHDRAWN":
            values = dict(head)
            values.update(
                envelope(
                    self._records,
                    scope,
                    work_item_id=head.work_item_id,
                    scenario_id=source,
                    artifact_id=head.artifact_id,
                    by=withdrawn_by,
                    at=self._clock(),
                ),
                state="WITHDRAWN",
                withdrawn_versions=tuple(range(1, head.version + 2)),  # with this record itself
                withdrawal_reason=reason,
            )
            values.pop("canonical_digest")
            append(self._records, scope, ScenarioResult.sealed(**values))
        return self._reach(scope, head.artifact_id, reason, withdrawn_by)

    def _reach(self, scope: SfxScope, artifact_id: str, reason: str, by: PrincipalRef) -> tuple[Dependent, ...]:
        results = all_results(self._records, scope)
        affected, pending = {artifact_id}, [artifact_id]
        while pending:
            source = pending.pop()
            for item in results:
                if item.artifact_id not in affected and any(ref.artifact_id == source for ref in item.upstream):
                    affected.add(item.artifact_id)
                    pending.append(item.artifact_id)
        found: dict[str, tuple[set[tuple[str, str]], set[str]]] = {}
        for receipt in all_receipts(self._records, scope):
            if receipt.result_ref is None or receipt.result_ref.artifact_id not in affected:
                continue
            steps, effects = found.setdefault(receipt.scenario_id, (set(), set()))
            steps.update((use.run_id, use.step_id) for use in receipt.steps)
            effects.update(f"{item.effect_ref}: {item.description}" for item in receipt.effects)
            self._mark(scope, receipt, reason, by)
        return tuple(
            Dependent(scenario_id, tuple(sorted(steps)), tuple(sorted(effects)))
            for scenario_id, (steps, effects) in sorted(found.items())
        )

    def _mark(self, scope: SfxScope, receipt: ResultReceipt, reason: str, by: PrincipalRef) -> None:
        if receipt.outcome == "WITHDRAWN":
            return
        values = dict(receipt)
        values.update(
            envelope(
                self._records,
                scope,
                work_item_id=receipt.work_item_id,
                scenario_id=receipt.scenario_id,
                artifact_id=receipt.artifact_id,
                by=by,
                at=self._clock(),
            ),
            outcome="WITHDRAWN",
            reason=reason,
        )
        values.pop("canonical_digest")
        append(self._records, scope, ResultReceipt.sealed(**values))

    def _used_by(self, scope: SfxScope, source: str, run_id: str | None) -> tuple[ScenarioResult, ...]:
        used: dict[tuple[str, int], ScenarioResult] = {}
        receipts = [item for item in all_receipts(self._records, scope) if item.scenario_id == source and item.steps]
        if receipts and run_id is None:
            raise HandoverRefused(
                "sfx.handover.run_missing", f"{source} uses results of others; name the run that made this one"
            )
        for receipt in receipts:
            for use in receipt.steps:
                if use.run_id != run_id or receipt.result_ref is None:
                    continue
                key = receipt.result_ref.artifact_id
                record = self._records.get(scope, key, use.result_version, ScenarioResult)
                if record is None:
                    raise HandoverRefused("sfx.handover.unknown_result", f"the used result {key} is not stored")
                used[(key, use.result_version)] = record
        return tuple(used[item] for item in sorted(used))

    @staticmethod
    def _require_not_above(level: ProofLevel | None, upstream: Sequence[ScenarioResult]) -> None:
        if level is None:
            return
        for item in upstream:
            if item.proof_level is None or PROOF_LEVELS.index(level) > PROOF_LEVELS.index(item.proof_level):
                raise HandoverRefused(
                    "sfx.handover.above_upstream",
                    f"the result cannot be {level}: {item.scenario_id}.{item.output_id} it was made from "
                    f"is {item.proof_level or 'without a proof level'}; lower the level",
                )

    @staticmethod
    def _processing_key(
        scope: SfxScope, processing: ProcessingRef | None, upstream: Sequence[ScenarioResult]
    ) -> ProcessingKey | None:
        key = None
        if processing is not None:
            if processing.scope != scope:
                raise HandoverRefused("sfx.handover.other_tenant", "the processing belongs to another customer")
            key = ProcessingKey(
                work_item_id=processing.work_item_id,
                scenario_id=processing.scenario_id,
                processing_id=processing.processing_id,
            )
        if any(item.processing is not None and item.processing != key for item in upstream):
            raise HandoverRefused(
                "sfx.handover.processing", "a result made from data of a processing is held by that processing"
            )
        return key

    def _store(
        self,
        scope: SfxScope,
        processing: ProcessingRef | None,
        body: bytes,
        media_type: str,
        by: PrincipalRef,
    ) -> None:
        if processing is None:
            self._content.put(
                StoreArtifactContentRequest(
                    tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, body=body, media_type=media_type
                )
            )
            return
        if self._plane is None:
            raise HandoverRefused(
                "sfx.handover.no_data_plane", "a result of a processing is held by the customer data plane; hand it in"
            )
        self._plane.hold_result(processing, body, media_type=media_type, principal=by)
