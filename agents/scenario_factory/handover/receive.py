# © Artur Czarnecki. All rights reserved.

"""A receiver takes a result along its confirmed link, step by step (SFP-S16-04).

A step of a run calls :meth:`ResultReceiver.take` for what it needs and
:meth:`ResultReceiver.require_step` before each later step; a refusal stops the step and says why.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from intergrax.collaborative_work.content_storage import ArtifactContentStore

from ..contracts import PrincipalRef
from ..deployment.starter import DeploymentStarter, StartOutcome
from ..deployment.suspension import SuspensionBoard
from ..intake.dataplane import CustomerDataPlane
from ..persistence import SfxArtifactStore, SfxScope
from .contracts import Outcome, ResultReceipt, ScenarioResult, StepEffect, StepUse
from .errors import HandoverRefused
from .gate import invalid, read_content, require_link, require_sources_active
from .store import all_receipts, append, envelope, read_receipt, read_result, receipt_id, specification


@dataclass(frozen=True, slots=True)
class Delivery:
    receipt: ResultReceipt
    #: ``None`` when nothing was started: refused, late or no deployment named.
    start: StartOutcome | None


class ResultReceiver:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        content: ArtifactContentStore,
        clock: Callable[[], datetime],
        plane: CustomerDataPlane | None = None,
        starter: DeploymentStarter | None = None,
        board: SuspensionBoard | None = None,
    ) -> None:
        self._records = records
        self._content = content
        self._clock = clock
        self._plane = plane
        self._starter = starter
        self._board = board

    def deliver(
        self,
        scope: SfxScope,
        result: ScenarioResult,
        receiver: str,
        *,
        by: PrincipalRef,
        deployment_id: str | None = None,
    ) -> Delivery:
        """A result arrives. The same version again adds no start: the platform queue holds one job per key."""
        stored = self._require_stored(scope, result)
        source, output_id, key = stored.scenario_id, stored.output_id, stored.result_key
        require_link(self._records, scope, receiver, source, output_id)
        previous = read_receipt(self._records, scope, receiver, source, output_id, key)
        repeated = previous is not None and previous.result_ref == stored.artifact_ref()
        found = invalid(self._records, self._content, self._plane, scope, stored)
        late = previous is not None and (
            (previous.outcome == "LATE" and repeated) or self._is_late(stored, previous.needed_by)
        )
        outcome: Outcome = found[0] if found else "LATE" if late else "ACCEPTED"
        reason = found[1] if found else "it arrived after the receiver needed it" if late else None
        receipt = self._write(
            scope,
            receiver,
            source,
            output_id,
            key,
            previous,
            by,
            outcome=outcome,
            reason=reason,
            result_ref=stored.artifact_ref(),
            repeated=(previous.repeated + 1) if previous is not None and repeated else 0,
        )
        start = None
        if outcome == "ACCEPTED" and deployment_id is not None:
            if self._starter is None:
                raise HandoverRefused("sfx.handover.no_starter", "hand in the deployment starter to start a receiver")
            start = self._starter.event(
                scope,
                receiver,
                deployment_id,
                event_type=f"sfx.result.{source}.{output_id}",
                event_id=f"{receipt.artifact_id.rsplit(':', 1)[-1]}.v{stored.version}",
            )
        return Delivery(receipt, start)

    def take(
        self,
        scope: SfxScope,
        receiver: str,
        source: str,
        output_id: str,
        result_key: str,
        *,
        run_id: str,
        step_id: str,
        by: PrincipalRef,
        needed_by: datetime | None = None,
    ) -> tuple[ScenarioResult, bytes]:
        """The result for one step. The same step again gets the same version and adds nothing."""
        require_link(self._records, scope, receiver, source, output_id)
        previous = read_receipt(self._records, scope, receiver, source, output_id, result_key)
        deadline = needed_by.isoformat() if needed_by else previous.needed_by if previous else None
        head = read_result(self._records, scope, source, output_id, result_key)
        used = next(
            (use for use in previous.steps if (use.run_id, use.step_id) == (run_id, step_id)) if previous else iter(()),
            None,
        )
        name = f"{source}.{output_id} {result_key}"

        def stop(outcome: Outcome, reason: str, result: ScenarioResult | None, code: str) -> HandoverRefused:
            self._write(
                scope,
                receiver,
                source,
                output_id,
                result_key,
                previous,
                by,
                outcome=outcome,
                reason=reason,
                result_ref=result.artifact_ref() if result else None,
                needed_by=deadline,
            )
            return HandoverRefused(code, f"step {step_id} of {receiver} stops: {name} {reason}")

        if head is None:
            if deadline is not None and self._clock() < datetime.fromisoformat(deadline):
                raise stop("WAITING", f"is not there yet; wait until {deadline}", None, "sfx.handover.not_yet")
            raise stop("MISSING", "is missing; the source has to publish it", None, "sfx.handover.missing")
        result = head
        if used is not None:
            earlier = self._records.get(scope, head.artifact_id, used.result_version, ScenarioResult)
            result = earlier if earlier is not None else head
        elif self._is_late(head, deadline) or (
            previous is not None and previous.outcome == "LATE" and previous.result_ref == head.artifact_ref()
        ):
            raise stop("LATE", f"arrived after {deadline}; a person decides what to do", head, "sfx.handover.late")
        found = invalid(self._records, self._content, self._plane, scope, result)
        if found is not None:
            raise stop(found[0], f"cannot be used: {found[1]}", result, f"sfx.handover.{found[0].lower()}")
        # A suspension ends with a resume, so it is no outcome of the result and writes no receipt.
        require_sources_active(self._records, self._board, scope, result)
        body = read_content(self._content, self._plane, scope, result)
        if body is None:
            raise stop("SOURCE_DELETED", "has no stored content", result, "sfx.handover.source_deleted")
        if used is None:
            steps = (
                *(previous.steps if previous else ()),
                StepUse(run_id=run_id, step_id=step_id, result_version=result.version),
            )
            self._write(
                scope,
                receiver,
                source,
                output_id,
                result_key,
                previous,
                by,
                outcome="ACCEPTED",
                reason=None,
                result_ref=result.artifact_ref(),
                needed_by=deadline,
                steps=steps,
            )
        return result, body

    def require_step(self, scope: SfxScope, receiver: str, *, run_id: str) -> None:
        """Before the next step of a run: everything it used is still valid and no source is suspended."""
        for receipt in all_receipts(self._records, scope):
            if receipt.scenario_id != receiver or receipt.result_ref is None:
                continue
            for use in receipt.steps:
                if use.run_id != run_id:
                    continue
                result = self._records.get(scope, receipt.result_ref.artifact_id, use.result_version, ScenarioResult)
                found = (
                    ("MISSING", "the used result is not stored")
                    if result is None
                    else invalid(self._records, self._content, self._plane, scope, result)
                )
                if result is not None and found is None:
                    require_sources_active(self._records, self._board, scope, result)
                if found is not None:
                    name = f"{receipt.source_scenario_id}.{receipt.output_id} {receipt.result_key}"
                    raise HandoverRefused(
                        f"sfx.handover.{found[0].lower()}",
                        f"run {run_id} of {receiver} stops: {name} used at step {use.step_id}: {found[1]}",
                    )

    def record_effect(
        self,
        scope: SfxScope,
        receiver: str,
        *,
        run_id: str,
        step_id: str,
        effect_ref: str,
        description: str,
        by: PrincipalRef,
    ) -> None:
        """Keep what a step did with a result, so a later withdrawal can show it; may be repeated."""
        matched = False
        effect = StepEffect(run_id=run_id, step_id=step_id, effect_ref=effect_ref, description=description)
        for receipt in all_receipts(self._records, scope):
            if receipt.scenario_id != receiver:
                continue
            if not any((use.run_id, use.step_id) == (run_id, step_id) for use in receipt.steps):
                continue
            matched = True
            if any(
                (item.run_id, item.step_id, item.effect_ref) == (run_id, step_id, effect_ref)
                for item in receipt.effects
            ):
                continue
            self._write(
                scope,
                receiver,
                receipt.source_scenario_id,
                receipt.output_id,
                receipt.result_key,
                receipt,
                by,
                effects=(*receipt.effects, effect),
            )
        if not matched:
            raise HandoverRefused(
                "sfx.handover.unknown_step", f"step {step_id} of run {run_id} of {receiver} used no result"
            )

    def _require_stored(self, scope: SfxScope, result: ScenarioResult) -> ScenarioResult:
        if (result.tenant_id, result.workspace_id) != (scope.tenant_id, scope.workspace_id):
            raise HandoverRefused("sfx.handover.other_tenant", "the result belongs to another customer; it is refused")
        stored = self._records.get(scope, result.artifact_id, result.version, ScenarioResult)
        if stored is None or stored.canonical_digest != result.canonical_digest:
            raise HandoverRefused("sfx.handover.unknown_result", "no such result version is stored here")
        return stored

    @staticmethod
    def _is_late(result: ScenarioResult, needed_by: str | None) -> bool:
        return needed_by is not None and datetime.fromisoformat(result.created_at) > datetime.fromisoformat(needed_by)

    def _write(
        self,
        scope: SfxScope,
        receiver: str,
        source: str,
        output_id: str,
        result_key: str,
        previous: ResultReceipt | None,
        by: PrincipalRef,
        **changes: Any,
    ) -> ResultReceipt:
        values: dict[str, Any] = (
            dict(previous)
            if previous is not None
            else {
                "source_scenario_id": source,
                "output_id": output_id,
                "result_key": result_key,
                "outcome": "ACCEPTED",
                "reason": None,
                "result_ref": None,
                "needed_by": None,
                "repeated": 0,
                "steps": (),
                "effects": (),
            }
        )
        values.update(changes)
        values.update(
            envelope(
                self._records,
                scope,
                work_item_id=specification(self._records, scope, receiver).work_item_id,
                scenario_id=receiver,
                artifact_id=receipt_id(receiver, source, output_id, result_key),
                by=by,
                at=self._clock(),
            )
        )
        values.pop("canonical_digest", None)
        values.pop("schema_version", None)
        receipt = ResultReceipt.sealed(**values)
        append(self._records, scope, receipt)
        return receipt
