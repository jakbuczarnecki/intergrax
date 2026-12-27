# © Artur Czarnecki. All rights reserved.

"""``EvidenceResolver`` over the platform ``EvidencePersistencePort`` (runtime events).

It resolves the ``intergrax-run:`` and ``intergrax-task:`` references the sandbox runner
records. Any other scheme stays unresolved, so a fact that depends on it is refused.
"""

from __future__ import annotations

from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort

from agents.scenario_factory.canonical import canonical_digest

from .ports import ResolvedEvidence

RUN_PREFIX = "intergrax-run:"
TASK_PREFIX = "intergrax-task:"


class PlatformEventEvidence:
    """A reference resolves when the tenant has at least one persisted event for it."""

    def __init__(self, events: EvidencePersistencePort) -> None:
        self._events = events

    def resolve(self, *, tenant_id: str, workspace_id: str, evidence_ref: str) -> ResolvedEvidence | None:
        # Runtime events are tenant-scoped; the platform keeps no workspace on them.
        if evidence_ref.startswith(RUN_PREFIX):
            run_id = evidence_ref.removeprefix(RUN_PREFIX)
            ids = [str(item.event_id) for item in self._events.list_positioned_for_run(run_id, tenant_id=tenant_id)]
        elif evidence_ref.startswith(TASK_PREFIX):
            task_id = evidence_ref.removeprefix(TASK_PREFIX)
            ids = [str(item.event_id) for item in self._events.list_for_task(task_id, tenant_id=tenant_id)]
        else:
            return None
        if not ids:
            return None
        return ResolvedEvidence(evidence_ref=evidence_ref, tenant_id=tenant_id, content_digest=canonical_digest(ids))
