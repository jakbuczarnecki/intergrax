# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Inbound interaction intake → Task (+ optional execution) (§18)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from intergrax.core.security.security_configuration import INBOUND_VERIFIER_MISSING, SecurityConfigurationError
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.runtime.interactions.adapter_contract import InteractionAdapter
from intergrax.runtime.interactions.factory import create_interaction_adapter, intake_payload_to_task
from intergrax.runtime.interactions.http_intake import parse_inbound_http_body
from intergrax.runtime.interactions.metadata_keys import INTERACTION_CHANNEL_KEY
from intergrax.runtime.interactions.task_executor import TaskExecutor
from intergrax.runtime.interactions.verification.contract import InboundRequestVerifier, NullInboundRequestVerifier
from intergrax.runtime.task.task import Task, TaskResult


@runtime_checkable
class TaskPreparationExecutor(TaskExecutor, Protocol):
    def prepare(self, task: Task) -> Task: ...


class InboundTenantConflictError(ValueError):
    """The payload asserts a tenant other than the one the host bound to the request."""


@dataclass(frozen=True)
class InteractionIntakeResult:
    task: Task
    executed: bool
    result: TaskResult | None = None


class InteractionIntakeService:
    """Parse vendor payloads (Slack / Teams / lab JSON) and optionally execute via TaskExecutor."""

    def __init__(
        self,
        *,
        task_executor: TaskExecutor | None = None,
        adapter: InteractionAdapter | None = None,
        verifier: InboundRequestVerifier | None = None,
        task_enricher: Callable[[Task], Task] | None = None,
        lab_opt_in: LabSelectorOptIn | None = None,
        tenant_authority: Callable[[object], str] | None = None,
    ) -> None:
        """``tenant_authority`` binds the HTTP request to a tenant; client values never choose it."""
        self.tenant_authority = tenant_authority
        self._adapter = adapter or create_interaction_adapter()
        if verifier is None:
            if lab_opt_in is None:
                raise SecurityConfigurationError(
                    item="inbound_verifier",
                    reason_code=INBOUND_VERIFIER_MISSING,
                    message="inbound request verifier is required",
                )
            self._verifier = NullInboundRequestVerifier()
        else:
            self._verifier = verifier
        self._task_executor = task_executor
        self._task_enricher = task_enricher

    def _prepare_task(self, task: Task) -> Task:
        if self._task_executor is not None and isinstance(self._task_executor, TaskPreparationExecutor):
            return self._task_executor.prepare(task)
        if self._task_enricher is not None:
            return self._task_enricher(task)
        return task

    async def intake_http(
        self,
        *,
        headers: Mapping[str, str],
        body: bytes,
        content_type: str,
        tenant_id: str,
        execute: bool = False,
    ) -> InteractionIntakeResult:
        self._verifier.verify(headers=headers, body=body)
        payload = parse_inbound_http_body(content_type=content_type, body=body)
        if self.tenant_authority is None:
            return await self.intake_payload(payload, tenant_id=tenant_id, execute=execute)
        asserted = payload.get("tenant_id")
        if asserted and str(asserted) != tenant_id:
            raise InboundTenantConflictError("tenant_id in payload conflicts with the bound tenant")
        return await self.intake_payload(payload, tenant_id=tenant_id, execute=execute, tenant_is_bound=True)

    async def intake_payload(
        self,
        payload: dict,
        *,
        tenant_id: str,
        execute: bool = False,
        tenant_is_bound: bool = False,
    ) -> InteractionIntakeResult:
        task = intake_payload_to_task(
            payload,
            tenant_id=tenant_id,
            adapter=self._adapter,
        )
        if tenant_is_bound:
            task = task.model_copy(update={"tenant_id": tenant_id})
        if not execute:
            task = self._prepare_task(task)
            return InteractionIntakeResult(task=task, executed=False)
        if self._task_executor is None:
            raise ValueError("Task executor is not configured for execute=true")
        if self._task_enricher is not None:
            task = self._task_enricher(task)
        result = await self._task_executor.execute(task)
        return InteractionIntakeResult(task=task, executed=True, result=result)

    @staticmethod
    def interaction_channel(task: Task) -> str:
        return str(task.metadata.get(INTERACTION_CHANNEL_KEY) or "")
