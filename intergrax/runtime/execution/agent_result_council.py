# © Artur Czarnecki. All rights reserved.

"""Bind the existing Council to host ports for agent answers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.council_strategy import (
    CouncilDeliberationResult,
    CouncilDisagreementAnalyzer,
    CouncilStrategy,
    CouncilSynthesizer,
)
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.council_deliberation import EvidenceAdmission, execute_council_deliberation
from intergrax.runtime.execution.execution_work_port import ExecutionWorkPort
from intergrax.runtime.nexus.orchestration.graph_runner import agent_result_position_key


def bind_agent_result_council(
    *,
    strategy: CouncilStrategy,
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], AgentExecutionResult, AgentExecutionResult],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement_analyzer: CouncilDisagreementAnalyzer[AgentExecutionResult],
    synthesizer: CouncilSynthesizer[AgentExecutionResult],
    admit_evidence: EvidenceAdmission | None = None,
    escalation_authority: str | None = None,
    position_key: Callable[[AgentExecutionResult], object] | None = None,
) -> Callable[..., Awaitable[CouncilDeliberationResult[AgentExecutionResult]]]:
    """``position_key`` defaults to the agent answer key; failed participants are recorded as absent."""
    return partial(
        execute_council_deliberation,
        strategy=strategy,
        work_port=work_port,
        concurrent_work_policy=concurrent_work_policy,
        disagreement_analyzer=disagreement_analyzer,
        synthesizer=synthesizer,
        resilient_participant_failures=True,
        admit_evidence=admit_evidence,
        escalation_authority=escalation_authority,
        position_key=agent_result_position_key if position_key is None else position_key,
    )
