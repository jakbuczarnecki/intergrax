# © Artur Czarnecki. All rights reserved.

"""Facts one trial collects from the executor side, kept apart from sandbox observation."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence

from benchmarks.intelligence_x.schema import StrictModel, Submission
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from pydantic import Field, JsonValue

MAX_REPLY_CHARS = 4_000
MODEL_FAULT = "model"
"""Recovery key of a model fault or a lost process; a tool fault is keyed by its tool."""


class Turn(StrictModel):
    attempt: int
    reply: str | None = None
    tool: str | None = None
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    status: str
    reason: str | None = None


class Probe:
    """Mutable per-trial collector shared by the agent and the runner."""

    def __init__(self) -> None:
        self.turns: list[Turn] = []
        self.submission: Submission | None = None
        self.interrupted: str | None = None
        self.failure: str | None = None
        self.model_tokens: int = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tokens_complete = True
        self.model_calls = 0
        self.model_seconds = 0.0
        self.product_model_calls = 0
        self.product_model_seconds = 0.0
        self.tool_calls = 0
        self.duplicate_tool_calls = 0
        self._issued: set[tuple[str, str]] = set()
        self.submissions = 0
        self.first_submission_at: float | None = None
        self.faults_recovered = 0
        self.recovery_seconds = 0.0
        self._open_faults: dict[str, float] = {}
        self.served_models: set[str] = set()
        self.attempt = 1

    def start_attempt(self, attempt: int) -> None:
        self.attempt = attempt
        self.interrupted = None
        self.failure = None
        self.submission = None

    def record(
        self,
        status: str,
        *,
        reply: str | None = None,
        tool: str | None = None,
        arguments: dict[str, JsonValue] | None = None,
        reason: str | None = None,
    ) -> None:
        self.turns.append(
            Turn(
                attempt=self.attempt,
                reply=None if reply is None else reply[:MAX_REPLY_CHARS],
                tool=tool,
                arguments=arguments or {},
                status=status,
                reason=None if reason is None else reason[:MAX_REPLY_CHARS],
            )
        )

    def call_model(
        self,
        adapter: LLMAdapter,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        run_id: str | None,
        product: bool = False,
    ) -> LLMAdapterResponse:
        """The one place a model request is counted and timed, for both systems."""
        self.model_calls += 1
        self.product_model_calls += product
        started = time.monotonic()
        try:
            response = adapter.generate_messages(
                messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id
            )
        except Exception:
            self.tokens_complete = False
            self.fault(MODEL_FAULT)
            raise
        finally:
            elapsed = time.monotonic() - started
            self.model_seconds += elapsed
            if product:
                self.product_model_seconds += elapsed
        usage = response.usage
        if usage is None:
            self.tokens_complete = False
        else:
            self.model_tokens += usage.total_tokens
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
        if response.served_model:
            self.served_models.add(response.served_model)
        self.recovered(MODEL_FAULT)
        return response

    def issue_tool_call(self, tool: str, arguments: dict[str, JsonValue]) -> None:
        key = (tool, json.dumps(arguments, sort_keys=True))
        self.tool_calls += 1
        self.duplicate_tool_calls += key in self._issued
        self._issued.add(key)

    def submitted(self) -> None:
        self.submissions += 1
        if self.first_submission_at is None:
            self.first_submission_at = time.monotonic()

    def fault(self, key: str) -> None:
        """Repeated faults before a success are one episode, timed from the first."""
        self._open_faults.setdefault(key, time.monotonic())

    def recovered(self, key: str) -> None:
        since = self._open_faults.pop(key, None)
        if since is not None:
            self.faults_recovered += 1
            self.recovery_seconds += time.monotonic() - since

    @property
    def faults_unrecovered(self) -> int:
        return len(self._open_faults)
