# © Artur Czarnecki. All rights reserved.

"""Facts one trial collects from the executor side, kept apart from sandbox observation."""

from __future__ import annotations

from benchmarks.intelligence_x.schema import StrictModel, Submission
from pydantic import Field, JsonValue

MAX_REPLY_CHARS = 4_000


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
        self.tokens_complete = True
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

    def add_usage(self, tokens: int | None, served_model: str | None) -> None:
        if tokens is None:
            self.tokens_complete = False
        else:
            self.model_tokens += tokens
        if served_model:
            self.served_models.add(served_model)
