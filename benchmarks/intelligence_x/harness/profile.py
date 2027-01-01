# © Artur Czarnecki. All rights reserved.

"""Run profile, live-call gate and environment receipt. No environment variable is read."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

from benchmarks.intelligence_x.loader import SUITE_ROOT
from benchmarks.intelligence_x.schema import StrictModel
from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

OFFLINE_PROVIDER = "offline"
OFFLINE_MODEL = "stop-stub"
MIN_LIVE_TRIALS = 5
MIN_OFFLINE_TRIALS = 2
REPOSITORY_ROOT = SUITE_ROOT.parents[1]


class RunRefused(Exception):
    """The run must not start."""


class RunProfile(StrictModel):
    """Everything two runs must share to be matched."""

    profile_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{1,63}$")
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    live: bool
    authority: str | None = None
    temperature: float = Field(ge=0, le=2)
    max_output_tokens: int = Field(gt=0, le=32_000)
    trials_per_task: int = Field(gt=0, le=20)
    concurrency: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def _gated(self) -> RunProfile:
        authority = (self.authority or "").strip()
        if self.live and not authority:
            raise ValueError("a live run needs a named authority")
        if not self.live and (authority or self.provider != OFFLINE_PROVIDER):
            raise ValueError("an authority or a provider without the live flag is refused")
        if self.live and self.provider == OFFLINE_PROVIDER:
            raise ValueError("a live run needs a real provider")
        return self


def build_profile(
    *,
    profile_id: str,
    live: bool,
    authority: str | None,
    provider: str | None,
    model: str | None,
    temperature: float,
    max_output_tokens: int,
    trials_per_task: int | None,
) -> RunProfile:
    """Refuse unless the live flag, the authority, the provider and the model agree."""
    if live and not (authority and authority.strip() and provider and model):
        raise RunRefused("a live run needs --live, --authority, --provider and --model together")
    if not live and (authority or provider or model):
        raise RunRefused("--authority, --provider and --model are refused without --live")
    minimum = MIN_LIVE_TRIALS if live else MIN_OFFLINE_TRIALS
    trials = trials_per_task if trials_per_task is not None else minimum
    if trials < minimum:
        raise RunRefused(f"at least {minimum} trials per task are required")
    return RunProfile(
        profile_id=profile_id,
        provider=provider or OFFLINE_PROVIDER,
        model=model or OFFLINE_MODEL,
        live=live,
        authority=authority,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        trials_per_task=trials,
    )


class Environment(StrictModel):
    code_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    lock_sha256: str
    python_version: str
    platform: str
    machine: str
    harness_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    """Set only when the product checkout, named by ``code_sha``, is not the harness checkout."""

    @model_serializer(mode="wrap")
    def _omit_single_checkout(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Left out at its default, so earlier run files keep their hash.
        data: dict[str, object] = handler(self)
        if self.harness_sha is None:
            data.pop("harness_sha", None)
        return data


def git_output(*arguments: str, repository: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ("git", *arguments), cwd=repository, capture_output=True, text=True, timeout=60, check=True
    )
    return completed.stdout.strip()


def collect_environment(repository: Path = REPOSITORY_ROOT) -> Environment:
    """Exact candidate identity. A modified tree has no exact SHA and is refused."""
    if git_output("status", "--porcelain", repository=repository):
        raise RunRefused("the work tree is modified; a baseline needs an exact SHA")
    return Environment(
        code_sha=git_output("rev-parse", "HEAD", repository=repository),
        lock_sha256=hashlib.sha256((repository / "uv.lock").read_bytes()).hexdigest(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
    )
