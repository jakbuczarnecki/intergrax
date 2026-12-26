# © Artur Czarnecki. All rights reserved.

"""
Derive successful strategy patterns from independently verified outcomes (IIS-W7-02).

Composition of existing owners only: the AHI signal store and run traces are the input, the AHI
``ProcessPatternMiner`` identifies a strategy, the Memory trusted experience port stores it.
A strategy is one tool n-gram of one run. A pattern is stored knowledge: nothing here changes a
profile, routes a task or grants a permission. Thresholds are the caller's (U-07).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from enum import StrEnum
from hashlib import sha256

from intergrax.applications._shared.capability_health.redaction import sanitize_health_text
from intergrax.contracts.persisted_run_trace import PersistedRun
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceOutcomeKind,
    ExperiencePublicationConflict,
    ExperiencePublicationRequest,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    PublicationAuthorization,
    TrustedExperiencePort,
)
from intergrax.runtime.adaptive.contracts import HarnessOutcomeSignal, ProcessPatternProposal
from intergrax.runtime.adaptive.process_pattern_miner import ProcessPatternMiner, ProcessPatternMinerConfig
from intergrax.runtime.adaptive.signal_store import SignalStore
from intergrax.runtime.adaptive.trace_sequence_reader import (
    ProcessSequenceToken,
    RunProcessSequence,
    extract_tokens_from_run,
)

# The id form the W7-01 feed gives a signal of an independently verified outcome.
_VERIFIED_PREFIX = "sig_verified_"
_EXPERIENCE_PREFIX = "strategy:"
_DOMAIN_PREFIX = "strategy_pattern:"
_LIMITATION = "success frequency over verified outcomes; no baseline comparison, not a measured improvement"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}")
_NO_TOOL = "_none_"
_ANY = "any"
_UNKNOWN = "unknown"


class PatternRefusal(StrEnum):
    HISTORY_TRUNCATED = "history_truncated"
    INSUFFICIENT_SUPPORT = "insufficient_support"
    CONTRADICTED = "contradicted"
    UNSAFE_CONTENT = "unsafe_content"
    PUBLISHER_DENIED = "publisher_denied"
    ALREADY_PUBLISHED_OR_WITHDRAWN = "already_published_or_withdrawn"


class _SingleRun:
    """``TraceSequenceReader`` over one run, so the miner's support cannot repeat inside a run."""

    def __init__(self, sequence: RunProcessSequence) -> None:
        self._sequence = sequence

    def load_sequences(self, *, tenant_id: str, limit: int = 100) -> list[RunProcessSequence]:
        return [self._sequence] if tenant_id == self._sequence.tenant_id else []


def _mine_run(
    tokens: list[ProcessSequenceToken], *, tenant_id: str, run_id: str, ngram_size: int
) -> list[ProcessPatternProposal]:
    """Strategy ids of one run: tool order and human pause only, conditions are kept apart."""
    steps = [
        token.model_copy(update={"task_class": _ANY, "agent_id": _ANY, "outcome_success": True})
        for token in tokens
        if token.tool_id != _NO_TOOL
    ]
    if not steps:
        return []
    sequence = RunProcessSequence(run_id=run_id, tenant_id=tenant_id, tokens=steps)
    config = ProcessPatternMinerConfig(min_support=1, ngram_size=ngram_size, max_patterns=len(steps))
    return ProcessPatternMiner(sequence_reader=_SingleRun(sequence)).mine(tenant_id=tenant_id, config=config).proposals


def strategy_id(tool_ids: tuple[str, ...], *, human_pause: bool = False) -> str:
    """The id under which the strategy "these tools in this order" is published."""
    tokens = [
        ProcessSequenceToken(task_class=_ANY, agent_id=_ANY, tool_id=tool_id, hitl_pause=human_pause)
        for tool_id in tool_ids
    ]
    proposals = _mine_run(tokens, tenant_id=_ANY, run_id=_ANY, ngram_size=len(tokens))
    if not proposals:
        raise ValueError("a strategy needs at least one tool")
    return proposals[0].pattern_id


def _safe(value: str) -> bool:
    return bool(_IDENTIFIER.fullmatch(value)) and sanitize_health_text("strategy_pattern", value) == value


def _digest(*parts: str) -> str:
    return sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:24]


class StrategyPatternPublisher:
    """One application's patterns in one Memory scope."""

    def __init__(
        self,
        *,
        signals: SignalStore,
        traces: RunTraceReader,
        experience: TrustedExperiencePort,
        scope: ExperienceScope,
        application_id: str,
        publisher_id: str,
        domain: str,
    ) -> None:
        if not (application_id.strip() and publisher_id.strip() and domain.strip()):
            raise ValueError("application_id, publisher_id and domain must be non-empty")
        self._signals = signals
        self._traces = traces
        self._experience = experience
        self._scope = scope
        self._application_id = application_id
        self._publisher_id = publisher_id
        # A separate domain: a consumer of measured improvements never reads these by accident.
        self._domain = _DOMAIN_PREFIX + domain

    def publish(
        self,
        *,
        min_support: int,
        max_contradictions: int,
        ngram_size: int,
        retention: timedelta,
        scan_limit: int,
        revoked_signal_ids: frozenset[str],
        at: datetime,
    ) -> tuple[tuple[PublicationAuthorization, ...], tuple[tuple[str, PatternRefusal], ...]]:
        """
        Publish every pattern the verified history supports; return grants and refusals.

        A refusal names the strategy id (``""`` for the whole batch). Errors of the owners other
        than a denied publisher or an existing id are raised, not hidden.
        """
        if min_support < 1 or max_contradictions < 0 or scan_limit < 1:
            raise ValueError("min_support and scan_limit must be positive, max_contradictions non-negative")
        tenant_id = self._scope.tenant_id
        signals = self._signals.list_signals(tenant_id=tenant_id, limit=scan_limit)
        summaries = self._traces.list_runs(tenant_id, limit=scan_limit)
        # Counter-evidence could be outside a full window.
        if len(signals) >= scan_limit or len(summaries) >= scan_limit:
            return (), (("", PatternRefusal.HISTORY_TRUNCATED),)
        by_run = {
            signal.run_id: signal
            for signal in signals
            if signal.tenant_id == tenant_id
            and signal.application_id == self._application_id
            and signal.signal_id not in revoked_signal_ids
        }
        revoked_runs = {signal.run_id for signal in signals if signal.signal_id in revoked_signal_ids}

        support: dict[tuple[str, str, str, bool], dict[str, HarnessOutcomeSignal]] = {}
        failures: list[tuple[str, str | None, str | None, str]] = []
        for summary in summaries:
            if summary.tenant_id != tenant_id or summary.run_id in revoked_runs:
                continue
            run = self._traces.read_run(summary.run_id, tenant_id)
            if run.metadata.tenant_id != tenant_id:
                continue
            signal = by_run.get(summary.run_id)
            proposals = _mine_run(
                extract_tokens_from_run(run), tenant_id=tenant_id, run_id=summary.run_id, ngram_size=ngram_size
            )
            if run.metadata.error is not None or (signal is not None and not signal.validation_passed):
                failures.extend(_failures(run, signal, proposals))
            elif signal is not None and signal.signal_id.startswith(_VERIFIED_PREFIX):
                for proposal in proposals:
                    key = (
                        proposal.pattern_id,
                        signal.task_class,
                        signal.agent_id,
                        proposal.description.endswith("hitl=True"),
                    )
                    support.setdefault(key, {})[summary.run_id] = signal

        published: list[PublicationAuthorization] = []
        refused: list[tuple[str, PatternRefusal]] = []
        descriptions = self._descriptions(summaries_runs=support, ngram_size=ngram_size)
        for (pattern_id, task_class, agent_id, human_pause), runs in sorted(support.items()):
            against = [
                mode
                for failed_id, failed_class, failed_agent, mode in failures
                if failed_id == pattern_id and failed_class in (None, task_class) and failed_agent in (None, agent_id)
            ]
            models = {signal.last_llm_model for signal in runs.values()}
            conditions = (
                f"application={self._application_id}",
                f"task_class={task_class}",
                f"agent={agent_id}",
                f"hitl={str(human_pause).lower()}",
                *(f"model={model}" for model in models if len(models) == 1 and model),
            )
            family = f"{_EXPERIENCE_PREFIX}{pattern_id}:{_digest(*conditions)}:"
            if len(against) > max_contradictions:
                self._withdraw_family(task_class, family, keep=None, retention=retention, at=at, limit=scan_limit)
                refused.append((pattern_id, PatternRefusal.CONTRADICTED))
                continue
            if len(runs) < min_support:
                refused.append((pattern_id, PatternRefusal.INSUFFICIENT_SUPPORT))
                continue
            values = (self._application_id, task_class, agent_id, *(model for model in models if model))
            summary_text = descriptions.get(pattern_id)
            if summary_text is None or not all(_safe(value) for value in values):
                refused.append((pattern_id, PatternRefusal.UNSAFE_CONTENT))
                continue
            refs = tuple(sorted(signal.signal_id for signal in runs.values()))
            experience_id = family + _digest(*refs, *sorted(against))
            request = ExperiencePublicationRequest(
                scope=self._scope,
                publisher_id=self._publisher_id,
                experience_id=experience_id,
                task_class=task_class,
                domain=self._domain,
                baseline_version="none",
                candidate_version=pattern_id,
                change_summary=summary_text,
                applicable_conditions=conditions,
                # The only positive kind Memory has; ``limitations`` states what it really is.
                outcome=ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
                evaluation_refs=refs,
                failure_modes=tuple(sorted(set(against))),
                provenance_ref=f"verified_runs:{_digest(*sorted(runs), *refs)}",
                observed_at=max(signal.timestamp for signal in runs.values()),
                confidence=len(runs) / (len(runs) + len(against)),
                limitations=(_LIMITATION,),
                retention=retention,
            )
            try:
                authorization = self._experience.publish(request)
            except ExperienceAuthorizationDenied:
                refused.append((pattern_id, PatternRefusal.PUBLISHER_DENIED))
                continue
            except ExperiencePublicationConflict:
                refused.append((pattern_id, PatternRefusal.ALREADY_PUBLISHED_OR_WITHDRAWN))
                continue
            published.append(authorization)
            self._withdraw_family(task_class, family, keep=experience_id, retention=retention, at=at, limit=scan_limit)
        return tuple(published), tuple(refused)

    def applicable(
        self,
        *,
        task_class: str,
        conditions: frozenset[str],
        max_age: timedelta,
        min_confidence: float,
        limit: int,
        at: datetime,
    ) -> tuple[ExperienceReference, ...]:
        """Patterns whose every declared condition holds in ``conditions``; advisory only."""
        return tuple(
            reference
            for reference in self._retrieve(task_class, max_age, min_confidence, limit, at)
            if reference.applicable_conditions and conditions.issuperset(reference.applicable_conditions)
        )

    def withdraw_revoked(
        self,
        *,
        task_class: str,
        revoked_signal_ids: frozenset[str],
        max_age: timedelta,
        limit: int,
        at: datetime,
    ) -> tuple[str, ...]:
        """Delete the patterns resting on a revoked outcome; a legal hold keeps its record."""
        return tuple(
            reference.experience_id
            for reference in self._retrieve(task_class, max_age, 0.0, limit, at)
            if revoked_signal_ids.intersection(reference.evaluation_refs)
            and self._experience.delete(self._scope, reference.experience_id, at=at)
        )

    def _retrieve(
        self, task_class: str, max_age: timedelta, min_confidence: float, limit: int, at: datetime
    ) -> Iterator[ExperienceReference]:
        query = ExperienceRetrievalQuery(
            scope=self._scope,
            task_class=task_class,
            domain=self._domain,
            reference_time=at,
            max_age=max_age,
            min_confidence=min_confidence,
            limit=limit,
        )
        return (
            reference
            for reference in self._experience.retrieve(query)
            if reference.experience_id.startswith(_EXPERIENCE_PREFIX)
        )

    def _withdraw_family(
        self, task_class: str, family: str, *, keep: str | None, retention: timedelta, at: datetime, limit: int
    ) -> None:
        for reference in self._retrieve(task_class, retention, 0.0, limit, at):
            if reference.experience_id.startswith(family) and reference.experience_id != keep:
                self._experience.delete(self._scope, reference.experience_id, at=at)

    def _descriptions(
        self,
        *,
        summaries_runs: dict[tuple[str, str, str, bool], dict[str, HarnessOutcomeSignal]],
        ngram_size: int,
    ) -> dict[str, str]:
        """The miner's description per strategy, only where every tool id is a safe identifier."""
        found: dict[str, str] = {}
        tenant_id = self._scope.tenant_id
        for run_id in {run_id for runs in summaries_runs.values() for run_id in runs}:
            tokens = extract_tokens_from_run(self._traces.read_run(run_id, tenant_id))
            unsafe = {token.tool_id for token in tokens if token.tool_id != _NO_TOOL and not _safe(token.tool_id)}
            for proposal in _mine_run(tokens, tenant_id=tenant_id, run_id=run_id, ngram_size=ngram_size):
                tools = proposal.description.split(" tools=", 1)[1].rsplit(" hitl=", 1)[0].split(",")
                if not unsafe.intersection(tools) and all(_safe(tool) for tool in tools):
                    found[proposal.pattern_id] = proposal.description
        return found


def _failures(
    run: PersistedRun, signal: HarnessOutcomeSignal | None, proposals: list[ProcessPatternProposal]
) -> Iterator[tuple[str, str | None, str | None, str]]:
    """Strategy id, task class, agent (``None``: unknown, counts against any) and failure code."""
    if signal is not None:
        task_class, agent_id = signal.task_class, signal.agent_id
    else:
        tokens = extract_tokens_from_run(run)
        classes = {token.task_class for token in tokens} - {_UNKNOWN}
        # The extractor falls back to the user id when a trace names no agent.
        agents = {token.agent_id for token in tokens} - {_UNKNOWN, run.metadata.user_id}
        task_class = classes.pop() if len(classes) == 1 else None
        agent_id = agents.pop() if len(agents) == 1 else None
    error = run.metadata.error
    mode = "validation_failed" if error is None else error.error_type.value
    for proposal in proposals:
        yield proposal.pattern_id, task_class, agent_id, mode
