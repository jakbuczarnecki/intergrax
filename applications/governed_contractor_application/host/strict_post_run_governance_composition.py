# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict-host composition of post-run governance from the host's own authorities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.contracts.run_trace_store import RunTraceStore
from intergrax.logging import IntergraxLogging
from intergrax.runtime.execution.run_trace_store_factories import create_sqlite_run_trace_store
from intergrax.runtime.governance.history_evaluator import HistoryAwareEvaluator
from intergrax.runtime.governance.history_policy_config import HistoryPolicyConfig
from intergrax.runtime.governance.policy_actions import (
    AlertingPolicyAction,
    BlockingPolicyAction,
    LoggingPolicyAction,
)
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunGovernanceBinding,
    compose_post_run_governance_binding,
    configured_thresholds,
)
from intergrax.runtime.governance.production_governance_composition import (
    ProductionGovernanceInputs,
)
from intergrax.runtime.governance.sqlite_execution_metrics_store import (
    SQLiteExecutionMetricsStore,
)
from intergrax.runtime.replay.metrics import ExecutionMetricsEngine
from intergrax.runtime.replay.persisted_trace_event_store import PersistedRunTraceEventStore
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.replay_engine import ReplayEngine
from intergrax.runtime.replay.service import ReplayService
from intergrax.runtime.replay.sqlite_replay_store import (
    SQLiteReplayArtifactStore,
    SQLiteRunRecordStore,
)

from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    resolve_production_runtime_policy_bundle_from_settings,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings

STRICT_POST_RUN_GOVERNANCE_HISTORY_WINDOW = 20


def _reject_unjudgeable_history_rules(config: HistoryPolicyConfig) -> None:
    # LLM and tool counts are not persisted, so these ratios would be judged on empty data.
    rules = (
        ("llm_spike_ratio", config.llm_spike_ratio),
        ("tool_drop_ratio", config.tool_drop_ratio),
        ("step_spike_ratio", config.step_spike_ratio),
    )
    names = [name for name, value in rules if value is not None]
    if names:
        raise ValueError(
            f"strict post-run governance cannot judge history rules (counts are not persisted): {', '.join(names)}"
        )


@dataclass(frozen=True, slots=True)
class StrictPostRunGovernancePaths:
    """Explicit durable database files; there is no default and no in-memory mode."""

    trace_db_path: Path
    run_record_db_path: Path
    metrics_db_path: Path

    def __post_init__(self) -> None:
        for name, value in (
            ("trace_db_path", self.trace_db_path),
            ("run_record_db_path", self.run_record_db_path),
            ("metrics_db_path", self.metrics_db_path),
        ):
            if not isinstance(value, Path):
                raise ValueError(f"strict post-run governance requires {name} as a Path")
            text = str(value).strip()
            if text in ("", ".", ":memory:") or text.lower().startswith("file:"):
                raise ValueError(f"strict post-run governance requires an on-disk {name}")


def compose_strict_post_run_governance_binding(
    settings: GovernedContractorBackendSettings,
    *,
    tenant_id: str,
    paths: StrictPostRunGovernancePaths,
    replay_policy_config: ExecutionPolicyConfig,
    history_policy_config: HistoryPolicyConfig,
    trace_store: RunTraceStore | None = None,
) -> PostRunGovernanceBinding:
    """Compose one tenant-bound binding.

    ``paths.trace_db_path`` must be the trace database the host loop writes; a host
    passes ``trace_store`` so replay reads the very instance its loop writes.
    Thresholds come only from the two policy configs supplied by the caller.
    """
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("strict post-run governance requires tenant_id")
    if not isinstance(paths, StrictPostRunGovernancePaths):
        raise ValueError("strict post-run governance requires StrictPostRunGovernancePaths")
    if not isinstance(history_policy_config, HistoryPolicyConfig):
        raise ValueError("strict post-run governance requires history_policy_config")
    if not isinstance(replay_policy_config, ExecutionPolicyConfig):
        raise ValueError("strict post-run governance requires replay_policy_config")
    _reject_unjudgeable_history_rules(history_policy_config)
    thresholds = configured_thresholds(replay_policy_config)
    if thresholds and not replay_policy_config.block_on_breach:
        raise ValueError(
            "strict post-run governance requires block_on_breach=True when thresholds are set: " + ", ".join(thresholds)
        )
    IntergraxLogging.get_logger(__name__, component="governance").info(
        "strict post-run governance thresholds: %s",
        ", ".join(thresholds) if thresholds else "none configured",
        extra={"tenant_id": tenant_id, "configured_thresholds": list(thresholds)},
    )
    policy_bundle = resolve_production_runtime_policy_bundle_from_settings(settings)
    run_record_store = SQLiteRunRecordStore(str(paths.run_record_db_path), tenant_id=tenant_id)
    replay_engine = ReplayEngine(
        run_record_store,
        PersistedRunTraceEventStore(
            trace_store if trace_store is not None else create_sqlite_run_trace_store(paths.trace_db_path)
        ),
        SQLiteReplayArtifactStore(str(paths.run_record_db_path), tenant_id=tenant_id),
    )
    return compose_post_run_governance_binding(
        ProductionGovernanceInputs(
            policy_bundle=policy_bundle,
            replay_service=ReplayService(replay_engine),
            metrics_engine=ExecutionMetricsEngine(),
            history_evaluator=HistoryAwareEvaluator(history_policy_config),
            replay_policy_config=replay_policy_config,
            metrics_store=SQLiteExecutionMetricsStore(
                str(paths.metrics_db_path),
                tenant_id=tenant_id,
            ),
            actions=(LoggingPolicyAction(), AlertingPolicyAction(), BlockingPolicyAction()),
            history_window=STRICT_POST_RUN_GOVERNANCE_HISTORY_WINDOW,
        ),
        run_record_store=run_record_store,
    )


def compose_strict_post_run_governance_from_settings(
    settings: GovernedContractorBackendSettings,
    *,
    tenant_id: str,
    trace_db_path: Path | None,
) -> tuple[PostRunGovernanceBinding, RunTraceStore, Path]:
    """Binding plus the trace store and database the host loop must write; anything missing raises."""
    configured_trace = settings.post_run_governance_trace_db_path
    if trace_db_path is not None and configured_trace is not None and trace_db_path != configured_trace:
        raise ValueError("strict post-run governance rejects two different trace_db_path values")
    resolved_trace = trace_db_path or configured_trace
    run_record_db_path = settings.post_run_governance_run_record_db_path
    metrics_db_path = settings.post_run_governance_metrics_db_path
    replay_policy_config = settings.post_run_replay_policy_config
    history_policy_config = settings.post_run_history_policy_config
    if resolved_trace is None:
        raise ValueError("strict post-run governance requires trace_db_path")
    if run_record_db_path is None:
        raise ValueError("strict post-run governance requires settings.post_run_governance_run_record_db_path")
    if metrics_db_path is None:
        raise ValueError("strict post-run governance requires settings.post_run_governance_metrics_db_path")
    if replay_policy_config is None:
        raise ValueError("strict post-run governance requires settings.post_run_replay_policy_config")
    if history_policy_config is None:
        raise ValueError("strict post-run governance requires settings.post_run_history_policy_config")
    paths = StrictPostRunGovernancePaths(
        trace_db_path=resolved_trace,
        run_record_db_path=run_record_db_path,
        metrics_db_path=metrics_db_path,
    )
    trace_store = create_sqlite_run_trace_store(paths.trace_db_path)
    binding = compose_strict_post_run_governance_binding(
        settings,
        tenant_id=tenant_id,
        paths=paths,
        replay_policy_config=replay_policy_config,
        history_policy_config=history_policy_config,
        trace_store=trace_store,
    )
    return binding, trace_store, resolved_trace


__all__ = [
    "STRICT_POST_RUN_GOVERNANCE_HISTORY_WINDOW",
    "StrictPostRunGovernancePaths",
    "compose_strict_post_run_governance_binding",
    "compose_strict_post_run_governance_from_settings",
]
