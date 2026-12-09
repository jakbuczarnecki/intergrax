# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.runtime_policy_bundle import (
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.governance.history_policy_config import HistoryPolicyConfig
from intergrax.runtime.governance.policy_actions import (
    AlertingPolicyAction,
    BlockingPolicyAction,
    LoggingPolicyAction,
)
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_post_run_governance_composition import (
    STRICT_POST_RUN_GOVERNANCE_HISTORY_WINDOW,
    StrictPostRunGovernancePaths,
    compose_strict_post_run_governance_binding,
)

pytestmark = pytest.mark.unit


def _settings() -> GovernedContractorBackendSettings:
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="strict-post-run-policy",
        version="1.0.0",
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
        rules=(
            PolicyBundleRule(
                rule_id="strict.allow",
                description="allow",
                effect="allow",
                match_action="create_external_work",
            ),
        ),
    )
    return replace(GovernedContractorBackendSettings.from_env(), runtime_policy_bundle=bundle)


def _paths(root: Path) -> StrictPostRunGovernancePaths:
    return StrictPostRunGovernancePaths(
        trace_db_path=root / "trace.db",
        run_record_db_path=root / "runs.db",
        metrics_db_path=root / "metrics.db",
    )


def _compose(root: Path, **overrides: object):
    arguments: dict[str, object] = {
        "tenant_id": "tenant-a",
        "paths": _paths(root),
        "replay_policy_config": ExecutionPolicyConfig(),
        "history_policy_config": HistoryPolicyConfig(),
    }
    arguments.update(overrides)
    return compose_strict_post_run_governance_binding(_settings(), **arguments)  # type: ignore[arg-type]


def test_composition_binds_host_authorities(tmp_path: Path) -> None:
    config = ExecutionPolicyConfig(block_on_breach=True)
    binding = _compose(tmp_path, replay_policy_config=config)

    service = binding.governance_service
    assert binding.replay_policy_config is config
    assert service.policy_bundle.bundle_id == "strict-post-run-policy"  # type: ignore[attr-defined]
    assert (tmp_path / "runs.db").is_file()
    assert (tmp_path / "metrics.db").is_file()
    assert (tmp_path / "trace.db").is_file()
    assert [type(a) for a in service.guard._actions] == [  # type: ignore[attr-defined]
        LoggingPolicyAction,
        AlertingPolicyAction,
        BlockingPolicyAction,
    ]


@pytest.mark.parametrize("tenant_id", ["", "   ", None])
def test_missing_tenant_raises(tmp_path: Path, tenant_id: str | None) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        _compose(tmp_path, tenant_id=tenant_id)


@pytest.mark.parametrize("field", ["trace_db_path", "run_record_db_path", "metrics_db_path"])
@pytest.mark.parametrize("value", [None, Path(""), Path(":memory:")])
def test_missing_path_raises(tmp_path: Path, field: str, value: Path | None) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_paths(tmp_path), **{field: value})


def test_missing_paths_object_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="StrictPostRunGovernancePaths"):
        _compose(tmp_path, paths=None)


def test_missing_policy_bundle_raises(tmp_path: Path) -> None:
    settings = replace(_settings(), runtime_policy_bundle=None)
    with pytest.raises(ValueError, match="runtime_policy_bundle"):
        compose_strict_post_run_governance_binding(
            settings,
            tenant_id="tenant-a",
            paths=_paths(tmp_path),
            replay_policy_config=ExecutionPolicyConfig(),
            history_policy_config=HistoryPolicyConfig(),
        )


@pytest.mark.parametrize("field", ["llm_spike_ratio", "tool_drop_ratio", "step_spike_ratio"])
def test_history_ratio_thresholds_are_rejected(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        _compose(tmp_path, history_policy_config=HistoryPolicyConfig(**{field: 2.0}))


def test_fail_on_answer_change_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fail_on_answer_change"):
        _compose(tmp_path, replay_policy_config=ExecutionPolicyConfig(fail_on_answer_change=True, block_on_breach=True))


@pytest.mark.parametrize("field", ["max_total_tokens", "max_llm_call_delta", "min_tool_calls"])
def test_unpersisted_count_thresholds_are_rejected(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        _compose(tmp_path, replay_policy_config=ExecutionPolicyConfig(block_on_breach=True, **{field: 1}))


def test_threshold_without_block_on_breach_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="block_on_breach"):
        _compose(tmp_path, replay_policy_config=ExecutionPolicyConfig(max_steps=3, block_on_breach=False))


def test_no_thresholds_is_recorded_as_evidence(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        _compose(tmp_path, replay_policy_config=ExecutionPolicyConfig())
    messages = [r.getMessage() for r in caplog.records if "strict post-run governance thresholds" in r.getMessage()]
    assert messages == ["strict post-run governance thresholds: none configured"]


def test_configured_threshold_is_recorded_as_evidence(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        _compose(tmp_path, replay_policy_config=ExecutionPolicyConfig(max_steps=3, block_on_breach=True))
    messages = [r.getMessage() for r in caplog.records if "strict post-run governance thresholds" in r.getMessage()]
    assert messages == ["strict post-run governance thresholds: max_steps"]


def test_history_window_is_twenty(tmp_path: Path) -> None:
    binding = _compose(tmp_path)
    assert STRICT_POST_RUN_GOVERNANCE_HISTORY_WINDOW == 20
    assert binding.governance_service.guard._history_window == 20  # type: ignore[attr-defined]


def test_foreign_tenant_fails_at_run_record_write_before_metrics(tmp_path: Path) -> None:
    binding = _compose(tmp_path)
    metrics_store = binding.governance_service.guard._metrics_store  # type: ignore[attr-defined]
    calls: list[str] = []
    metrics_store.get_recent = lambda *a, **k: calls.append("get_recent")  # type: ignore[method-assign]
    metrics_store.save = lambda *a, **k: calls.append("save")  # type: ignore[method-assign]

    reason = binding.failure_reason(
        tenant_id="tenant-b",
        run_id="run-1",
        agent_id="agent-1",
        started_at=1.0,
        status="completed",
        final_answer="ok",
    )

    assert reason == "post-run governance: run record save failed: ReplayStoreTenantMismatchError"
    assert calls == []
    with sqlite3.connect(tmp_path / "runs.db") as connection:
        assert connection.execute("SELECT COUNT(*) FROM replay_run_records").fetchone() == (0,)
    with sqlite3.connect(tmp_path / "metrics.db") as connection:
        assert connection.execute("SELECT COUNT(*) FROM execution_metrics").fetchone() == (0,)
