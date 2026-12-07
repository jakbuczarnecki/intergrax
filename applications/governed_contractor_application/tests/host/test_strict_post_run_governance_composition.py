# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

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
