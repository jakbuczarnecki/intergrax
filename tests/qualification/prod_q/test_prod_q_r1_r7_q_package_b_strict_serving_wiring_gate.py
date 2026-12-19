# © Artur Czarnecki. All rights reserved.

"""PROD-Q-R1-R7-Q Package B — strict serving wiring (PB-S01…PB-S06 static + fail-closed)."""

from __future__ import annotations

import subprocess
import sys
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from intergrax.applications._shared.package_b_operator_production_governance_configuration import (
    PackageBOperatorProductionGovernanceConfigurationError,
    load_package_b_operator_production_control_plane_governance_from_env,
)
from intergrax.applications._shared.settings_loader import EnvReader
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingLauncherError,
    StrictProductionServingReadiness,
    StrictProductionServingSession,
)
from tests.qualification.prod_q.test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate import (
    _minimal_strict_session_for_writer_hold_lifecycle,
    repo_root,
)

from governed_contractor_application.host import package_b_strict_production_serving_command as pb_serve_cmd

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_EXPECTED_START_HEAD: Final = "e6afb33c841217e1de235a6fc691bf47f5155ab8"
_GOVERNANCE_MODULE: Final = (
    repo_root() / "intergrax" / "applications" / "_shared" / "package_b_operator_production_governance_configuration.py"
)
_SERVE_COMMAND: Final = (
    repo_root()
    / "applications"
    / "governed_contractor_application"
    / "host"
    / "package_b_strict_production_serving_command.py"
)
_COMPOSE: Final = (
    repo_root()
    / "applications"
    / "governed_contractor_application"
    / "deploy"
    / "docker-compose-local-qualification"
    / "docker-compose.yml"
)


def test_pb_s_g00_baseline_ancestor() -> None:
    subprocess.check_call(
        ["git", "merge-base", "--is-ancestor", _EXPECTED_START_HEAD, "HEAD"],
        cwd=repo_root(),
    )


def test_pb_s01_single_governance_configuration_owner() -> None:
    text = _GOVERNANCE_MODULE.read_text(encoding="utf-8")
    assert "load_package_b_operator_production_control_plane_governance_from_env" in text
    assert "build_reference_production_control_plane_mutation_boundary" not in text
    assert "_FORBIDDEN_IN_REPO_BUNDLE_IDS" in text


def _package_b_command_ready_session() -> StrictProductionServingSession:
    session = _minimal_strict_session_for_writer_hold_lifecycle()
    session.readiness = StrictProductionServingReadiness(
        process_lifecycle_open=True,
        production_dependencies_validated=True,
        serving_state_reconciled=True,
        serving_handoff_bound=True,
        execution_admission_eligible=True,
        ready_for_traffic=True,
    )
    return session


class _AlreadyClosedStrictProductionServingSession(StrictProductionServingSession):
    """Test double: ASGI lifespan already completed session shutdown."""

    @property
    def is_closed(self) -> bool:
        return True

    def close(self) -> None:
        raise AssertionError(
            "command must not invoke close when session is already closed",
        )


def _already_closed_package_b_command_session() -> StrictProductionServingSession:
    base = _package_b_command_ready_session()
    return _AlreadyClosedStrictProductionServingSession(
        lifecycle=base.lifecycle,
        environment=base.environment,
        reconciliation=base.reconciliation,
        readiness=base.readiness,
    )


def _run_package_b_command_with_hosted_return(
    session: StrictProductionServingSession,
    *,
    on_hosted_return: object | None = None,
) -> None:
    def _hosted_return(**_kwargs: object) -> None:
        if callable(on_hosted_return):
            on_hosted_return()

    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=_hosted_return,
            ):
                pb_serve_cmd.run_package_b_strict_production_serving_command()


def _patch_package_b_serve_preamble() -> tuple[MagicMock, ...]:
    settings = MagicMock()
    settings.backend_port = 18080
    settings.api_keys_map = {"operator": "secret"}
    settings.strict_external_work_provider_id = "provider-pin"
    settings.strict_external_work_provider_descriptor_digest = "digest-pin"
    return (
        patch.object(
            pb_serve_cmd.GovernedContractorBackendSettings,
            "from_env",
            return_value=settings,
        ),
        patch.object(
            pb_serve_cmd,
            "load_package_b_operator_production_control_plane_governance_from_env",
        ),
        patch.object(pb_serve_cmd, "load_strict_production_serving_environment_from_env"),
        patch.object(pb_serve_cmd, "load_single_node_production_profile_v1_from_env"),
        patch.object(pb_serve_cmd, "validate_configured_single_node_production_profile_v1"),
        patch.object(pb_serve_cmd, "VenvBundleColocatedRuntimeDeploymentAdapter"),
        patch.object(pb_serve_cmd, "load_strict_serving_package_trust_from_env"),
        settings,
    )


def test_pb_s03_s04_sanctioned_gca_and_d4_factory_in_serve_command() -> None:
    text = _SERVE_COMMAND.read_text(encoding="utf-8")
    assert "open_gca_strict_production_serving_session_from_single_node_production_profile_v1" in text
    assert "run_governed_contractor_hosted_strict_production_application" in text
    assert "_LEGACY_STRICT_SERVE_MARKERS" in text
    assert "host.main:app" in text
    assert "open_strict_production_serving_session(" not in text

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            ["package_b_strict_production_serving_command", "host.main:app"],
        )
        with pytest.raises(
            pb_serve_cmd.PackageBStrictProductionServingCommandError,
            match="legacy strict production entry 'host.main:app'",
        ):
            pb_serve_cmd._reject_legacy_strict_serve_invocation()


def test_pb_s07_post_session_open_factory_failure_closes_session_and_releases_writer() -> None:
    session = _package_b_command_ready_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)
    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=RuntimeError("factory-fail"),
            ):
                with pytest.raises(
                    pb_serve_cmd.PackageBStrictProductionServingCommandError,
                    match="factory-fail",
                ):
                    pb_serve_cmd.run_package_b_strict_production_serving_command()
    assert release_calls == 1


def test_pb_s08_uvicorn_failure_with_failed_close_retains_writer_lock() -> None:
    session = _package_b_command_ready_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)

    def _close_raises(self: object) -> None:
        raise StrictProductionServingLauncherError("pb_close_drain_fail")

    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=OSError("hosted-bind-fail"),
            ):
                with patch.object(
                    StrictProductionServingSession,
                    "close",
                    _close_raises,
                ):
                    with pytest.raises(ExceptionGroup) as exc_info:
                        pb_serve_cmd.run_package_b_strict_production_serving_command()
    assert release_calls == 0
    grouped = exc_info.value
    assert len(grouped.exceptions) == 2
    assert any(
        isinstance(err, pb_serve_cmd.PackageBStrictProductionServingCommandError) and "hosted-bind-fail" in str(err)
        for err in grouped.exceptions
    )
    assert any(
        isinstance(err, StrictProductionServingLauncherError) and "pb_close_drain_fail" in str(err)
        for err in grouped.exceptions
    )


def test_pb_s09_command_shutdown_skips_close_when_session_already_closed() -> None:
    session = _already_closed_package_b_command_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)
    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=RuntimeError("factory-fail"),
            ):
                with pytest.raises(
                    pb_serve_cmd.PackageBStrictProductionServingCommandError,
                    match="factory-fail",
                ):
                    pb_serve_cmd.run_package_b_strict_production_serving_command()
    assert release_calls == 0


def test_pb_s10_command_shutdown_surfaces_close_incomplete_without_writer_release() -> None:
    session = _package_b_command_ready_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)
    session.lifecycle.close_process_resources()
    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=RuntimeError("factory-fail"),
            ):
                with pytest.raises(ExceptionGroup) as exc_info:
                    pb_serve_cmd.run_package_b_strict_production_serving_command()
    assert release_calls == 0
    grouped = exc_info.value
    assert len(grouped.exceptions) == 2
    assert any(
        isinstance(err, StrictProductionServingLauncherError) and "close incomplete" in str(err)
        for err in grouped.exceptions
    )


def test_pb_s11_uvicorn_normal_return_skips_close_when_session_already_closed() -> None:
    session = _already_closed_package_b_command_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)
    _run_package_b_command_with_hosted_return(session)
    assert release_calls == 0


def test_pb_s12_uvicorn_normal_return_closes_open_session_and_releases_writer() -> None:
    session = _package_b_command_ready_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)
    _run_package_b_command_with_hosted_return(session, on_hosted_return=session.close)
    assert release_calls == 1
    assert session.is_closed


def test_pb_s13_uvicorn_normal_return_surfaces_close_failure() -> None:
    session = _package_b_command_ready_session()
    release_calls = 0

    def _release_writer() -> None:
        nonlocal release_calls
        release_calls += 1

    session.bind_process_scoped_release_on_close(_release_writer)

    def _close_raises(self: object) -> None:
        raise StrictProductionServingLauncherError("post-uvicorn-close-fail")

    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=RuntimeError("hosted-runtime-fail"),
            ):
                with patch.object(
                    StrictProductionServingSession,
                    "close",
                    _close_raises,
                ):
                    with pytest.raises(
                        pb_serve_cmd.PackageBStrictProductionServingCommandError,
                        match="post-uvicorn-close-fail",
                    ):
                        pb_serve_cmd.run_package_b_strict_production_serving_command()
    assert release_calls == 0


def test_pb_s14_main_exits_2_and_reports_both_serving_and_close_failures(
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = _package_b_command_ready_session()
    secret_shaped = "AKIA" + "A" * 16

    def _close_raises(self: object) -> None:
        raise ExceptionGroup(
            "close",
            [
                StrictProductionServingLauncherError("drain-fail"),
                StrictProductionServingLauncherError(f"store-fail {secret_shaped}"),
            ],
        )

    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=RuntimeError("hosted-runtime-fail"),
            ):
                with patch.object(StrictProductionServingSession, "close", _close_raises):
                    with pytest.raises(SystemExit) as exc_info:
                        pb_serve_cmd.main()
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "hosted-runtime-fail" in stderr
    assert "drain-fail" in stderr
    assert secret_shaped not in stderr


@pytest.mark.parametrize(
    "message",
    [
        "connect failed for postgresql://fake_user:FAKE-PASSWORD@db.invalid:5432/fake today",
        "connect failed (dsn='redis://:FAKE-PASSWORD@cache.invalid:6379/0')",
        "[retry redis://fake_user:FAKE-PASSWORD@cache.invalid]",
        "login rejected, password=FAKE-PASSWORD for the fake user",
    ],
)
def test_pb_s15_failure_text_hides_dsn_and_inline_passwords(message: str) -> None:
    described = pb_serve_cmd._describe_failure(StrictProductionServingLauncherError(message))
    assert "FAKE-PASSWORD" not in described
    assert described.startswith("StrictProductionServingLauncherError: ")


@pytest.mark.parametrize(
    "message",
    [
        "token: Bearer FAKE-BEARER-SECRET-VALUE-000",
        "credential=Bearer FAKE-BEARER-SECRET-VALUE-000",
        "secret: -----BEGIN RSA PRIVATE KEY----- FAKE-BEARER-SECRET-VALUE-000",
    ],
)
def test_pb_s18_failure_text_hides_credential_formats_behind_a_name(message: str) -> None:
    described = pb_serve_cmd._describe_failure(StrictProductionServingLauncherError(message))
    assert "FAKE-BEARER-SECRET-VALUE-000" not in described
    assert described.startswith("StrictProductionServingLauncherError: ")


@pytest.mark.parametrize(
    "message",
    [
        "bind failed for https://host.invalid:8443/health",
        "https://host.invalid did not answer [attempt 1",
    ],
)
def test_pb_s16_failure_text_keeps_non_secret_message(message: str) -> None:
    described = pb_serve_cmd._describe_failure(OSError(message))
    assert described == f"OSError: {message}"


def test_pb_s17_main_redacts_serving_failure_when_close_succeeds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = _package_b_command_ready_session()
    failure = RuntimeError(
        "bind failed for postgresql://fake_user:FAKE-DSN-PASSWORD@db.invalid/fake with password=FAKE-INLINE-PASSWORD",
    )
    patches = _patch_package_b_serve_preamble()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        with patch.object(
            pb_serve_cmd,
            "open_gca_strict_production_serving_session_from_single_node_production_profile_v1",
            return_value=(session, MagicMock(), MagicMock(), MagicMock()),
        ):
            with patch.object(
                pb_serve_cmd,
                "run_governed_contractor_hosted_strict_production_application",
                side_effect=failure,
            ):
                with pytest.raises(SystemExit) as exc_info:
                    pb_serve_cmd.main()
    assert exc_info.value.code == 2
    assert session.is_closed
    stderr = capsys.readouterr().err
    assert "bind failed for" in stderr
    assert "FAKE-DSN-PASSWORD" not in stderr
    assert "FAKE-INLINE-PASSWORD" not in stderr


def test_pb_s05_missing_operator_governance_configuration_fails_closed() -> None:
    reader = EnvReader("INTERGRAX_OPERATOR_PRODUCTION_")
    with pytest.raises(PackageBOperatorProductionGovernanceConfigurationError):
        load_package_b_operator_production_control_plane_governance_from_env(env=reader)


def test_pb_s06_docker_qualification_defaults_to_sanctioned_serve_module() -> None:
    text = _COMPOSE.read_text(encoding="utf-8")
    assert "package_b_strict_production_serving_command" in text
    assert "host.main:app" not in text
