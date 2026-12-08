# © Artur Czarnecki. All rights reserved.

"""Sanctioned Package B strict production serve command (profile v1 + hosted runner)."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence

from intergrax.agent_distribution.venv_bundle_colocated_runtime_deployment_adapter import (
    VenvBundleColocatedRuntimeDeploymentAdapter,
)
from intergrax.applications._shared.package_b_operator_production_governance_configuration import (
    PackageBOperatorProductionGovernanceConfigurationError,
    load_package_b_operator_production_control_plane_governance_from_env,
)
from intergrax.applications._shared.package_b_strict_production_serving_environment import (
    PackageBStrictProductionServingEnvironmentError,
    load_strict_production_serving_environment_from_env,
)
from intergrax.applications._shared.process_lifecycle_resource_cleanup import (
    raise_primary_with_cleanup_errors,
)
from intergrax.applications._shared.single_node_production_profile_v1 import (
    load_single_node_production_profile_v1_from_env,
    validate_configured_single_node_production_profile_v1,
)
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingLauncherError,
    StrictProductionServingSession,
)
from intergrax.applications._shared.strict_serving_package_trust import (
    load_strict_serving_package_trust_from_env,
)
from intergrax.core.security.secret_safety import (
    REDACTED_VALUE_MARKER,
    redact_secret_shaped_values,
)
from intergrax.integrations.credentials.errors import sanitize_credential_error_message

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.single_node_profile_v1_strict_startup import (
    open_gca_strict_production_serving_session_from_single_node_production_profile_v1,
)
from governed_contractor_application.hosting import (
    run_governed_contractor_hosted_strict_production_application,
)

_LEGACY_STRICT_SERVE_MARKERS = (
    "governed_contractor_application.host.main:app",
    "host.main:app",
)
# Locates URLs inside free text; whether one carries credentials is decided by secret_safety.
_EMBEDDED_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]+")


class PackageBStrictProductionServingCommandError(RuntimeError):
    """Package B strict production serving command cannot start safely."""


class PackageBStrictProductionServingCommandFailureGroup(
    ExceptionGroup,
    PackageBStrictProductionServingCommandError,
):
    """
    Serving failure together with the command-owned session close failure.

    Keeps both errors as group members and stays a command error, so ``main`` exits 2.
    """

    def derive(self, excs: Sequence[Exception]) -> PackageBStrictProductionServingCommandFailureGroup:
        return PackageBStrictProductionServingCommandFailureGroup(self.message, excs)


def _describe_failure(exc: BaseException) -> str:
    """Operator-facing text for one failure; nested groups are expanded to their members."""
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_describe_failure(member) for member in exc.exceptions)
    return f"{type(exc).__name__}: {_redact_failure_message(str(exc))}"


def _redact_url_match(match: re.Match[str]) -> str:
    url = match.group(0)
    try:
        return str(redact_secret_shaped_values(url))
    except ValueError:
        # An unparsable URL cannot be cleared of credentials, so it is not printed.
        return REDACTED_VALUE_MARKER


def _redact_failure_message(message: str) -> str:
    """Apply the repository redactions to a whole message, ``name=value`` fragments and embedded URLs."""
    if not message.strip():
        return message
    try:
        # Check the original first: the fragment sanitizer can cut the start of a credential format.
        if redact_secret_shaped_values(message) == REDACTED_VALUE_MARKER:
            return REDACTED_VALUE_MARKER
    except ValueError:
        pass
    redacted = sanitize_credential_error_message(_EMBEDDED_URL.sub(_redact_url_match, message))
    try:
        return str(redact_secret_shaped_values(redacted))
    except ValueError:
        # Only URL parsing of the whole text raises, after no credential format matched;
        # each embedded URL has already been checked above.
        return redacted


def _reject_legacy_strict_serve_invocation() -> None:
    joined = " ".join(sys.argv)
    for marker in _LEGACY_STRICT_SERVE_MARKERS:
        if marker in joined:
            raise PackageBStrictProductionServingCommandError(
                f"legacy strict production entry {marker!r} is forbidden; "
                "use governed_contractor_application.host.package_b_strict_production_serving_command",
            )


def _close_strict_session_when_command_still_owns_shutdown(
    session: StrictProductionServingSession,
) -> BaseException | None:
    """
    Close the session when the command path still owns shutdown (before ASGI lifespan).

    ASGI lifespan may have already closed the session; idempotent for that case.
    Writer lock release remains owned by ``StrictProductionServingSession.close()``.
    """
    if session.is_closed:
        return None
    try:
        session.close()
    except BaseException as close_exc:
        return close_exc
    return None


def _reraise_with_command_owned_close_failure(
    primary_exc: BaseException,
    close_exc: BaseException | None,
) -> None:
    if close_exc is None:
        raise primary_exc
    message = "package B strict production serving command failed; errors during command-owned session close"
    if isinstance(primary_exc, PackageBStrictProductionServingCommandError) and isinstance(close_exc, Exception):
        raise PackageBStrictProductionServingCommandFailureGroup(
            f"{message}: serving failure: {_describe_failure(primary_exc)}; "
            f"session close failure: {_describe_failure(close_exc)}",
            [primary_exc, close_exc],
        ) from primary_exc
    raise_primary_with_cleanup_errors(primary_exc, [close_exc], message=message)


def _validate_operator_backend_settings(
    settings: GovernedContractorBackendSettings,
) -> None:
    if not settings.api_keys_map:
        raise PackageBStrictProductionServingCommandError(
            "production API credentials are required (GOVERNED_CONTRACTOR_BACKEND_API_KEYS_JSON or bootstrap key)",
        )
    if settings.strict_external_work_provider_id is None:
        raise PackageBStrictProductionServingCommandError(
            "provider execution remains disabled without operator provider pin: "
            "GOVERNED_CONTRACTOR_STRICT_EXTERNAL_WORK_PROVIDER_ID",
        )
    if settings.strict_external_work_provider_descriptor_digest is None:
        raise PackageBStrictProductionServingCommandError(
            "provider execution remains disabled without operator provider pin: "
            "GOVERNED_CONTRACTOR_STRICT_EXTERNAL_WORK_PROVIDER_DESCRIPTOR_DIGEST",
        )


def run_package_b_strict_production_serving_command() -> None:
    """Open profile v1 strict session and serve via the platform hosted application runner."""
    _reject_legacy_strict_serve_invocation()
    try:
        settings = GovernedContractorBackendSettings.from_env()
        _validate_operator_backend_settings(settings)
        governance = load_package_b_operator_production_control_plane_governance_from_env()
        environment = load_strict_production_serving_environment_from_env()
        serving_package_trust = load_strict_serving_package_trust_from_env()
        profile_config = load_single_node_production_profile_v1_from_env()
        validate_configured_single_node_production_profile_v1(profile_config)
        deployment_adapter = VenvBundleColocatedRuntimeDeploymentAdapter(
            trusted_artifact_parent_roots=profile_config.trusted_artifact_parent_roots,
            allow_qualification_locators=False,
        )
        session, _owned_gca, _config, _writer_hold = (
            open_gca_strict_production_serving_session_from_single_node_production_profile_v1(
                environment=environment,
                governance=governance,
                deployment_adapter=deployment_adapter,
                serving_package_trust=serving_package_trust,
            )
        )
    except (
        PackageBOperatorProductionGovernanceConfigurationError,
        PackageBStrictProductionServingEnvironmentError,
        StrictProductionServingLauncherError,
        ValueError,
    ) as exc:
        raise PackageBStrictProductionServingCommandError(str(exc)) from exc

    try:
        if not session.readiness.ready_for_traffic:
            raise PackageBStrictProductionServingCommandError(
                "strict production serving session is not ready for traffic",
            )

        run_governed_contractor_hosted_strict_production_application(
            session=session,
            settings=settings,
        )
    except PackageBStrictProductionServingCommandError as exc:
        close_exc = _close_strict_session_when_command_still_owns_shutdown(session)
        _reraise_with_command_owned_close_failure(exc, close_exc)
    except (KeyboardInterrupt, SystemExit) as exc:
        close_exc = _close_strict_session_when_command_still_owns_shutdown(session)
        _reraise_with_command_owned_close_failure(exc, close_exc)
    except BaseException as exc:
        close_exc = _close_strict_session_when_command_still_owns_shutdown(session)
        wrapped = PackageBStrictProductionServingCommandError(str(exc))
        wrapped.__cause__ = exc
        _reraise_with_command_owned_close_failure(wrapped, close_exc)


def main() -> None:
    try:
        run_package_b_strict_production_serving_command()
    except PackageBStrictProductionServingCommandError as exc:
        print(_redact_failure_message(str(exc)), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
