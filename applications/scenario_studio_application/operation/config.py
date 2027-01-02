# © Artur Czarnecki. All rights reserved.

"""One list of the settings of the host with what each needs; a wrong or missing one refuses the start.

A problem names the setting and the cause, never the value.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from agents.scenario_factory.blueprint import SandboxBudgets
from agents.scenario_factory.engineering import require_outside_checkout
from intergrax.contracts.api_environment import ApiEnvironment
from pydantic import ValidationError

from scenario_studio_application.host.malware import MICROSOFT_DEFENDER, build_malware_scanner
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings

PREFIX = "SCENARIO_STUDIO_"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}\Z")
#: Read by the platform settings loader; their values are checked by it when the host starts.
_PLATFORM = (
    "ROUTE_PREFIX",
    "BACKEND_HOST",
    "INCLUDE_INTERACTIONS",
    "INTERACTION_ROUTE_PREFIX",
    "INCLUDE_SCHEDULER",
    "INTERACTION_SURFACE",
    "INCLUDE_MCP",
    "MCP_MOUNT_PATH",
    "INCLUDE_TASK_CONTROL",
    "INCLUDE_QUEUE_WORKER",
    "TASK_CONTROL_ROUTE_PREFIX",
)


@dataclass(frozen=True, slots=True)
class Problem:
    setting: str
    cause: str

    def __str__(self) -> str:
        return f"{self.setting}: {self.cause}"


class ConfigurationRefused(RuntimeError):
    def __init__(self, problems: tuple[Problem, ...]) -> None:
        super().__init__("the configuration is refused; " + "; ".join(str(problem) for problem in problems))
        self.problems = problems


Check = Callable[[str, Mapping[str, str]], str | None]


@dataclass(frozen=True, slots=True)
class Setting:
    name: str
    needs: str
    check: Check
    required: bool = False


def _tenant(value: str, env: Mapping[str, str]) -> str | None:
    other = env.get("INTERGRAX_HARNESS_TENANT_ID", "").strip()
    if other and other != value:
        return "INTERGRAX_HARNESS_TENANT_ID names another tenant; unset it or make both equal"
    return None


def _environment(value: str, env: Mapping[str, str]) -> str | None:
    return None if value.lower() == ApiEnvironment.DEV.value else "the host runs in LAB only; use dev"


def _port(value: str, env: Mapping[str, str]) -> str | None:
    if value.isascii() and value.isdigit() and len(value) <= 5 and 1 <= int(value) <= 65535:
        return None
    return "not a port number from 1 to 65535"


def _origins(value: str, env: Mapping[str, str]) -> str | None:
    return "a wildcard is refused; list exact origins" if "*" in value else None


def _needs_audience(value: str, env: Mapping[str, str]) -> str | None:
    if not env.get(PREFIX + "TOKEN_AUDIENCE", "").strip():
        return f"{PREFIX}TOKEN_AUDIENCE is not set"
    return None


def _anything(value: str, env: Mapping[str, str]) -> str | None:
    return None


def _data_dir(value: str, env: Mapping[str, str]) -> str | None:
    path = Path(value)
    if path.exists() and not path.is_dir():
        return "not a directory"
    existing = next((item for item in (path, *path.resolve().parents) if item.exists()), None)
    if existing is None or not existing.is_dir() or not os.access(existing, os.W_OK):
        return "the directory cannot be created or written"
    return None


def _workspace_root(value: str, env: Mapping[str, str]) -> str | None:
    try:
        require_outside_checkout(Path(value))
    except (ValueError, RuntimeError, OSError):
        return "must be a directory outside every source checkout"
    return None


def _identifier(value: str, env: Mapping[str, str]) -> str | None:
    return None if _IDENTIFIER.match(value) else "not an identifier of at most 256 characters"


def _identifiers(value: str, env: Mapping[str, str]) -> str | None:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if parts and all(_IDENTIFIER.match(part) for part in parts):
        return None
    return "not a comma separated list of identifiers"


def _budgets(value: str, env: Mapping[str, str]) -> str | None:
    try:
        SandboxBudgets.model_validate_json(value)
    except ValidationError as error:
        first = error.errors()[0]
        where = "/".join(str(part) for part in first["loc"]) or "the document"
        return f"not valid sandbox budgets: {where}: {first['type']}"
    return None


def _authority(value: str, env: Mapping[str, str]) -> str | None:
    return None if value in ("L1", "L2") else "takes L1 or L2"


def _checkout(value: str, env: Mapping[str, str]) -> str | None:
    return None if (Path(value) / ".git").exists() else "not a source checkout (no .git in it)"


def _scanner(value: str, env: Mapping[str, str]) -> str | None:
    if value != MICROSOFT_DEFENDER:
        return f"takes {MICROSOFT_DEFENDER} or nothing"
    try:
        build_malware_scanner(value)
    except RuntimeError:
        return "Microsoft Defender is not on this machine"
    return None


def _web_dist(value: str, env: Mapping[str, str]) -> str | None:
    return None if (Path(value) / "index.html").is_file() else "no built web client there (no index.html)"


def _interval(value: str, env: Mapping[str, str]) -> str | None:
    if value.isascii() and value.isdigit() and len(value) <= 5 and int(value) >= 1:
        return None
    return "not a whole number of seconds of at least 1"


def _decisions(value: str, env: Mapping[str, str]) -> str | None:
    path = Path(value)
    if not path.is_file() and not path.is_dir():
        return "no file or directory there; the operator writes it, the host never does"
    for name in ("DATA_DIR", "WORKSPACE_ROOT"):
        root = env.get(PREFIX + name, "").strip()
        if root and path.resolve().is_relative_to(Path(root).resolve()):
            return f"lies inside {PREFIX}{name}, which the application writes; keep it outside"
    return None


SETTINGS: tuple[Setting, ...] = (
    Setting("HOST_TENANT_ID", "the one tenant this host serves", _tenant, required=True),
    Setting("IDENTITY_PROVIDER", "the identity provider that verifies bearer tokens", _needs_audience, required=True),
    Setting("TOKEN_AUDIENCE", "the audience a bearer token must name", _anything),
    Setting("BACKEND_ENV", "dev (LAB)", _environment),
    Setting("BACKEND_PORT", "a port number", _port),
    Setting("CORS_ALLOW_ORIGINS", "exact browser origins", _origins),
    Setting("DATA_DIR", "a writable directory of the durable stores", _data_dir),
    Setting("WORKSPACE_ROOT", "a directory of generated trees outside every checkout", _workspace_root),
    Setting("JOB_WORKER_PRINCIPAL_ID", "the principal engineering jobs run as", _identifier),
    Setting("SANDBOX_BUDGETS", "JSON sandbox budgets", _budgets),
    Setting("SANDBOX_AUTHORITY_LEVEL", "L1 or L2", _authority),
    Setting("MEASUREMENT_REPO_ROOT", "the source checkout a run is measured against", _checkout),
    Setting("MALWARE_SCANNER", "microsoft-defender or nothing", _scanner),
    Setting("WEB_DIST_DIR", "the built web client", _web_dist),
    Setting("SCHEDULE_WORKSPACES", "the workspaces whose diagnosis schedules the host runs", _identifiers),
    Setting("WORKER_INTERVAL_SECONDS", "seconds between two cycles of the worker", _interval),
    Setting("TEST_ADMISSION_DECISIONS", "a file or directory of TEST admission decisions (LAB)", _decisions),
)


def configuration_problems(env: Mapping[str, str]) -> tuple[Problem, ...]:
    """Every wrong, missing or unknown setting of ``env``."""
    problems: list[Problem] = []
    for setting in SETTINGS:
        name = PREFIX + setting.name
        value = env.get(name, "").strip()
        if not value:
            if setting.required:
                problems.append(Problem(name, f"not set; needs {setting.needs}"))
            continue
        cause = setting.check(value, env)
        if cause is not None:
            problems.append(Problem(name, cause))
    known = {PREFIX + name for name in (*(item.name for item in SETTINGS), *_PLATFORM)}
    for name in sorted(env):
        if name.startswith(PREFIX) and name not in known:
            problems.append(Problem(name, "unknown setting; correct the name or remove it"))
    return tuple(problems)


def checked_settings(env: Mapping[str, str] | None = None) -> ScenarioStudioApplicationSettings:
    """The settings of the environment, refused as a whole when any of them is wrong."""
    problems = configuration_problems(os.environ if env is None else env)
    if problems:
        raise ConfigurationRefused(problems)
    return ScenarioStudioApplicationSettings.from_env()
