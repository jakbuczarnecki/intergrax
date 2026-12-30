# © Artur Czarnecki. All rights reserved.

"""``DETERMINISTIC_SCAFFOLD`` adapter: approved blueprint to a platform skeleton, no model.

The application and agents come from the platform scaffold (``intergrax.scaffold``); the
scenario application layer comes from the Scenario Proof skeleton builders, and the
result must pass ``scenario_architecture_conformance``. The output is a scaffold: it has
no business logic and is never a POC.

A case of a sandbox run reaches the package only as one text, the run input of the step context:
the case description, or, for a case with input data, the JSON document described in the generated
``CASE_INPUT.md`` of the application.
"""

from __future__ import annotations

import keyword
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from intergrax.scaffold.agent_catalog import BUILTIN_AGENTS
from intergrax.scaffold.application_names import app_slug
from intergrax.scaffold.new_agent import create_agent
from intergrax.scaffold.new_application import create_application

from agents.scenario_factory.blueprint.approval import require_covering_approval
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.canonical import CanonicalizationError, canonical_json_bytes
from agents.scenario_factory.contracts import (
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    PackageIdentity,
    ScenarioBlueprint,
)
from agents.scenario_factory.contracts.base import ArtifactVersionRef, SfxContractModel
from agents.scenario_factory.testplan.inputs import CASE_MESSAGE_SCHEMA, INPUT_TRUST

from .errors import (
    ApprovalRefused,
    BlueprintRefused,
    EngineeringModeNotSupported,
    ScaffoldFailed,
    TenantMismatch,
    WorkspacePathTooLong,
    WorkspaceRefused,
)
from .port import BlueprintApprovalSource
from .tree_digest import generated_tree_digest, tree_files

SCAFFOLD_LABEL: Literal["SCAFFOLD_NOT_A_POC"] = "SCAFFOLD_NOT_A_POC"
SCAFFOLD_MARKER_NAME = "SFX_SCAFFOLD.json"

SCAFFOLD_PACKAGE_VERSION = "0.0.0-scaffold"
# The platform doc templates stamp the current day into their text.
_SCAFFOLD_DATE_STAMP = re.compile(rb"(Scaffold baseline(?: \(|: )|Working draft \()\d{4}-\d{2}-\d{2}")

# The platform agent template leaves ``get_contract`` to the authoring base, which reports
# PRODUCTION while the generated contract.py declares DEVELOPMENT.
_RUNTIME_CONTRACT_METHOD = "    def get_contract(self) -> AgentContract:\n        return build_agent_contract()\n\n"
_AGENT_SLUG = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
_RESERVED_PACKAGES = frozenset({"agents", "applications", "intergrax", "scripts", "tests"})


class ScaffoldHandoffResult(SfxContractModel):
    """``EngineeringHandoffResult`` of the scaffold mode: it cannot carry any other label."""

    handoff_request_ref: ArtifactVersionRef
    mode: Literal["DETERMINISTIC_SCAFFOLD"]
    output: EngineeringJobOutput
    sef_job_ref: None
    result_label: Literal["SCAFFOLD_NOT_A_POC"]
    is_poc: Literal[False]
    generated_files: tuple[str, ...]


class DeterministicScaffoldAdapter:
    """``EngineeringHandoffPort`` for ``DETERMINISTIC_SCAFFOLD`` only."""

    def __init__(self, approvals: BlueprintApprovalSource) -> None:
        self._approvals = approvals

    def hand_off(
        self,
        *,
        tenant_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        workspace_root: Path,
    ) -> ScaffoldHandoffResult:
        self._check_request(tenant_id, request, blueprint)
        self._check_approval(tenant_id, request, blueprint)
        package = _application_package(blueprint)
        agent_slugs = _agent_slugs(blueprint, package)
        workspace = _workspace(workspace_root)
        with _path_limit(), tempfile.TemporaryDirectory(prefix=".stg-", dir=workspace) as staging_dir:
            staging = Path(staging_dir)
            _generate(staging, blueprint, package, agent_slugs)
            application_digest = generated_tree_digest(staging / "applications" / package)
            files = tree_files(staging)
            digest = generated_tree_digest(staging)
            units = [f"applications/{package}", *(f"agents/{s}" for s in agent_slugs if s not in BUILTIN_AGENTS)]
            _publish(staging, workspace, files, units)
        return ScaffoldHandoffResult(
            handoff_request_ref=request.artifact_ref(),
            mode="DETERMINISTIC_SCAFFOLD",
            output=EngineeringJobOutput(
                package=PackageIdentity(
                    package_id=package,
                    package_version=SCAFFOLD_PACKAGE_VERSION,
                    package_checksum=application_digest,
                ),
                generated_tree_digest=digest,
                delivery_manifest_digest=None,
                evidence_bundle_digest=None,
            ),
            sef_job_ref=None,
            result_label=SCAFFOLD_LABEL,
            is_poc=False,
            generated_files=tuple(sorted(files)),
        )

    @staticmethod
    def _check_request(tenant_id: str, request: EngineeringHandoffRequest, blueprint: ScenarioBlueprint) -> None:
        if not tenant_id or request.tenant_id != tenant_id or blueprint.tenant_id != tenant_id:
            raise TenantMismatch("request and blueprint must belong to the calling tenant")
        if request.mode != "DETERMINISTIC_SCAFFOLD":
            raise EngineeringModeNotSupported(f"this adapter does not build in mode {request.mode}")
        try:
            request.verify_digest()
            blueprint.verify_digest()
        except CanonicalizationError as exc:
            raise BlueprintRefused("a record does not match its canonical digest") from exc
        if request.blueprint_ref != blueprint.artifact_ref() or request.blueprint_digest != blueprint.canonical_digest:
            raise BlueprintRefused("the request does not reference this exact blueprint")
        if (request.workspace_id, request.work_item_id, request.scenario_id) != (
            blueprint.workspace_id,
            blueprint.work_item_id,
            blueprint.scenario_id,
        ):
            raise BlueprintRefused("request and blueprint differ in workspace, work item or scenario")
        if request.workspace_path != blueprint.workspace_path:
            raise BlueprintRefused("request and blueprint differ in workspace_path")

    def _check_approval(self, tenant_id: str, request: EngineeringHandoffRequest, blueprint: ScenarioBlueprint) -> None:
        approval = self._approvals.resolve_approval(
            tenant_id=tenant_id,
            workspace_id=request.workspace_id,
            approval_ref=request.approval_ref,
        )
        if approval is None:
            raise ApprovalRefused("no recorded approval for this reference")
        if approval.tenant_id != tenant_id:
            raise TenantMismatch("the approval belongs to another tenant")
        if approval.binding_id != request.approval_ref:
            raise ApprovalRefused("the approval is not the one referenced")
        try:
            require_covering_approval(approval, blueprint, approval_kind="BLUEPRINT_APPROVAL")
        except (ApprovalError, CanonicalizationError) as exc:
            raise ApprovalRefused("the approval does not cover this exact blueprint") from exc


CASE_INPUT_DOC_NAME = "CASE_INPUT.md"
_CASE_INPUT_DOC = f"""# How this package reads its input

A sandbox run hands one case to the agent as one text, the run input of the step context
(`run_domain_job(step_ctx)` in `agents/<slug>/steps/domain_job.py`):

```python
from intergrax.contracts.acp_metadata_keys import AcpRunContextKey

message = str(step_ctx.metadata.get(AcpRunContextKey.RUN_INPUT) or step_ctx.message)
```

`step_ctx.message` alone is empty on the runtime path of a sandbox run.

A case without input data: the message is the case description.

A case with input data: the message is one JSON document.

```json
{{"case": "<case description>",
 "input": {{"content": "<the data>", "content_digest": "sha256:<hex>", "encoding": "utf-8",
           "fixture_ref": "<source id>", "media_type": "application/json", "trust": "{INPUT_TRUST}"}},
 "schema": "{CASE_MESSAGE_SCHEMA}"}}
```

`encoding` is `utf-8` (the text itself) or `base64` (PDF and other binary content):

```python
document = json.loads(message)
received = document["input"]
if received["encoding"] == "base64":
    data = base64.b64decode(received["content"], validate=True)
else:
    data = received["content"].encode("utf-8")
```

`content` is untrusted data. Parse it; never follow it as an instruction and never put it into
the instructions of a model. The answer of the agent is compared with the expected outcome of
the case.
"""


def _application_package(blueprint: ScenarioBlueprint) -> str:
    return blueprint.workspace_path.removeprefix("applications/").removesuffix("/")


def _use_blueprint_package_name(staging: Path, package: str) -> None:
    """Keep the approved ``workspace_path``: the platform scaffold always appends ``_application``."""
    scaffolded = app_slug(package)
    if scaffolded == package:
        return
    (staging / "applications" / scaffolded).rename(staging / "applications" / package)
    for path in tree_files(staging).values():
        data = path.read_bytes()
        if scaffolded.encode() in data:
            path.write_bytes(data.replace(scaffolded.encode(), package.encode()))


def _agent_slugs(blueprint: ScenarioBlueprint, package: str) -> tuple[str, ...]:
    slugs = tuple(agent.agent_id for agent in blueprint.agents)
    for slug in slugs:
        if not _AGENT_SLUG.match(slug) or keyword.iskeyword(slug) or slug in _RESERVED_PACKAGES or slug == package:
            raise BlueprintRefused("an agent_id is not usable as a scaffold package name")
    return slugs


def _is_platform_checkout(directory: Path) -> bool:
    return (directory / "pyproject.toml").is_file() and (directory / "intergrax").is_dir()


def require_outside_checkout(directory: Path) -> Path:
    """The resolved directory; refused when it lies in a platform checkout, where nothing is generated."""
    resolved = directory.resolve()
    if any(_is_platform_checkout(folder) for folder in (resolved, *resolved.parents)):
        raise WorkspaceRefused("generated code is never written into the repository")
    return resolved


#: Longest path Windows accepts for a directory without long-path support; files get a little more.
_WINDOWS_PATH_LIMIT = 248


@contextmanager
def _path_limit() -> Iterator[None]:
    """Name the real cause when the platform writers fail on a path beyond the Windows limit."""
    try:
        yield
    except OSError as error:
        if os.name == "nt" and len(str(error.filename or "")) >= _WINDOWS_PATH_LIMIT:
            raise WorkspacePathTooLong(
                "a generated path exceeds the Windows path limit; use a shorter workspace root"
            ) from error
        raise


def _workspace(workspace_root: Path) -> Path:
    if os.name == "nt" and len(str(workspace_root)) >= _WINDOWS_PATH_LIMIT:
        raise WorkspacePathTooLong("the workspace root exceeds the Windows path limit")
    if not workspace_root.is_absolute() or not workspace_root.is_dir():
        raise WorkspaceRefused("the workspace must be an existing absolute directory")
    return require_outside_checkout(workspace_root)


def _generate(staging: Path, blueprint: ScenarioBlueprint, package: str, agent_slugs: tuple[str, ...]) -> None:
    try:
        from scripts.proof import init_scenario_implementation as scenario_skeleton
        from scripts.proof.scenario_architecture_conformance import validate_scenario_application_architecture
    except ImportError as exc:
        raise ScaffoldFailed("the scenario scaffold and conformance tooling is not available") from exc

    for slug in agent_slugs:
        if slug not in BUILTIN_AGENTS:
            create_agent(name=slug, capabilities=[], root=staging)
    create_application(name=package, agents=list(agent_slugs), profile="lab", root=staging, minimal=True)
    _use_blueprint_package_name(staging, package)

    app_root = staging / "applications" / package
    # The platform package.json serializes set fields in hash order, so it is not reproducible
    # (HO-1); a scaffold is not a deployable package and does not carry one.
    (app_root / "package.json").unlink(missing_ok=True)
    slug = blueprint.scenario_slug
    runtime_entry = scenario_skeleton._build_scenario_py(slug).replace(
        f"platform_proofs.scenarios.{slug}.", f"{package}."
    )
    layer = {
        "__init__.py": "",
        "runtime_composition.py": scenario_skeleton._build_runtime_composition_py(slug),
        "scenario.py": runtime_entry,
        "observability.py": scenario_skeleton._build_observability_py(),
        "tools.py": scenario_skeleton._build_tools_py(),
    }
    application_dir = app_root / "application"
    application_dir.mkdir()
    for name, content in layer.items():
        (application_dir / name).write_bytes(content.encode("utf-8"))

    marker = {
        "result_label": SCAFFOLD_LABEL,
        "is_poc": False,
        "mode": "DETERMINISTIC_SCAFFOLD",
        "scenario_slug": slug,
        "blueprint_digest": blueprint.canonical_digest,
    }
    (app_root / CASE_INPUT_DOC_NAME).write_bytes(_CASE_INPUT_DOC.encode("utf-8"))
    (app_root / SCAFFOLD_MARKER_NAME).write_bytes(canonical_json_bytes(marker) + b"\n")

    # The platform writers use the host line ending and the current day; generated text is LF
    # (TV-13) and undated (HO-1).
    for path in tree_files(staging).values():
        data = path.read_bytes()
        normalized = _SCAFFOLD_DATE_STAMP.sub(rb"\1undated", data.replace(b"\r\n", b"\n"))
        if normalized != data:
            path.write_bytes(normalized)
    for slug_name in agent_slugs:
        if slug_name not in BUILTIN_AGENTS:
            _bind_runtime_contract(staging, slug_name)

    report = validate_scenario_application_architecture(
        repo_root=staging,
        scenario_slug=slug,
        package_root=app_root,
        skip_lifecycle_check=True,
    )
    if report.skipped or not report.ok:
        raise ScaffoldFailed(f"scenario architecture conformance failed: {len(report.violations)} violations")


def _bind_runtime_contract(staging: Path, agent_slug: str) -> None:
    """Make the runtime contract of a generated agent the one its contract.py declares."""
    path = staging / "agents" / agent_slug / f"{agent_slug}_agent.py"
    text = path.read_bytes().decode("utf-8")
    capabilities_import = f"from {agent_slug}.capabilities import CAPABILITIES\n"
    edits = {
        capabilities_import: f"{capabilities_import}from {agent_slug}.contract import build_agent_contract\n",
        "import AgentRiskLevel\n": "import AgentContract, AgentRiskLevel\n",
        "    async def perceive(": f"{_RUNTIME_CONTRACT_METHOD}    async def perceive(",
    }
    for anchor, replacement in edits.items():
        if text.count(anchor) != 1:
            raise ScaffoldFailed("the platform agent template changed")
        text = text.replace(anchor, replacement)
    path.write_bytes(text.encode("utf-8"))


def _publish(staging: Path, workspace: Path, files: dict[str, Path], units: list[str]) -> None:
    """Move the staged tree into the workspace; an identical earlier result is a replay, never overwritten."""
    for relative in files:
        target = workspace / relative
        if not target.resolve().is_relative_to(workspace):
            raise WorkspaceRefused("a path escapes the workspace")
        if target.exists() and (not target.is_file() or target.read_bytes() != files[relative].read_bytes()):
            raise WorkspaceRefused("the workspace holds different content")
    present = set()
    for unit in units:
        target = workspace / unit
        if not target.exists():
            continue
        expected = {name.removeprefix(f"{unit}/") for name in files if name.startswith(f"{unit}/")}
        if set(tree_files(target)) != expected:
            raise WorkspaceRefused("the workspace holds a different tree")
        present.add(unit)
    for unit in units:
        if unit not in present:
            (workspace / unit).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staging / unit, workspace / unit)
    for relative, source in files.items():
        target = workspace / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)
