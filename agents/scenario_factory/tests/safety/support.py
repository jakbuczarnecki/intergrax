# © Artur Czarnecki. All rights reserved.

"""REF-1 scaffold as the clean reference, and test doubles of the external scanners.

``FakeScanners`` is a test double: it runs the real ruff and answers for semgrep and
pip-audit with canned reports. The clean reference is the real scaffold output plus the
``get_contract`` override the platform scaffold does not emit yet.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint.profile import SandboxBudgets, SandboxL2Profile, compose_sandbox_profile
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter, generated_tree_digest
from agents.scenario_factory.safety import GateRequest, SubprocessToolRunner, ToolOutput
from agents.scenario_factory.safety.snapshot import TreeSnapshot, take_snapshot
from agents.scenario_factory.tests.ref1_fixtures import payloads

AGENT_MODULE = "agents/matcher/matcher_agent.py"
DOMAIN_MODULE = "agents/matcher/steps/domain_job.py"
_OVERRIDE_ANCHOR = "    async def perceive("
_OVERRIDE = """    def get_contract(self) -> AgentContract:
        return build_agent_contract()

"""


class _Approvals:
    """Test double of the approval authority."""

    def __init__(self, approval: c.ScenarioApprovalRef) -> None:
        self._approval = approval

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> c.ScenarioApprovalRef:
        return self._approval


def blueprint() -> c.ScenarioBlueprint:
    return c.ScenarioBlueprint.sealed(**payloads()[c.ScenarioBlueprint])


@cache
def _scaffold_files() -> tuple[tuple[str, bytes], ...]:
    subject = blueprint()
    request = c.EngineeringHandoffRequest.sealed(
        **{
            **payloads()[c.EngineeringHandoffRequest],
            "mode": "DETERMINISTIC_SCAFFOLD",
            "sef_intent_draft": None,
            "blueprint_ref": subject.artifact_ref(),
            "blueprint_digest": subject.canonical_digest,
            "workspace_path": subject.workspace_path,
        }
    )
    approval = c.ScenarioApprovalRef.sealed(
        **{
            **payloads()[c.ScenarioApprovalRef],
            "tenant_id": subject.tenant_id,
            "workspace_id": subject.workspace_id,
            "work_item_id": subject.work_item_id,
            "binding_id": payloads()[c.EngineeringHandoffRequest]["approval_ref"],
            "approval_kind": "BLUEPRINT_APPROVAL",
            "approved_artifact_digest": subject.canonical_digest,
        }
    )
    # The scaffold refuses a workspace inside the repository, where pytest ``tmp_path`` lives.
    with tempfile.TemporaryDirectory(prefix="sfx-safety-ref-") as directory:
        root = Path(directory)
        result = DeterministicScaffoldAdapter(_Approvals(approval)).hand_off(
            tenant_id=subject.tenant_id, request=request, blueprint=subject, workspace_root=root
        )
        return tuple((name, (root / name).read_bytes()) for name in result.generated_files)


def scaffold_files() -> dict[str, bytes]:
    return dict(_scaffold_files())


def reference_files() -> dict[str, bytes]:
    files = scaffold_files()
    text = files[AGENT_MODULE].decode("utf-8")
    text = text.replace(_OVERRIDE_ANCHOR, _OVERRIDE + _OVERRIDE_ANCHOR, 1)
    text = text.replace(
        "from matcher.capabilities import CAPABILITIES\n",
        "from matcher.capabilities import CAPABILITIES\nfrom matcher.contract import build_agent_contract\n"
        "from intergrax.contracts.agent_contract_meta import AgentContract\n",
        1,
    )
    files[AGENT_MODULE] = text.encode("utf-8")
    return files


def appended(path: str, code: str) -> dict[str, bytes]:
    """The clean reference with ``code`` injected into one module."""
    files = reference_files()
    files[path] = files.get(path, b"") + b"\n\n" + code.encode("utf-8") + b"\n"
    return files


def snapshot(directory: Path, files: dict[str, bytes]) -> TreeSnapshot:
    return take_snapshot(directory, files)


def write_tree(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return root


def profile() -> SandboxL2Profile:
    budgets = SandboxBudgets(
        max_llm_calls=1,
        max_tool_calls=1,
        max_total_tokens=1,
        max_wall_time_seconds=1,
        max_cost_minor_units=1,
        currency="EUR",
    )
    return compose_sandbox_profile(blueprint(), budgets, authority_level="L1")


def request(root: Path, files: dict[str, bytes]) -> GateRequest:
    write_tree(root, files)
    return GateRequest(
        workspace_root=root,
        tree_root=root,
        expected_tree_digest=generated_tree_digest(root),
        sandbox_profile=profile(),
        declared_files=tuple(sorted(files)),
    )


class FakeScanners:
    """Test double: real ruff, canned semgrep and pip-audit."""

    def __init__(
        self,
        *,
        missing: Sequence[str] = (),
        semgrep: ToolOutput | None = None,
        pip_audit: ToolOutput | None = None,
    ) -> None:
        self._real = SubprocessToolRunner()
        self._missing = frozenset(missing)
        self._semgrep = semgrep
        self._pip_audit = pip_audit

    def locate(self, name: str) -> str | None:
        if name in self._missing:
            return None
        if name == "ruff":
            return self._real.locate("ruff") or shutil.which("ruff")
        return str(Path(tempfile.gettempdir()) / name)

    def run(self, argv: Sequence[str], *, cwd: Path, timeout: int) -> ToolOutput:
        tool = Path(argv[0]).stem
        if tool == "semgrep":
            scanned = [item for item in argv if item.endswith(".py")]
            report = {"results": [], "errors": [], "paths": {"scanned": scanned}}
            return self._semgrep or ToolOutput(0, json.dumps(report))
        if tool == "pip-audit":
            if self._pip_audit is not None:
                return self._pip_audit
            lines = Path(argv[argv.index("--requirement") + 1]).read_text(encoding="utf-8").split()
            rows = [dict(zip(("name", "version"), line.split("=="), strict=True), vulns=[]) for line in lines]
            return ToolOutput(0, json.dumps({"dependencies": rows, "fixes": []}))
        return self._real.run(argv, cwd=cwd, timeout=timeout)
