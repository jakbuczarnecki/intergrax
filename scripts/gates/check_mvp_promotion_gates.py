#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""MVP promotion readiness gates G0-G2 (MVP-EVOL.1) with governance-owned authorization.

PDC-D5-R014 / ADR-PDC-05: evaluation is advisory. This script reports readiness and can
only ever *deny*. It never authorizes a promotion by itself:

- G0 and G2 check that the required modules exist **and define** the required symbols
  (file existence alone no longer satisfies a gate);
- G1 (evaluation baseline) is an advisory input: it must be present, but it is never
  sufficient and it never contributes to authorization;
- authorization is granted only by a promotion authorization record
  ``governance/promotions/<id>.md`` that matches the promotion subject exactly (agent,
  version, revision digest, source -> target stage) and carries an Operator ``Approved:``
  line inside its ``## Approved`` section. The record is read from the commit that
  ``refs/heads/development`` of ``origin`` points to, never from the working tree or the
  current branch. ``governance/promotions/`` is not agent-mergeable (merge policy default
  deny), so a record reaches that branch only through an Operator merge.

Record format::

    ## Promotion subject

    Agent: <agent id>
    Version: <agent version>
    Revision digest: sha256:<64 hex>
    Source stage: dev|staging
    Target stage: staging|production

    ## Approved

    Approved: Operator @ <ISO date or date-time>

The ``## Approved`` section holds that line and nothing else; a record containing code
fences or ``<`` is refused.

Limit: the check is only as trustworthy as the checkout that runs it (this script, the
``origin`` remote configuration and the local git installation).
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intergrax.runtime.architecture.agent_promotion import (  # noqa: E402
    PromotionStage,
    is_allowed_stage_transition,
)

_APPROVED_SECTION = re.compile(r"^## Approved[ \t]*\n(?P<body>.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
_SUBJECT_SECTION = re.compile(r"^## Promotion subject[ \t]*\n(?P<body>.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
_SUBJECT_LINE = re.compile(r"^(?P<key>[A-Za-z][A-Za-z ]*):[ \t]*(?P<value>.*?)[ \t]*$", re.MULTILINE)
_OPERATOR_APPROVAL = re.compile(
    r"Approved: Operator @ \d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})?)?[ \t]*"
)
# A record is a plain machine-read document: anything that can quote or hide text refuses it.
_QUOTING_MARKUP = ("```", "~~~", "<")
_RECORD_PATH = re.compile(r"^governance/promotions/[A-Za-z0-9][A-Za-z0-9._-]*\.md$")
_REVISION_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_TRUSTED_REF = "refs/heads/development"
_GIT_REDIRECTS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


@dataclass(frozen=True)
class PromotionSubject:
    """What exactly is being promoted; the authorization record must name all of it."""

    agent_id: str
    agent_version: str
    revision_digest: str
    source_stage: str
    target_stage: str

    def record_fields(self) -> dict[str, str]:
        return {
            "Agent": self.agent_id,
            "Version": self.agent_version,
            "Revision digest": self.revision_digest,
            "Source stage": self.source_stage,
            "Target stage": self.target_stage,
        }


def _exists(relative: str, root: Path = REPO_ROOT) -> bool:
    return (root / relative).is_file()


def _defines(relative: str, names: tuple[str, ...], root: Path = REPO_ROOT) -> list[str]:
    """Return the names from ``names`` that ``relative`` does not define at module level."""
    path = root / relative
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return list(names)
    defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    return [name for name in names if name not in defined]


def _check_modules(required: dict[str, tuple[str, ...]], label: str, root: Path) -> tuple[bool, str]:
    missing = [path for path in required if not _exists(path, root)]
    if missing:
        return False, f"missing {label}: {', '.join(missing)}"
    absent = [f"{path}:{name}" for path, names in required.items() for name in _defines(path, names, root)]
    if absent:
        return False, f"{label} lack required definitions: {', '.join(absent)}"
    return True, ""


def gate_g0_runnable(root: Path = REPO_ROOT) -> tuple[bool, str]:
    required: dict[str, tuple[str, ...]] = {
        "intergrax/scaffold/cli.py": ("main", "build_parser"),
        "intergrax/cli/doctor.py": ("run_doctor",),
        "intergrax/cli/run.py": ("run_command",),
        "applications/lab_application/host/factory.py": ("create_lab_application",),
    }
    ok, detail = _check_modules(required, "runnable artifacts", root)
    return (True, "scaffold + lab host present") if ok else (False, detail)


def gate_g1_eval_baseline(root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Advisory input: evaluation modules present and defining their contracts."""
    required: dict[str, tuple[str, ...]] = {
        "intergrax/runtime/architecture/evaluation_automation.py": ("evaluate_automated_results",),
        "intergrax/runtime/architecture/online_evaluation_registry.py": ("FileOnlineEvaluationRegistry",),
        "scripts/maintenance/check_harness_evaluation_wiring.py": (),
    }
    ok, detail = _check_modules(required, "evaluation baseline", root)
    return (True, "evaluation control plane present (advisory input)") if ok else (False, detail)


def gate_g2_policy(root: Path = REPO_ROOT) -> tuple[bool, str]:
    required: dict[str, tuple[str, ...]] = {
        "intergrax/contracts/resilience_policy.py": ("ResiliencePolicy", "default_resilience_policy"),
        "intergrax/contracts/autonomy_level.py": ("AutonomyLevel",),
        "intergrax/runtime/policy/autonomy_resolver.py": ("resolve_effective_autonomy", "tool_allowed_for_autonomy"),
        "scripts/maintenance/check_harness_resilience_policy.py": ("main",),
    }
    ok, detail = _check_modules(required, "policy modules", root)
    return (True, "resilience + autonomy policy present") if ok else (False, detail)


def _subject_error(subject: PromotionSubject) -> str:
    if any(not value or value != value.strip() or "\n" in value for value in subject.record_fields().values()):
        return "promotion subject is incomplete or malformed"
    if _REVISION_DIGEST.fullmatch(subject.revision_digest) is None:
        return "revision digest must be sha256:<64 lowercase hex>"
    try:
        source, target = PromotionStage(subject.source_stage), PromotionStage(subject.target_stage)
    except ValueError:
        return "unknown promotion stage"
    if not is_allowed_stage_transition(source, target):
        return f"unsupported promotion path: {subject.source_stage} -> {subject.target_stage}"
    return ""


def _git(trust_root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    env = {key: value for key, value in os.environ.items() if key not in _GIT_REDIRECTS}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", "--no-replace-objects", *args],
        cwd=trust_root,
        env=env,
        capture_output=True,
        check=False,
        timeout=60,
    )


def read_trusted_record(path: str, trust_root: Path = REPO_ROOT) -> str | None:
    """Return ``path`` as committed on ``origin``'s development branch, or ``None``.

    The commit id is asked from the remote itself, so a stale or locally rewritten
    ``origin/development`` ref is never consulted. Any failure yields ``None``.
    """
    try:
        listed = _git(trust_root, "ls-remote", "--exit-code", "origin", _TRUSTED_REF)
        heads = [line.split() for line in listed.stdout.decode("utf-8").splitlines()]
        commits = [head[0] for head in heads if len(head) == 2 and head[1] == _TRUSTED_REF]
        if listed.returncode != 0 or len(commits) != 1:
            return None
        commit = commits[0]
        if _git(trust_root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            _git(trust_root, "fetch", "--quiet", "--no-tags", "origin", _TRUSTED_REF)
        blob = _git(trust_root, "cat-file", "blob", f"{commit}:{path}")
        if blob.returncode != 0:
            return None
        return blob.stdout.decode("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired):
        return None


def promotion_authorization(
    subject: PromotionSubject | None,
    record: str | None,
    trust_root: Path = REPO_ROOT,
) -> tuple[bool, str]:
    """Authorize ``subject`` only from a matching Operator record on origin development."""
    if subject is None:
        return False, "no complete promotion subject supplied"
    if not record:
        return False, "no promotion authorization record supplied"
    error = _subject_error(subject)
    if error:
        return False, error
    if _RECORD_PATH.fullmatch(record) is None:
        return False, "authorization record must be governance/promotions/<id>.md"
    text = read_trusted_record(record, trust_root)
    if text is None:
        return False, f"authorization record is not readable from origin {_TRUSTED_REF}"
    if any(marker in text for marker in _QUOTING_MARKUP):
        return False, "record must not contain code fences or HTML"
    subjects = _SUBJECT_SECTION.findall(text)
    approvals = _APPROVED_SECTION.findall(text)
    if len(subjects) != 1 or len(approvals) != 1:
        return False, "record needs exactly one '## Promotion subject' and one '## Approved' section"
    entries = [(m.group("key"), m.group("value")) for m in _SUBJECT_LINE.finditer(subjects[0])]
    for key, expected in subject.record_fields().items():
        if [value for name, value in entries if name == key] != [expected]:
            return False, f"record does not match the promotion subject: {key}"
    approved = [line for line in approvals[0].split("\n") if line.strip()]
    if len(approved) != 1 or _OPERATOR_APPROVAL.fullmatch(approved[0]) is None:
        return False, "'## Approved' must hold only 'Approved: Operator @ <ISO date>'"
    return True, f"authorized by {record} on origin {_TRUSTED_REF}"


@dataclass
class GateReport:
    lines: list[str] = field(default_factory=list)
    structural_failures: list[str] = field(default_factory=list)
    authorized: bool = False
    authorization_detail: str = ""

    @property
    def ready(self) -> bool:
        return not self.structural_failures


def run_gates(
    authorization_record: str | None = None,
    root: Path = REPO_ROOT,
    *,
    subject: PromotionSubject | None = None,
    trust_root: Path = REPO_ROOT,
) -> GateReport:
    """``root`` selects the tree for G0-G2 only; authorization trust comes from ``trust_root``."""
    report = GateReport()
    gates = (
        ("G0", gate_g0_runnable, False),
        ("G1", gate_g1_eval_baseline, True),
        ("G2", gate_g2_policy, False),
    )
    for gate_id, gate_fn, advisory in gates:
        ok, detail = gate_fn(root)
        status = "OK" if ok else "FAIL"
        tag = " [advisory input]" if advisory else ""
        report.lines.append(f"{gate_id}: {status}{tag} - {detail}")
        if not ok:
            report.structural_failures.append(gate_id)
    promo_ok, promo_detail = promotion_authorization(subject, authorization_record, trust_root)
    report.authorization_detail = promo_detail
    # G1 is necessary evidence but never sufficient: authorization needs governance.
    report.authorized = report.ready and promo_ok
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-doctor", action="store_true")
    parser.add_argument(
        "--authorization-record",
        default=None,
        help="governance/promotions/<id>.md, read from origin development.",
    )
    for flag in ("--agent-id", "--agent-version", "--revision-digest", "--source-stage", "--target-stage"):
        parser.add_argument(flag, default=None)
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root for structural gate checks (defaults to script parent tree).",
    )
    parser.add_argument("--require-authorization", action="store_true")
    args = parser.parse_args()

    root = Path(args.repo_root) if args.repo_root else REPO_ROOT
    values = (args.agent_id, args.agent_version, args.revision_digest, args.source_stage, args.target_stage)
    subject = None if any(value is None for value in values) else PromotionSubject(*values)
    report = run_gates(args.authorization_record, root, subject=subject)
    for line in report.lines:
        print(line)

    if not report.ready:
        return 1

    if args.with_doctor:
        doctor = subprocess.run(
            [sys.executable, "-m", "intergrax.cli.doctor"],
            cwd=REPO_ROOT,
            check=False,
        )
        if doctor.returncode != 0:
            print("doctor smoke failed")
            return doctor.returncode

    if report.authorized:
        print(f"promotion authorization: GRANTED by governance - {report.authorization_detail}")
    else:
        print(
            "promotion authorization: NOT GRANTED - readiness checks never authorize a "
            f"promotion ({report.authorization_detail})"
        )
    if args.require_authorization and not report.authorized:
        return 1
    print("mvp promotion readiness G0-G2: OK (advisory; governance owns authorization)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
