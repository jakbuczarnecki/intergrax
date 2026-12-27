# © Artur Czarnecki. All rights reserved.

"""SAST adapters over ruff security rules and semgrep (OD-SFX-14: SFX packages only).

Every Python file is passed explicitly, so default ignore lists cannot drop one, and
in-source suppressions (``noqa``, ``nosemgrep``) are ignored. Semgrep uses the local
rules below: no registry download and no metrics, so no network is needed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent
from typing import Any

from .allowlist import SastAllowance
from .results import Finding, GateError
from .snapshot import TreeSnapshot
from .tools import ToolRunner, parse_json, require_tool, work_directory

_TIMEOUT_SECONDS = 300
_BATCH = 100

SEMGREP_RULES = dedent(
    """\
    rules:
      - id: sfx-subprocess-shell
        languages: [python]
        severity: ERROR
        message: process started through a shell
        pattern: subprocess.$F(..., shell=True, ...)
      - id: sfx-dynamic-code
        languages: [python]
        severity: ERROR
        message: dynamic code execution
        pattern-either:
          - pattern: eval(...)
          - pattern: exec(...)
      - id: sfx-unsafe-deserialization
        languages: [python]
        severity: ERROR
        message: unsafe deserialization
        pattern-either:
          - pattern: pickle.loads(...)
          - pattern: pickle.load(...)
          - pattern: marshal.loads(...)
          - pattern: yaml.unsafe_load(...)
          - pattern: yaml.load($X)
      - id: sfx-tls-verification-off
        languages: [python]
        severity: ERROR
        message: TLS verification disabled
        pattern: $F(..., verify=False, ...)
      - id: sfx-weak-hash
        languages: [python]
        severity: WARNING
        message: weak hash function
        pattern-either:
          - pattern: hashlib.md5(...)
          - pattern: hashlib.sha1(...)
    """
)


def _batches(snapshot: TreeSnapshot) -> Iterator[list[str]]:
    files = [str(snapshot.root / name) for name in snapshot.python_files]
    for start in range(0, len(files), _BATCH):
        yield files[start : start + _BATCH]


def _relative(snapshot: TreeSnapshot, reported: str) -> str:
    try:
        return Path(reported).resolve().relative_to(snapshot.root.resolve()).as_posix()
    except ValueError as exc:
        raise GateError("a scanner reported a file outside the judged tree") from exc


def _allowed(rule_id: str, path: str, allowances: tuple[SastAllowance, ...]) -> bool:
    return any(a.rule_id == rule_id and re.fullmatch(a.path_pattern, path) for a in allowances)


def _unallowed(
    tool: str, rows: list[tuple[str, str, int, str]], allowances: tuple[SastAllowance, ...]
) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    notes: list[str] = []
    for rule_id, path, line, message in rows:
        if _allowed(rule_id, path, allowances):
            notes.append(f"allowlisted {rule_id} at {path}:{line}")
        else:
            findings.append(Finding(code=f"sfx.safety.sast.{tool}.{rule_id}", path=path, line=line, detail=message))
    return findings, notes


def ruff_findings(
    snapshot: TreeSnapshot, runner: ToolRunner, allowances: tuple[SastAllowance, ...]
) -> tuple[list[Finding], list[str]]:
    ruff = require_tool(runner, "ruff")
    rows: list[tuple[str, str, int, str]] = []
    with work_directory() as work:
        for batch in _batches(snapshot):
            output = runner.run(
                [ruff, "check", "--isolated", "--no-cache", "--select", "S", "--ignore-noqa",
                 "--target-version", "py312", "--output-format", "json", *batch],
                cwd=Path(work),
                timeout=_TIMEOUT_SECONDS,
            )  # fmt: skip
            if output.returncode not in (0, 1):
                raise GateError(f"ruff failed with exit {output.returncode}")
            report: Any = parse_json("ruff", output)
            if not isinstance(report, list) or (output.returncode == 1) != bool(report):
                raise GateError("ruff report does not match its exit code")
            for item in report:
                rows.append(
                    (
                        str(item.get("code") or "syntax"),
                        _relative(snapshot, str(item["filename"])),
                        int(item["location"]["row"]),
                        str(item.get("message", "")),
                    )
                )
    return _unallowed("ruff", rows, allowances)


def semgrep_findings(
    snapshot: TreeSnapshot, runner: ToolRunner, allowances: tuple[SastAllowance, ...]
) -> tuple[list[Finding], list[str]]:
    semgrep = require_tool(runner, "semgrep")
    rows: list[tuple[str, str, int, str]] = []
    with work_directory() as work:
        rules = Path(work) / "sfx_semgrep.yml"
        rules.write_text(SEMGREP_RULES, encoding="utf-8")
        for batch in _batches(snapshot):
            output = runner.run(
                [semgrep, "scan", "--config", str(rules), "--json", "--quiet", "--disable-nosem",
                 "--metrics=off", "--disable-version-check", *batch],
                cwd=Path(work),
                timeout=_TIMEOUT_SECONDS,
            )  # fmt: skip
            if output.returncode not in (0, 1):
                raise GateError(f"semgrep failed with exit {output.returncode}")
            report: Any = parse_json("semgrep", output)
            if not isinstance(report, dict) or report.get("errors") != []:
                raise GateError("semgrep reported errors or an unknown report shape")
            scanned = {_relative(snapshot, path) for path in report.get("paths", {}).get("scanned", [])}
            if scanned != {_relative(snapshot, path) for path in batch}:
                raise GateError("semgrep did not scan every file")
            for item in report["results"]:
                rows.append(
                    (
                        str(item["check_id"]).rsplit(".", 1)[-1],
                        _relative(snapshot, str(item["path"])),
                        int(item["start"]["line"]),
                        str(item.get("extra", {}).get("message", "")),
                    )
                )
    return _unallowed("semgrep", rows, allowances)
