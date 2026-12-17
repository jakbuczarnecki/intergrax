#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
"""Campaign B omega runner (AFS-W6-01): command waves, W19 precheck, family sweeps FS-1..FS-6.

Reuses the alpha runner (`run_campaign_b_w2_alpha.run_case`) for command waves; adds the
two wave kinds the alpha runner lacks. Reads `campaign_b_omega_manifest.v1.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_CAMPAIGN_DIR = _REPO / "docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b"
_MANIFEST = _CAMPAIGN_DIR / "campaign_b_omega_manifest.v1.json"
_ALPHA = _REPO / "scripts/qualification/run_campaign_b_w2_alpha.py"
_OUT_ROOT = _REPO / ".tmp/session/w601o"
_SPEC = _REPO / "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md"
_TRACE = _REPO / "docs/project/maintainers/qualification/ARCH_FREEZE_REQUIREMENT_TRACE.md"
_WORKFLOW = _REPO / ".github/workflows/unit-tests.yml"
_AFS_ID = re.compile(r"AFS-[A-Z0-9]+(?:-[A-Z0-9]+)*")
_TASK_DEF = re.compile(r"^(?:#{3,5} |\| )(AFS-[A-Z0-9]+(?:-[A-Z0-9]+)*)", re.MULTILINE)


def _load_alpha():
    spec = importlib.util.spec_from_file_location("run_campaign_b_w2_alpha", _ALPHA)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_manifest() -> dict:
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


def manifest_errors(manifest: dict) -> list[str]:
    errors: list[str] = []
    waves = manifest.get("waves", [])
    ids = [w.get("wave") for w in waves]
    if ids != [f"W{n:02d}" for n in range(36)]:
        errors.append(f"wave ids are not W00..W35 in order: {ids}")
    for w in waves:
        if w.get("kind") not in ("command", "dispatch_precheck", "family_sweep", "excluded"):
            errors.append(f"{w.get('wave')}: unknown kind {w.get('kind')}")
        if w.get("kind") != "excluded" and not w.get("command"):
            errors.append(f"{w.get('wave')}: missing command")
        if w.get("klass") == "heavy" and w.get("kind") != "command":
            errors.append(f"{w.get('wave')}: heavy wave must be a command")
    return errors


def sweep_family_rows(spec_text: str, families: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in spec_text.splitlines():
        if not line.startswith("| FRZ-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6:
            continue
        if cells[0].split("-")[1] in families:
            rows.append(cells)
    return rows


def run_family_sweep(wave: dict, spec_text: str, trace_text: str) -> dict[str, object]:
    sweep = wave["sweep"]
    rows = sweep_family_rows(spec_text, sweep["families"])
    defined = set(_TASK_DEF.findall(spec_text))
    problems: list[str] = []
    if len(rows) != sweep["expected_rows"]:
        problems.append(f"row count {len(rows)} != expected {sweep['expected_rows']}")
    for cells in rows:
        frz_id, tasks, exclusion = cells[0], cells[4], cells[5]
        ids = _AFS_ID.findall(tasks)
        if not ids and not exclusion:
            problems.append(f"{frz_id}: no AFS task and no exclusion")
        problems.extend(f"{frz_id}: task {i} not defined in the specification" for i in ids if i not in defined)
        if frz_id not in trace_text:
            problems.append(f"{frz_id}: absent from the requirement trace")
    return {
        "wave": wave["wave"],
        "case_id": wave["case_id"],
        "rows": len(rows),
        "problems": problems,
        "result": "PASS" if not problems else "FAIL",
        "exit_code": 0 if not problems else 1,
    }


def run_dispatch_precheck(wave: dict) -> dict[str, object]:
    profile = wave["ci_profile"]
    problems: list[str] = []
    workflow = _WORKFLOW.read_text(encoding="utf-8") if _WORKFLOW.exists() else ""
    if f"- {profile}" not in workflow:
        problems.append(f"workflow profile {profile} not offered in {_WORKFLOW.name}")
    tool = _REPO / "scripts/qualification/attest_ebh7_f10_execution.py"
    if not tool.exists():
        problems.append(f"replay tooling missing: {tool.relative_to(_REPO)}")
    return {
        "wave": wave["wave"],
        "case_id": wave["case_id"],
        "dispatched": False,
        "note": "precheck only; dispatch needs the Operator go (AR-53, DP-61)",
        "problems": problems,
        "result": "PASS" if not problems else "FAIL",
        "exit_code": 0 if not problems else 1,
    }


def _head(cwd: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()


def run_wave(wave: dict, *, allow_heavy: bool) -> dict[str, object]:
    kind = wave["kind"]
    if kind == "excluded":
        return {"wave": wave["wave"], "case_id": wave["case_id"], "result": "EXCLUDED", "exit_code": None}
    if kind == "family_sweep":
        return run_family_sweep(
            wave,
            _SPEC.read_text(encoding="utf-8"),
            _TRACE.read_text(encoding="utf-8"),
        )
    if kind == "dispatch_precheck":
        return run_dispatch_precheck(wave)
    if wave["klass"] == "heavy" and not allow_heavy:
        return {"wave": wave["wave"], "case_id": wave["case_id"], "result": "NOT_RUN_HEAVY", "exit_code": None}
    alpha = _load_alpha()
    alpha._OUT_ROOT = _OUT_ROOT
    case = {"case_id": wave["case_id"], "contract": wave["contract"], "command": wave["command"]}
    row = alpha.run_case(
        case,
        phase=wave["phase"],
        cwd=_REPO,
        execution_sha=_head(_REPO),
        execution_context=alpha.EXECUTION_CONTEXT_HEAD,
        instance_id="omega",
    )
    return {"wave": wave["wave"], **row}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", required=True, help="W00..W35")
    parser.add_argument("--allow-heavy", action="store_true", help="Operator mode only")
    args = parser.parse_args(argv)
    manifest = load_manifest()
    errors = manifest_errors(manifest)
    if errors:
        for err in errors:
            print(f"[FAIL] manifest: {err}")
        return 1
    found = [w for w in manifest["waves"] if w["wave"] == args.wave]
    if not found:
        print(f"[FAIL] unknown wave {args.wave}")
        return 1
    result = run_wave(found[0], allow_heavy=args.allow_heavy)
    print(json.dumps({k: v for k, v in result.items() if k != "command_argv"}, indent=2))
    return 0 if result.get("result") in ("PASS", "EXCLUDED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
