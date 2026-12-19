"""Execute ECS-S6-01 joint qualification gates at the current HEAD (producer run)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
OUT_DIR = Path(__file__).resolve().parent
MANIFEST = OUT_DIR / "joint_qualification_manifest.json"


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_DIR / "JOINT_QUALIFICATION.json",
    )
    args = parser.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    head = git_head()
    run_env = {**os.environ, "IGX_OPERATOR_HEAVY_TESTS": "1"}
    user_profile = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    if user_profile:
        local_bin = Path(user_profile) / ".local" / "bin"
        if local_bin.is_dir():
            run_env["PATH"] = f"{local_bin}{os.pathsep}{run_env.get('PATH', '')}"
    results: list[dict] = []
    for spec in manifest["requirements"]:
        start = time.perf_counter()
        proc = subprocess.run(
            spec["argv"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=run_env,
        )
        elapsed = time.perf_counter() - start
        results.append(
            {
                "id": spec["id"],
                "ecs_tasks": spec.get("ecs_tasks", []),
                "command": " ".join(spec["argv"]),
                "exit_code": proc.returncode,
                "elapsed_s": round(elapsed, 3),
                "stdout_tail": proc.stdout[-2000:] if proc.stdout else "",
                "stderr_tail": proc.stderr[-2000:] if proc.stderr else "",
                "independent_confirmation": "PENDING",
            }
        )
    all_green = all(r["exit_code"] == 0 for r in results)
    results.append(
        {
            "id": "R20",
            "ecs_tasks": ["ECS-S6-01"],
            "command": "consolidated record",
            "exit_code": 0 if all_green else 1,
            "elapsed_s": 0.0,
            "residuals": [r["id"] for r in results if r["exit_code"] != 0],
            "independent_confirmation": "PENDING",
        }
    )
    payload = {
        "schema": "ecs_s6_01_joint_qualification.v1",
        "qualification_revision": head,
        "manifest_schema": manifest.get("schema"),
        "measurement": {
            "operator_heavy_tests": True,
            "checkpoint": "ecs_s6_01_joint_qualification",
        },
        "all_gates_green": all_green,
        "external_gates": {
            "ARCH-FREEZE_FCS": "UNAVAILABLE",
            "ARCH-FREEZE_M3": "UNAVAILABLE",
            "EVOL-X": "UNAVAILABLE",
            "TRACE-X_residuals": "UNAVAILABLE",
        },
        "requirements": results,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    md = [
        "# ECS-S6-01 joint qualification run (producer)",
        "",
        f"Qualification revision: `{head}`",
        f"All gates green: `{all_green}`",
        "",
        "| ID | Exit | Seconds |",
        "|---|---:|---:|",
    ]
    for row in results:
        md.append(f"| {row['id']} | {row['exit_code']} | {row.get('elapsed_s', 0)} |")
    (OUT_DIR / "JOINT_QUALIFICATION_RECORD.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"all_gates_green": all_green, "revision": head}, sort_keys=True))
    return 0 if all_green else 1


if __name__ == "__main__":
    sys.exit(main())
