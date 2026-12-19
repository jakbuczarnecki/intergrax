"""Shared helpers for the ECS-S5 Campaign B work-area probes (read-only static probes).

The probes never modify the tree. Each probe prints one JSON record with the observation and the
verdict computed by the oracle that is preregistered in the instance PREREGISTRATION.md.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
PRODUCT_DIRS = ("intergrax", "agents", "applications")
BASELINE_258 = "258bbf6abb6fdbb92ef0185d058527fbb1e47f04"
RESULTS: list[dict] = []


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return done.stdout if done.returncode == 0 else ""


def rev_resolves(rev: str) -> bool:
    done = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", rev + "^{commit}"], cwd=ROOT, capture_output=True, text=True
    )
    return done.returncode == 0


def read(rel: str) -> str:
    path = ROOT / rel
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def py_files(*dirs: str, tests: bool = False) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        base = ROOT / d
        if base.is_file():
            out.append(base)
            continue
        for p in sorted(base.rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" in rel or (not tests and "/tests/" in "/" + rel):
                continue
            out.append(p)
    return out


def class_defs(*dirs: str) -> list[dict]:
    found: list[dict] = []
    for p in py_files(*dirs):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = []
                for b in node.bases:
                    bases.append(ast.unparse(b))
                found.append(
                    {"name": node.name, "path": p.relative_to(ROOT).as_posix(), "line": node.lineno, "bases": bases}
                )
    return found


def word_refs(name: str, own_path: str, *dirs: str) -> int:
    """Number of product files other than own_path whose text contains name as a whole word."""
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    count = 0
    for p in py_files(*dirs):
        if p.relative_to(ROOT).as_posix() == own_path:
            continue
        if pat.search(p.read_text(encoding="utf-8", errors="replace")):
            count += 1
    return count


def emit(finding: str, probe: str, observed: object, verdict: str) -> None:
    RESULTS.append({"finding": finding, "probe": probe, "observed": observed, "verdict": verdict})


def junit_by_file(xml_path: str) -> dict[str, dict[str, int]]:
    """Aggregate a junit xml per test file: {file: {passed, failed, skipped}}."""
    out: dict[str, dict[str, int]] = {}
    tree = ET.parse(xml_path)
    for case in tree.iter("testcase"):
        cls = case.get("classname", "")
        parts = cls.split(".")
        mod = [p for p in parts if p.startswith("test_")]
        key = ("/".join(parts[: parts.index(mod[0]) + 1]) + ".py") if mod else cls
        rec = out.setdefault(key, {"passed": 0, "failed": 0, "skipped": 0})
        if case.find("failure") is not None or case.find("error") is not None:
            rec["failed"] += 1
        elif case.find("skipped") is not None:
            rec["skipped"] += 1
        else:
            rec["passed"] += 1
    return out


def finish(instance: str) -> None:
    out = {"instance": instance, "head": git("rev-parse", "HEAD").strip(), "results": RESULTS}
    text = json.dumps(out, indent=2, sort_keys=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n", encoding="utf-8")
    print(text)
