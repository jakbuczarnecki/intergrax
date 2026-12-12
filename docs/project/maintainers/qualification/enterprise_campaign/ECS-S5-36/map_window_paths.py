"""ECS-S5-36 window mapping: change-impact class and requalification evidence per window path.

Reads REPLAY_REPIN_WINDOW.json (ECS-S2-03) and maps each of its production paths, computed only from git
objects at pinned revisions (reproducible on any later checkout that still has these objects):

* class NO_PRODUCT_DELTA     the path's bytes at the run revision equal its bytes at the last replayed head;
* class UNKNOWN              everything else (no per-path justification for TARGETED_REPLAY or
                             FULL_REQUAL_REQUIRED exists; ECS-S5-30 owns the final classification);
* evidence                   (a) the bytes-equality above, or (b) an executed-run campaign record
                             (EVIDENCE*, RUN_RECORD, RUN_MANIFEST, GATE_RUN_RECORD, EXE_RECORD,
                             BASELINE_RECORD, *_RUN; classification and disposition records excluded)
                             in the tree of the run revision that names the path verbatim, carries an
                             executed marker, and binds a commit whose bytes of that path equal the
                             bytes at the run revision.
                             Mentioning a path in a record is bookkeeping, not proof the path was exercised.
* open                       no evidence; the exact later item is named.

No replay PASS is claimed for the window. EC16_CAMPAIGN_C_RECEIPT.md results are not used.

Usage: python map_window_paths.py [--check]   (without --check: writes PATH_REQUALIFICATION.json)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent / "ECS-S2-03" / "REPLAY_REPIN_WINDOW.json"
OUT = HERE / "PATH_REQUALIFICATION.json"
RUN_REV = "7b85af7aea8b54cb4e2b24cfb9b922cab2ccc607"
RECORDS_DIR = "docs/project/maintainers/qualification/enterprise_campaign"
EXCLUDED_RECORD_DIRS = ("/ECS-S2-03/", "/ECS-S5-36/")
SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")
EXEC_RE = re.compile(r"exit(?: code)?\W{0,6}0\b|\bpassed\b", re.IGNORECASE)
OPEN_OWNER = (
    "ECS-S5-30 (classification), then ECS-S5-31 (TARGETED_REPLAY) or ECS-S6-01 (FULL_REQUAL_REQUIRED / joint run)"
)


def _repo() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    return Path(out)


REPO = _repo()


def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    return r.stdout if r.returncode == 0 else ""


def _blobs(rev: str, roots: list[str]) -> dict[str, str]:
    out = _git("ls-tree", "-r", rev, "--", *roots)
    res: dict[str, str] = {}
    for line in out.splitlines():
        meta, _, path = line.partition("\t")
        res[path] = meta.split()[2]
    return res


def _commits_existing(shas: set[str]) -> set[str]:
    if not shas:
        return set()
    r = subprocess.run(
        ["git", "cat-file", "--batch-check"],
        cwd=REPO,
        input="\n".join(sorted(shas)) + "\n",
        capture_output=True,
        text=True,
    )
    return {ln.split()[0] for ln in r.stdout.splitlines() if len(ln.split()) == 3 and ln.split()[1] == "commit"}


_RUN_NAME_RE = re.compile(
    r"(^|/)(EVIDENCE[^/]*|RUN_RECORD|RUN_MANIFEST|GATE_RUN_RECORD|EXE_RECORD|BASELINE_RECORD|[^/]*_RUN)\.md$"
)


def _records() -> list[tuple[str, str, list[str]]]:
    """(record path, text, bound commits) for executed campaign records in the run-revision tree."""
    files = _git("ls-tree", "-r", "--name-only", RUN_REV, "--", RECORDS_DIR).splitlines()
    res = []
    for f in sorted(files):
        if not _RUN_NAME_RE.search(f) or any(x in "/" + f for x in EXCLUDED_RECORD_DIRS):
            continue
        text = _git("show", f"{RUN_REV}:{f}")
        if not EXEC_RE.search(text):
            continue
        revs = sorted(_commits_existing(set(SHA_RE.findall(text))))
        if revs:
            res.append((f, text, revs))
    return res


def compute() -> dict:
    window = json.loads(WINDOW.read_text(encoding="utf-8"))
    roots = window["roots"]
    start = window["last_replayed_head"]
    at_run = _blobs(RUN_REV, roots)
    at_start = _blobs(start, roots)
    records = _records()
    rows = []
    for p in window["paths"]:
        path = p["path"]
        run_blob = at_run.get(path)
        start_blob = at_start.get(path)
        evidence: list[dict] = []
        if run_blob is not None and run_blob == start_blob and p["status"] == "M":
            cls = "NO_PRODUCT_DELTA"
            evidence.append({"kind": "BYTES_EQUAL_TO_LAST_REPLAYED_HEAD", "revision": start})
        else:
            cls = "UNKNOWN"
        if run_blob is not None:
            for rec, text, revs in records:
                if path not in text:
                    continue
                for r in revs:
                    if _git("rev-parse", f"{r}:{path}").strip() == run_blob:
                        evidence.append({"kind": "NAMED_IN_EXECUTED_RECORD", "record": rec, "revision": r})
                        break
        rows.append(
            {
                "path": path,
                "window_status": p["status"],
                "class": cls,
                "present_at_run_revision": run_blob is not None,
                "evidence": evidence,
                "state": "COVERED" if evidence else "OPEN",
                "open_owner": None if evidence else OPEN_OWNER,
            }
        )
    totals: dict[str, dict[str, int]] = {}
    for r in rows:
        t = totals.setdefault(r["class"], {"covered": 0, "open": 0})
        t["covered" if r["state"] == "COVERED" else "open"] += 1
    for c in ("NO_PRODUCT_DELTA", "TARGETED_REPLAY", "FULL_REQUAL_REQUIRED", "UNKNOWN"):
        totals.setdefault(c, {"covered": 0, "open": 0})
    return {
        "record": "ECS-S5-36 replay window path requalification mapping",
        "run_revision": RUN_REV,
        "last_replayed_head": start,
        "window_inventory": "../ECS-S2-03/REPLAY_REPIN_WINDOW.json",
        "replay_pass_claimed": False,
        "final_classification_owner": "ECS-S5-30",
        "records_scanned": [r[0] for r in records],
        "paths": len(rows),
        "totals_by_class": dict(sorted(totals.items())),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(compute(), indent=1, sort_keys=False) + "\n"
    if a.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("MISMATCH: committed mapping differs from recomputation", file=sys.stderr)
            return 1
        print("OK: mapping reproduces")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
