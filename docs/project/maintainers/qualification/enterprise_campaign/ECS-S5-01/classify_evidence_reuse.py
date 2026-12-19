"""ECS-S5-01: classify every evidence item of the Enterprise Campaign against the baseline revision.

Items are taken from the ECS-S0-01 inventory (``baseline.json``): the 26 EC ledger rows, the 21 EC receipts, the
44 evidence run directories, the coordination SPEC/REPORT directories and the 17 historical tickets. All content is
read from git blobs of the baseline revision, never from the working tree.

For each item the script computes equality on the eight dimensions of requirement R15 (oracle, code,
dependencies, configuration, environment, inputs, provenance, policy) between the revision the item recorded and
the baseline revision. A dimension is ``EQUAL``, ``DIFFERENT`` or ``UNKNOWN``. Disposition:

``REEXECUTED``             the item holds a result record whose revision is the baseline revision.
``INVALIDATED``            at least one dimension is ``DIFFERENT``.
``REUSED``                 all eight dimensions are ``EQUAL``.
``REVALIDATION_REQUIRED``  anything else (a dimension is ``UNKNOWN``, or the item cannot be compared at all).

Nothing is executed or re-run; the output is deterministic for a given revision and inventory.

Usage::

    uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-01/classify_evidence_reuse.py \
        --revision <sha> --s0-dir <ECS-S0-01 dir> --out-dir <ECS-S5-01 dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

DIMENSIONS = (
    "oracle",
    "code",
    "dependencies",
    "configuration",
    "environment",
    "inputs",
    "provenance",
    "policy",
)
CODE_ROOTS = ("intergrax", "agents", "applications", "scripts")
DEPENDENCY_PATHS = ("pyproject.toml", "uv.lock")
CONFIG_PATHS = ("pytest.ini", ".pre-commit-config.yaml", ".github", "config", "conftest.py")
INPUT_ROOTS = ("tests", "data")
POLICY_ROOTS = ("governance", "agent-env", "scripts/governance", ".claude", ".cursor", "AGENTS.md", "CLAUDE.md")
REVISION_KEYS = ("evidence_pin", "revision")
HEX = re.compile(r"\b[0-9a-f]{9,40}\b")
MAX_TEXT_BYTES = 2_000_000


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Git:
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self._batch = subprocess.Popen(
            ["git", "cat-file", "--batch"],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._ancestor: dict[tuple[str, str], bool] = {}
        self._changed: dict[tuple[str, str], set[str]] = {}
        self._order: dict[str, int] = {}

    def run(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", *args], cwd=self.cwd, capture_output=True, check=False)

    def blob(self, revision: str, path: str) -> bytes | None:
        assert self._batch.stdin is not None and self._batch.stdout is not None
        self._batch.stdin.write(f"{revision}:{path}\n".encode())
        self._batch.stdin.flush()
        header = self._batch.stdout.readline().decode().split()
        if len(header) != 3 or header[1] != "blob":
            return None
        size = int(header[2])
        data = self._batch.stdout.read(size)
        self._batch.stdout.read(1)
        return data

    def list_files(self, revision: str, path: str) -> list[str]:
        out = self.run("ls-tree", "-r", "--name-only", "-z", revision, "--", path.rstrip("/"))
        return sorted(p for p in out.stdout.decode().split("\0") if p)

    def is_ancestor(self, revision: str, target: str) -> bool:
        key = (revision, target)
        if key not in self._ancestor:
            self._ancestor[key] = self.run("merge-base", "--is-ancestor", revision, target).returncode == 0
        return self._ancestor[key]

    def changed(self, revision: str, target: str) -> set[str]:
        key = (revision, target)
        if key not in self._changed:
            out = self.run("diff", "--name-only", "--no-renames", "-z", revision, target)
            if out.returncode != 0:
                raise RuntimeError(f"git diff {revision} {target} failed")
            self._changed[key] = {p for p in out.stdout.decode().split("\0") if p}
        return self._changed[key]

    def resolve_commits(self, tokens: list[str]) -> dict[str, str]:
        """Resolve abbreviated or full hex tokens to commit ids; unresolved and ambiguous tokens are dropped."""
        if not tokens:
            return {}
        stdin = "".join(f"{t}^{{commit}}\n" for t in tokens).encode()
        out = subprocess.run(
            ["git", "cat-file", "--batch-check"], cwd=self.cwd, input=stdin, capture_output=True, check=False
        )
        resolved = {}
        for token, line in zip(tokens, out.stdout.decode().splitlines(), strict=True):
            parts = line.split()
            if len(parts) == 3 and parts[1] == "commit":
                resolved[token] = parts[0]
        return resolved

    def rank(self, revision: str, target: str) -> int:
        """Number of commits reachable from ``revision`` (larger = later on a linear history)."""
        if revision not in self._order:
            out = self.run("rev-list", "--count", revision)
            self._order[revision] = int(out.stdout.decode().strip() or 0)
        return self._order[revision]

    def close(self) -> None:
        assert self._batch.stdin is not None
        self._batch.stdin.close()
        self._batch.wait()


def under(path: str, roots: tuple[str, ...]) -> bool:
    return any(
        path == r or path.startswith(r + "/") or (r == "conftest.py" and path.endswith("/conftest.py")) for r in roots
    )


def current_environment() -> str:
    return f"{platform.system()}-{platform.machine()}-py{platform.python_version()}"


def text_of(data: bytes | None) -> str:
    return "" if data is None or len(data) > MAX_TEXT_BYTES else data.decode("utf-8", errors="replace")


def build_items(git: Git, s0: dict, baseline: str) -> list[dict]:
    items: list[dict] = []
    census = s0["census"]

    ledger_path = next(r["path"] for r in s0["registers"] if r["path"].endswith("ENTERPRISE_CAMPAIGN_STATE_LEDGER.md"))
    ledger = text_of(git.blob(baseline, ledger_path))
    for line in ledger.splitlines():
        match = re.match(r"\|\s*(EC-\d\d)\s*\|(.*)\|(.*)\|\s*$", line)
        if match:
            items.append(
                {
                    "id": match.group(1),
                    "kind": "EC_ROW",
                    "paths": [ledger_path],
                    "text": match.group(3),
                    "ec_rows": [match.group(1)],
                    "manifest": None,
                    "records": [],
                }
            )

    for receipt in census["ec_receipts"]:
        name = Path(receipt["path"]).name
        items.append(
            {
                "id": f"RECEIPT:{name}",
                "kind": "RECEIPT",
                "paths": [receipt["path"]],
                "ec_rows": list(receipt["ec_rows"]),
                "manifest": None,
                "records": [],
            }
        )

    for run in census["evidence_runs"]:
        files = git.list_files(baseline, run["path"])
        manifest = None
        records = []
        for f in files:
            if f.endswith("/RUN_MANIFEST.json") and f.count("/") == run["path"].rstrip("/").count("/") + 1:
                manifest = json.loads(text_of(git.blob(baseline, f)).lstrip("﻿") or "null")
            if f.endswith(".json"):
                try:
                    rec = json.loads(text_of(git.blob(baseline, f)).lstrip("﻿") or "null")
                except ValueError:
                    continue
                if isinstance(rec, dict) and any(k in rec for k in REVISION_KEYS) and "probes" in rec:
                    records.append({"path": f, "revision": rec.get("revision"), "environment": rec.get("environment")})
        items.append(
            {
                "id": f"RUN:{run['run']}",
                "kind": "RUN_DIR",
                "paths": files,
                "ec_rows": [],
                "manifest": manifest,
                "records": records,
            }
        )

    by_dir: dict[str, list[str]] = {}
    for f in census["coordination_files"]:
        by_dir.setdefault(str(Path(f["path"]).parent.as_posix()), []).append(f["path"])
    for directory in sorted(by_dir):
        items.append(
            {
                "id": f"COORD:{Path(directory).name}",
                "kind": "COORDINATION",
                "paths": sorted(by_dir[directory]),
                "ec_rows": [],
                "manifest": None,
                "records": [],
            }
        )

    for ticket in census["historical_tickets"]:
        items.append(
            {
                "id": f"TICKET:{ticket['ticket']}",
                "kind": "TICKET",
                "paths": [ticket["path"]] if ticket["present"] else [],
                "ec_rows": [],
                "manifest": None,
                "records": [],
            }
        )
    return items


def enrich_ec_row_provenance(items: list[dict], receipt_texts: dict[str, str]) -> None:
    """Append citing receipt bodies so EC ledger rows inherit SHA citations from receipts (R15)."""
    by_ec: dict[str, list[str]] = {}
    for receipt in items:
        if receipt["kind"] != "RECEIPT":
            continue
        body = receipt_texts.get(receipt["id"], "")
        for ec in receipt.get("ec_rows") or []:
            by_ec.setdefault(ec, []).append(body)
    for item in items:
        if item["kind"] != "EC_ROW":
            continue
        extra = "\n".join(by_ec.get(item["id"], []))
        if extra:
            item["text"] = f"{item.get('text', '')}\n{extra}"


def attach_citations(git: Git, items: list[dict], baseline: str) -> None:
    """Record which EC rows, via receipts, cite each run directory, coordination directory and ticket."""
    receipts = [i for i in items if i["kind"] == "RECEIPT"]
    texts = {i["id"]: text_of(git.blob(baseline, i["paths"][0])) for i in receipts}
    enrich_ec_row_provenance(items, texts)
    for item in items:
        if item["kind"] in {"RUN_DIR", "COORDINATION", "TICKET"}:
            needle = {
                "RUN_DIR": f"runs/{item['id'].split(':', 1)[1]}",
                "COORDINATION": item["id"].split(":", 1)[1],
                "TICKET": item["id"].split(":", 1)[1],
            }[item["kind"]]
            pattern = re.compile(re.escape(needle) + r"(?![\w-])")
            citing = [r for r in receipts if pattern.search(texts[r["id"]])]
            item["cited_by_receipts"] = sorted(r["id"] for r in citing)
            item["ec_rows"] = sorted({row for r in citing for row in r["ec_rows"]})
        elif item["kind"] == "RECEIPT":
            item["cited_by_receipts"] = [item["id"]]
        else:
            item["cited_by_receipts"] = []


def recorded_revision(git: Git, item: dict, baseline: str) -> tuple[str | None, list[str], str]:
    """Return (recorded revision, all candidate revisions, how it was found)."""
    manifest = item["manifest"]
    if isinstance(manifest, dict) and manifest.get("evidence_pin"):
        pin = str(manifest["evidence_pin"])
        resolved = git.resolve_commits([pin])
        return resolved.get(pin), sorted(resolved.values()), "run manifest evidence_pin"
    revisions = [r["revision"] for r in item["records"] if r.get("revision")]
    if revisions:
        resolved = git.resolve_commits(sorted(set(revisions)))
        values = sorted(set(resolved.values()))
        if len(values) == 1:
            return values[0], values, "results record revision"
        return None, values, "results records name several or unresolvable revisions"
    text = item.get("text")
    if text is None:
        text = "\n".join(text_of(git.blob(baseline, p)) for p in item["paths"])
    tokens = sorted(set(HEX.findall(text)))
    resolved = git.resolve_commits(tokens)
    values = sorted({v for v in resolved.values() if git.is_ancestor(v, baseline)})
    if not values:
        return None, [], "no commit cited in the item text"
    latest = max(values, key=lambda v: (git.rank(v, baseline), v))
    return latest, values, "latest ancestor commit cited in the item text"


def command_paths(command: str) -> list[str]:
    paths = []
    for token in shlex.split(command):
        if token.startswith("tests/"):
            paths.append(token.split("::", 1)[0])
    return paths


def evaluate(git: Git, item: dict, baseline: str, environment: str) -> dict:
    revision, candidates, how = recorded_revision(git, item, baseline)
    dims: dict[str, dict[str, str]] = {}

    def put(name: str, state: str, evidence: str) -> None:
        dims[name] = {"state": state, "evidence": evidence}

    missing = [p for p in item["paths"] if git.blob(baseline, p) is None]
    comparable = revision is not None and git.is_ancestor(revision, baseline)
    if not item["paths"]:
        reason = "the item has no file at the baseline revision"
    elif missing and item["kind"] != "RUN_DIR":
        reason = "item file missing at the baseline revision"
    elif revision is None:
        reason = f"no comparable recorded revision ({how})"
    elif not comparable:
        reason = f"recorded revision {revision[:12]} is not an ancestor of the baseline"
    else:
        reason = ""
    if reason:
        for name in DIMENSIONS:
            put(name, "UNKNOWN", reason)
        return finish(item, revision, candidates, how, dims, [])

    assert revision is not None
    changed = git.changed(revision, baseline)

    def delta(roots: tuple[str, ...]) -> list[str]:
        return sorted(p for p in changed if under(p, roots))

    def compare(name: str, roots: tuple[str, ...], label: str) -> None:
        hits = delta(roots)
        if hits:
            put(name, "DIFFERENT", f"{len(hits)} {label} path(s) changed since {revision[:12]}, e.g. {hits[0]}")
        else:
            put(name, "EQUAL", f"no {label} path changed between {revision[:12]} and {baseline[:12]}")

    # oracle
    manifest = item["manifest"]
    if isinstance(manifest, dict) and manifest.get("pytest_command"):
        command = str(manifest["pytest_command"])
        if sha256(command.encode()) != manifest.get("pytest_command_sha256"):
            put("oracle", "DIFFERENT", "command differs from its preregistered sha256")
        else:
            tests = command_paths(command)
            gone = [t for t in tests if git.blob(baseline, t) is None and not git.list_files(baseline, t)]
            moved = [t for t in tests if any(under(p, (t,)) for p in changed)]
            if gone:
                put("oracle", "DIFFERENT", f"oracle test path absent at baseline: {gone[0]}")
            elif moved:
                put("oracle", "DIFFERENT", f"oracle test path changed since {revision[:12]}: {moved[0]}")
            elif not tests:
                put("oracle", "UNKNOWN", "command names no test path")
            else:
                put("oracle", "EQUAL", f"command digest matches preregistration; {len(tests)} test path(s) unchanged")
    else:
        put("oracle", "UNKNOWN", "no machine-checkable oracle (command and digest) recorded by the item")

    compare("code", CODE_ROOTS, "product/script")
    compare("dependencies", DEPENDENCY_PATHS, "dependency")
    compare("configuration", CONFIG_PATHS, "configuration")

    # environment
    recorded_env = None
    if isinstance(manifest, dict):
        recorded_env = manifest.get("environment_fingerprint")
    if recorded_env is None:
        recorded_env = next((r["environment"] for r in item["records"] if r.get("environment")), None)
    if recorded_env is None:
        put("environment", "UNKNOWN", "item records no environment fingerprint")
    elif recorded_env == environment:
        put("environment", "EQUAL", f"recorded fingerprint equals {environment}")
    else:
        put("environment", "DIFFERENT", f"recorded {recorded_env} vs current {environment}")

    compare("inputs", INPUT_ROOTS, "test/data input")

    # provenance: a unique recorded revision that is an ancestor of the baseline
    if len(candidates) == 1 and how != "latest ancestor commit cited in the item text":
        put("provenance", "EQUAL", f"explicit recorded revision {revision[:12]} ({how}) is an ancestor of the baseline")
    elif len(candidates) == 1:
        put(
            "provenance",
            "UNKNOWN",
            f"revision {revision[:12]} is only cited in prose, not recorded as the evidence pin",
        )
    else:
        put("provenance", "UNKNOWN", f"{len(candidates)} revisions cited ({how}); no unique evidence revision")

    compare("policy", POLICY_ROOTS, "policy")
    return finish(item, revision, candidates, how, dims, sorted(changed))


def finish(item: dict, revision: str | None, candidates: list[str], how: str, dims: dict, changed: list[str]) -> dict:
    states = [dims[d]["state"] for d in DIMENSIONS]
    if any(r.get("revision") == item.get("_baseline") for r in item["records"]):
        disposition = "REEXECUTED"
    elif "DIFFERENT" in states:
        disposition = "INVALIDATED"
    elif all(s == "EQUAL" for s in states):
        disposition = "REUSED"
    else:
        disposition = "REVALIDATION_REQUIRED"
    blocking = [f"{d}={dims[d]['state']}" for d in DIMENSIONS if dims[d]["state"] != "EQUAL"]
    return {
        "id": item["id"],
        "kind": item["kind"],
        "ec_rows": item["ec_rows"],
        "cited_by_receipts": item["cited_by_receipts"],
        "files": len(item["paths"]),
        "recorded_revision": revision,
        "candidate_revisions": candidates,
        "revision_source": how,
        "changed_paths_total": len(changed),
        "dimensions": {d: dims[d] for d in DIMENSIONS},
        "disposition": disposition,
        "reason": "all eight dimensions equal" if not blocking else "; ".join(blocking),
    }


def render_md(result: dict) -> str:
    rows = result["items"]
    counts = result["counts"]
    letter = {"EQUAL": "E", "DIFFERENT": "D", "UNKNOWN": "U"}
    title = result.get("record_title", "ECS-S5-01 Evidence reuse classification (initial)")
    comparison = result.get("comparison_revision", result["baseline_revision"])
    lines = [
        f"# {title}",
        "",
        f"Generated by `classify_evidence_reuse.py` against comparison revision `{comparison}` "
        f"(inventory pin `{result['baseline_revision']}`, tree `{result['baseline_tree']}`). "
        "Inventory: `ECS-S0-01/baseline.json` "
        f"(sha256 `{result['inventory_sha256']}`). "
        "Content is read from git blobs, nothing is re-run. Machine-readable twin: `classification.json`.",
        "",
        "## 1. Rules",
        "",
        "Equality is computed between the revision an item recorded and the baseline revision, per dimension "
        "(`E` equal, `D` different, `U` unknown): oracle (command digest and test paths), code "
        f"({', '.join(CODE_ROOTS)}), dependencies ({', '.join(DEPENDENCY_PATHS)}), configuration "
        f"({', '.join(CONFIG_PATHS)}), environment (recorded fingerprint vs `{result['current_environment']}`), inputs "
        f"({', '.join(INPUT_ROOTS)}), provenance (explicit evidence pin that is an ancestor of the baseline), policy "
        f"({', '.join(POLICY_ROOTS)}). Any `D` gives INVALIDATED; all `E` gives REUSED; otherwise (any `U`, or no "
        "comparable recorded revision) REVALIDATION_REQUIRED. A result record at the baseline revision would give "
        "REEXECUTED.",
        "",
        "## 2. Result",
        "",
        f"Items classified: {len(rows)}; unclassified: {result['unclassified']}.",
        "",
        "| Disposition | Count |",
        "|---|---|",
    ]
    for name in ("REUSED", "INVALIDATED", "REEXECUTED", "REVALIDATION_REQUIRED"):
        lines.append(f"| {name} | {counts.get(name, 0)} |")
    lines += [
        "",
        "By kind:",
        "",
        "| Kind | REUSED | INVALIDATED | REEXECUTED | REVALIDATION_REQUIRED |",
        "|---|---|---|---|---|",
    ]
    for kind, per in result["counts_by_kind"].items():
        lines.append(
            f"| {kind} | {per.get('REUSED', 0)} | {per.get('INVALIDATED', 0)} | {per.get('REEXECUTED', 0)} | "
            f"{per.get('REVALIDATION_REQUIRED', 0)} |"
        )
    lines += ["", "REUSED items (equality on all eight dimensions, evidence):", ""]
    reused = [r for r in rows if r["disposition"] == "REUSED"]
    if not reused:
        lines.append("None. No item shows equality on all eight dimensions, so none is reused.")
    for r in reused:
        lines.append(f"- `{r['id']}`")
        for d in DIMENSIONS:
            lines.append(f"  - {d}: {r['dimensions'][d]['evidence']}")
    lines += [
        "",
        "Dimension summary over all items:",
        "",
        "| Dimension | EQUAL | DIFFERENT | UNKNOWN |",
        "|---|---|---|---|",
    ]
    for d in DIMENSIONS:
        per = result["dimension_summary"][d]
        lines.append(f"| {d} | {per.get('EQUAL', 0)} | {per.get('DIFFERENT', 0)} | {per.get('UNKNOWN', 0)} |")
    lines += [
        "",
        "## 3. Classification table",
        "",
        "Dimensions in order: "
        + ", ".join(DIMENSIONS)
        + ". Per-dimension evidence strings are in `classification.json`.",
        "",
        "| Item | Kind | EC rows | Recorded revision | Dims | Disposition |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        dims = "".join(letter[r["dimensions"][d]["state"]] for d in DIMENSIONS)
        rev = f"`{r['recorded_revision'][:12]}`" if r["recorded_revision"] else "none"
        ecs = ", ".join(r["ec_rows"]) or "-"
        lines.append(f"| `{r['id']}` | {r['kind']} | {ecs} | {rev} | `{dims}` | {r['disposition']} |")
    lines += ["", "## 4. Acceptance", ""]
    lines.append(f"- 0 unclassified items: {'met' if result['unclassified'] == 0 else 'NOT met'}.")
    lines.append(
        "- Every REUSED item shows equality on all eight dimensions: "
        f"{'met' if result['reused_ok'] else 'NOT met'} ({len(reused)} REUSED)."
    )
    lines.append(f"- Every doubtful item is REVALIDATION_REQUIRED: {'met' if result['doubt_ok'] else 'NOT met'}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", required=True, help="ECS-S0-01 inventory pin (must match baseline.json).")
    parser.add_argument(
        "--comparison-revision",
        default=None,
        help="Revision to compare each evidence item against (defaults to --revision). Use HEAD pin for ECS-S5-43.",
    )
    parser.add_argument(
        "--record-schema",
        default="ecs_s5_01_classification.v1",
        help="classification.json schema id (ecs_s5_43_final_classification.v1 for final table).",
    )
    parser.add_argument(
        "--record-title",
        default="ECS-S5-01 Evidence reuse classification (initial)",
        help="Markdown document title.",
    )
    parser.add_argument("--s0-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    git = Git(Path.cwd())
    try:
        baseline = git.run("rev-parse", "--verify", f"{args.revision}^{{commit}}").stdout.decode().strip()
        tree = git.run("rev-parse", f"{baseline}^{{tree}}").stdout.decode().strip()
        if not baseline or git.run("merge-base", "--is-ancestor", baseline, "HEAD").returncode != 0:
            print("baseline revision is not an ancestor of HEAD", file=sys.stderr)
            return 2
        comparison = baseline
        if args.comparison_revision:
            comparison = (
                git.run("rev-parse", "--verify", f"{args.comparison_revision}^{{commit}}").stdout.decode().strip()
            )
            if not comparison or git.run("merge-base", "--is-ancestor", comparison, "HEAD").returncode != 0:
                print("comparison revision is not an ancestor of HEAD", file=sys.stderr)
                return 2
        inventory_bytes = (args.s0_dir / "baseline.json").read_bytes()
        s0 = json.loads(inventory_bytes)
        if s0["baseline"]["revision"] != baseline:
            print("inventory revision differs from --revision", file=sys.stderr)
            return 2
        environment = current_environment()
        items = build_items(git, s0, baseline)
        attach_citations(git, items, baseline)
        for item in items:
            item["_baseline"] = comparison
        rows = sorted((evaluate(git, item, comparison, environment) for item in items), key=lambda r: r["id"])
    finally:
        git.close()

    counts: dict[str, int] = {}
    by_kind: dict[str, dict[str, int]] = {}
    dim_summary = {d: {} for d in DIMENSIONS}
    for r in rows:
        counts[r["disposition"]] = counts.get(r["disposition"], 0) + 1
        per = by_kind.setdefault(r["kind"], {})
        per[r["disposition"]] = per.get(r["disposition"], 0) + 1
        for d in DIMENSIONS:
            state = r["dimensions"][d]["state"]
            dim_summary[d][state] = dim_summary[d].get(state, 0) + 1
    allowed = {"REUSED", "INVALIDATED", "REEXECUTED", "REVALIDATION_REQUIRED"}
    result = {
        "schema": args.record_schema,
        "baseline_revision": baseline,
        "comparison_revision": comparison,
        "baseline_tree": tree,
        "record_title": args.record_title,
        "inventory_sha256": sha256(inventory_bytes),
        "current_environment": environment,
        "counts": counts,
        "counts_by_kind": dict(sorted(by_kind.items())),
        "dimension_summary": dim_summary,
        "unclassified": sum(1 for r in rows if r["disposition"] not in allowed),
        "reused_ok": all(
            all(r["dimensions"][d]["state"] == "EQUAL" for d in DIMENSIONS)
            for r in rows
            if r["disposition"] == "REUSED"
        ),
        "doubt_ok": all(
            r["disposition"] != "REUSED" or all(r["dimensions"][d]["state"] == "EQUAL" for d in DIMENSIONS)
            for r in rows
        ),
        "items": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    md_text = render_md(result)
    (args.out_dir / "classification.json").write_text(json_text, encoding="utf-8", newline="\n")
    (args.out_dir / "CLASSIFICATION_RECORD.md").write_text(md_text, encoding="utf-8", newline="\n")
    cmp_flag = f" --comparison-revision {comparison}" if comparison != baseline else ""
    default_schema = "ecs_s5_01_classification.v1"
    default_title = "ECS-S5-01 Evidence reuse classification (initial)"
    schema_flag = f" --record-schema {args.record_schema}" if args.record_schema != default_schema else ""
    title_flag = f' --record-title "{args.record_title}"' if args.record_title != default_title else ""
    record = {
        "schema": "ecs_s5_01_run_record.v1",
        "command": "uv run python "
        "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-01/classify_evidence_reuse.py "
        f"--revision {baseline}{cmp_flag}{schema_flag}{title_flag} "
        f"--s0-dir {args.s0_dir.as_posix()} --out-dir {args.out_dir.as_posix()}",
        "exit_code": 0 if result["unclassified"] == 0 and result["reused_ok"] else 1,
        "python": platform.python_version(),
        "revision": baseline,
        "tree": tree,
        "classification_json_sha256": sha256(json_text.encode()),
        "record_md_sha256": sha256(md_text.encode()),
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "inventory_sha256": result["inventory_sha256"],
    }
    (args.out_dir / "RUN_RECORD.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"counts": counts, "unclassified": result["unclassified"]}, sort_keys=True))
    return record["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
