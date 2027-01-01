# ruff: noqa: E501
"""Build the ECS-S7-04 binding table from BINDING_INPUT.json and the ECS-S5-31 surface mapping.

BINDING_INPUT.json is hand-written. The builder makes no verdict: it derives the PT-Q nodes of a surface from
the owner tasks of ECS-S5-31, copies each node entry, and computes the product delta against M3 from git.
A node entry may carry `by_surface` overrides where its record answers one surface and not another. A result
states its `scope` (FULL or SCOPED); a SCOPED result states its `limits`.
ARCH-FREEZE records are read at `arch_records_revision`. To refresh, edit that revision and the node entries.

Run from the repository root:
  python docs/project/maintainers/qualification/enterprise_campaign/ECS-S7-04/build_binding_table.py
  ... --check [--input FILE]   exit 2 invalid input, exit 1 committed outputs differ from a rebuild, else 0
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "BINDING_TABLE.json"
OUT_MD = HERE / "BINDING_TABLE.md"
PRODUCT_ROOTS = ("intergrax", "agents", "applications")
OTHER_CODE_ROOTS = ("scripts", "proof_infrastructure", ".github", "pyproject.toml", "uv.lock")
BLOCKER_KEYS = ("task", "missing", "owner", "revision", "clears")
NODE_RANGE = [f"PT-Q{n:02d}" for n in (5, 6, 7, 8, 9, 11, 12, 13)]  # PT-Q10 is VOID
FULL = "FULL_REQUAL_REQUIRED"
SCOPES = ("FULL", "SCOPED")
EC_EVIDENCE = (
    "The PT-Q result does not cover this change. EC evidence is to come from the consolidated qualification "
    "(EC specification section 1.8b phase B) or the ECS-S7-02 replay on the freeze candidate. "
    "It is not claimed to exist."
)


class InputError(Exception):
    """The input is incomplete, or a cited record or revision cannot be confirmed."""


def git(*args: str) -> str:
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8")
    if run.returncode != 0:
        raise InputError(f"git {' '.join(args)}: {run.stderr.strip()}")
    return run.stdout


def lines(*args: str) -> list[str]:
    return [p for p in git(*args).splitlines() if p]


def read_at(rev: str, path: str) -> str:
    return git("show", f"{rev}:{path}")


def require_blocker(blocker: dict | None, where: str) -> None:
    if not blocker or any(not str(blocker.get(k, "")).strip() for k in BLOCKER_KEYS):
        raise InputError(f"{where}: neither a result nor a complete blocker ({', '.join(BLOCKER_KEYS)})")


def check_node(name: str, node: dict, doc: dict) -> None:
    rev, m3 = doc["arch_records_revision"], doc["m3"]
    record = node.get("record")
    if record:
        if record["quote"] not in read_at(rev, record["path"]):
            raise InputError(f"{name}: quote not found in {record['path']} at {rev}")
    if node["status"] == "BLOCKED":
        require_blocker(node.get("blocker"), name)
        return
    if node["status"] != "RESULT" or not record:
        raise InputError(f"{name}: neither a result nor a blocker")
    if node.get("scope") not in SCOPES or (node["scope"] == "SCOPED" and not str(node.get("limits", "")).strip()):
        raise InputError(f"{name}: a result needs scope FULL or SCOPED, and SCOPED needs limits")
    carry = node.get("carried_by")
    if node["result_revision"] != m3:
        if not carry or m3 not in read_at(rev, carry["path"]) or carry["quote"] not in read_at(rev, carry["path"]):
            raise InputError(f"{name}: result at {node['result_revision']} is not bound to M3 by a cited record")


def build(input_path: Path) -> dict:
    doc = json.loads(input_path.read_text(encoding="utf-8"))
    rev, m3, g2 = doc["arch_records_revision"], doc["m3"], doc["g2"]
    ladder = None
    for path in doc["m3_records"]:
        text = read_at(rev, path)
        if path.endswith("SHA_LADDER.md"):
            ladder = text
    if ladder is None:
        raise InputError("m3_records has no SHA ladder")
    for label, sha in (("M3", m3), ("G2", g2)):
        if not any(row.startswith(f"| {label} | {sha} |") for row in ladder.splitlines()):
            raise InputError(f"the ladder at {rev} has no {label} row with {sha}")

    mapping = json.loads((ROOT / doc["mapping"]).read_text(encoding="utf-8"))
    classes = json.loads((ROOT / doc["classification"]).read_text(encoding="utf-8"))
    path_sets = {r["surface"]: r for r in classes["rows"] if r["class"] == FULL}
    surfaces = mapping["surfaces"]
    if sorted(s["surface"] for s in surfaces) != sorted(path_sets):
        raise InputError("ECS-S5-31 surfaces differ from the FULL_REQUAL_REQUIRED rows of ECS-S5-30")

    nodes = doc["nodes"]
    if sorted(nodes) != NODE_RANGE:
        raise InputError(f"nodes must be exactly {NODE_RANGE}")
    for name, node in nodes.items():
        entries = [(name, node)] + [(f"{name}[{s}]", v) for s, v in node.get("by_surface", {}).items()]
        for label, entry in entries:
            check_node(label, entry, doc)
            if "record" in entry and entry["result_revision"] != m3:
                span = (entry["result_revision"], m3)
                entry["product_files_differing_from_m3"] = len(
                    lines("diff", "--name-only", *span, "--", *PRODUCT_ROOTS)
                )

    product = lines("diff", "--name-only", m3, "HEAD", "--", *PRODUCT_ROOTS)
    other = lines("diff", "--name-only", m3, "HEAD", "--", *OTHER_CODE_ROOTS)
    rows = []
    for surface in surfaces:
        name, tasks = surface["surface"], surface["owner_tasks"]
        mapped = [n for n, v in nodes.items() if v["owner_task"] in tasks and name in v.get("surfaces", [name])]
        surface_blocker = doc["surface_blockers"].get(name)
        if surface_blocker:
            require_blocker(surface_blocker, name)
        if not mapped and not surface_blocker:
            raise InputError(f"{name}: neither a result nor a blocker (no PT-Q node, no surface blocker)")
        ps = path_sets[name]["path_set"]
        hit = [
            p for p in product + other if p in ps["files"] or any(p.startswith(d.rstrip("/") + "/") for d in ps["dirs"])
        ]
        found = {n: nodes[n].get("by_surface", {}).get(name, nodes[n]) for n in mapped}
        complete = bool(mapped) and not surface_blocker and all(v["status"] == "RESULT" for v in found.values())
        scoped = complete and any(v["scope"] == "SCOPED" for v in found.values())
        rows.append(
            {
                "surface": name,
                "state": ("BOUND_SCOPED" if scoped else "BOUND_FULL") if complete else "BLOCKED",
                "mapping_binding": surface["binding"],
                "owner_tasks": tasks,
                "nodes": [{"node": n, "status": v["status"], "scope": v.get("scope")} for n, v in found.items()],
                "surface_blocker": surface_blocker,
                "ec_change_in_path_set": hit,
                "ec_evidence": EC_EVIDENCE if hit else None,
            }
        )

    state = [r["state"] for r in rows]
    return {
        "item": doc["item"],
        "arch_records_revision": rev,
        "m3": m3,
        "g2": g2,
        "m3_authority": doc["m3_authority"],
        "m3_records": doc["m3_records"],
        "ec_product_revision": git("log", "-1", "--format=%H", "HEAD", "--", *PRODUCT_ROOTS).strip(),
        "ec_changed_product_files": product,
        "ec_changed_other_code_files": other,
        "counts": {
            "surfaces": len(rows),
            "surfaces_bound_full": state.count("BOUND_FULL"),
            "surfaces_bound_scoped": state.count("BOUND_SCOPED"),
            "surfaces_blocked": state.count("BLOCKED"),
            "nodes": len(nodes),
            "nodes_with_result": sum(v["status"] == "RESULT" for v in nodes.values()),
            "nodes_blocked": sum(v["status"] == "BLOCKED" for v in nodes.values()),
            "surfaces_without_node": sum(not r["nodes"] for r in rows),
            "surfaces_with_ec_change": sum(bool(r["ec_change_in_path_set"]) for r in rows),
        },
        "rows": rows,
        "nodes": nodes,
        "claims": "binding only, awaiting independent check: no acceptance, no PASS beyond what a cited record states, no qualification status change, no PT-Q rerun, no rung moved",
    }


def blocker_text(b: dict) -> str:
    return (
        f"Task: {b['task']}. Missing: {b['missing']}. Owner: {b['owner']}. "
        f"Revision: {b['revision']}. Clears: {b['clears']}."
    )


def render(t: dict) -> str:
    out = [
        "# ECS-S7-04: binding of full requalifications to ARCH-FREEZE",
        "",
        "Generated by `build_binding_table.py` from `BINDING_INPUT.json`; do not edit by hand.",
        "",
        f"- ARCH-FREEZE records read at `development` `{t['arch_records_revision']}`.",
        f"- M3 = `{t['m3']}`, G2 = `{t['g2']}`.",
        f"- {t['m3_authority']}",
        f"- EC product revision compared with M3: `{t['ec_product_revision']}`.",
        f"- Claims: {t['claims']}.",
        "",
        "## Counts",
        "",
        *[f"- {k}: {v}" for k, v in t["counts"].items()],
        "",
        "## EC changes after M3",
        "",
        "Product files (`intergrax/`, `agents/`, `applications/`):",
        *[f"- `{p}`" for p in t["ec_changed_product_files"]],
        "",
        "Other code outside `docs/` and `tests/`:",
        *[f"- `{p}`" for p in t["ec_changed_other_code_files"]],
        "",
        "A surface is marked when a changed file is in its ECS-S5-30 path set. Those path sets are not complete",
        "(ECS-S5-30 records modules beyond them), so no mark is not proof of no effect; ECS-S7-02 applies the change-impact rule.",
        "",
        "## Surfaces",
        "",
        "| Surface | State | PT-Q nodes (status) | EC change after M3 in path set |",
        "|---|---|---|---|",
    ]
    for r in t["rows"]:
        nodes = (
            ", ".join(f"{n['node']} {n['status']}" + (f" ({n['scope']})" if n["scope"] else "") for n in r["nodes"])
            or "none mapped"
        )
        hit = ", ".join(f"`{p.rsplit('/', 1)[1]}`" for p in r["ec_change_in_path_set"]) or "none"
        out.append(f"| {r['surface']} | {r['state']} | {nodes} | {hit} |")
    out += ["", "Each marked surface: " + EC_EVIDENCE, "", "## Surface-level blockers", ""]
    out += [f"- **{r['surface']}**. {blocker_text(r['surface_blocker'])}" for r in t["rows"] if r["surface_blocker"]]
    out += ["", "## Nodes"]
    for name, node in t["nodes"].items():
        entries = [(f"{name} ({node['owner_task']})", node)]
        entries += [(f"{name} for {s}", v) for s, v in node.get("by_surface", {}).items()]
        for label, n in entries:
            out += ["", f"### {label}: {n['status']}" + (f" ({n['scope']})" if n.get("scope") else ""), ""]
            out.append(f"- Record: `{n['record']['path']}`, quote: {n['record']['quote']}")
            out.append(f"- Result revision: `{n['result_revision']}`")
            out.append(f"- Verdict as recorded: {n['verdict']}")
            if n.get("limits"):
                out.append(f"- Scope limits (not PASS beyond this): {n['limits']}")
            out.append(f"- Produced by: {n['produced_by']}")
            out.append(f"- Verified by: {n['verified_by']}")
            if "product_files_differing_from_m3" in n:
                out.append(
                    f"- Product files differing between that revision and M3: {n['product_files_differing_from_m3']}"
                )
            if n["status"] == "BLOCKED":
                out.append(f"- Blocker. {blocker_text(n['blocker'])}")
            if n.get("note"):
                out.append(f"- Note: {n['note']}")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    check = "--check" in argv
    input_path = Path(argv[argv.index("--input") + 1]) if "--input" in argv else HERE / "BINDING_INPUT.json"
    try:
        table = build(input_path)
        outputs = {OUT_JSON: json.dumps(table, indent=2) + "\n", OUT_MD: render(table)}
    except (InputError, KeyError, ValueError, OSError) as error:
        print(f"INVALID: {type(error).__name__}: {error}")
        return 2
    if check:
        stale = [
            p.name
            for p, text in outputs.items()
            if not p.is_file() or p.read_bytes().replace(b"\r\n", b"\n") != text.encode()
        ]
        if stale:
            print(f"STALE: {stale} differ from a rebuild")
            return 1
        print(f"OK: {table['counts']}")
        return 0
    if input_path.resolve() != (HERE / "BINDING_INPUT.json").resolve():
        print("INVALID: --input is for --check only")
        return 2
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT_JSON.name}, {OUT_MD.name}: {table['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
