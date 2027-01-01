# ruff: noqa: E501
"""Build the ECS-S5-32 Campaign C dossier from the committed records of ECS-S5-28..ECS-S5-31, the current
surface blockers of ECS-S7-04 and the cited ARCH-FREEZE records.

The builder makes no decision and no verdict. Every count, class, exit code and revision in the output is
read from an input file; a missing, duplicated or UNKNOWN surface, a FULL_REQUAL_REQUIRED surface without an
owner task or an exact blocker, or an unparsable record stops the build (DossierError, exit 2).

Writes CAMPAIGN_C_DOSSIER.json and CAMPAIGN_C_DOSSIER.md next to this script. The output holds no timestamp
and no git state, so the same inputs give the same bytes.

Run from the repository root:
  uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-32/build_campaign_c_dossier.py
  ... --check   rebuild in memory and compare with the committed files (exit 1 on any difference)

This is the producer's dossier. The clause "dossier independently verified" is OPEN until the separate
verifier item ECS-S5-32-V records a verdict; the builder never sets it to anything else.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
EC = "docs/project/maintainers/qualification/enterprise_campaign"
SPEC = "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"
HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "CAMPAIGN_C_DOSSIER.json"
OUT_MD = HERE / "CAMPAIGN_C_DOSSIER.md"
BUILDER_REL = f"{EC}/ECS-S5-32/build_campaign_c_dossier.py"

# The revision of the development tree on which the producer read the inputs. The probes of section 1.3 are read
# from the tree the dossier is rebuilt on; the sha256 of each probed file is in the JSON.
PRODUCER_REVISION = "1ba9fbeb8c601dd0ccb305b0a4916f5db59cd991"

F = {
    "a3_record": f"{EC}/ECS-S5-28/A3_004_DISPOSITION_RECORD.md",
    "a3_vaud": f"{EC}/ECS-S5-28/V_AUD_INDEPENDENT_VERIFICATION.md",
    "a6_record": f"{EC}/ECS-S5-29/A6_004_DISPOSITION_RECORD.md",
    "a6_vaud": f"{EC}/ECS-S5-29/V_AUD_INDEPENDENT_VERIFICATION.md",
    "cls": f"{EC}/ECS-S5-30/SURFACE_CLASSIFICATION.json",
    "cls_record": f"{EC}/ECS-S5-30/SURFACE_CLASSIFICATION_RECORD.md",
    "judgements": f"{EC}/ECS-S5-30/SURFACE_JUDGEMENTS.json",
    "verdict_1": f"{EC}/ECS-S5-30/INDEPENDENT_VERDICT.md",
    "verdict_2": f"{EC}/ECS-S5-30/INDEPENDENT_VERDICT_V2.md",
    "replay_1": f"{EC}/ECS-S5-31/REPLAY_1.md",
    "replay_2": f"{EC}/ECS-S5-31/REPLAY_2.md",
    "bind_md": f"{EC}/ECS-S5-31/REQUALIFICATION_BINDINGS.md",
    "bind_json": f"{EC}/ECS-S5-31/REQUALIFICATION_BINDINGS.json",
    "current_blockers": f"{EC}/ECS-S7-04/BINDING_INPUT.json",
    "afclose_check": f"{EC}/ECS-S7-04/INDEPENDENT_CHECK_AFCLOSE.md",
    "dossier_verification": f"{EC}/ECS-S5-32/INDEPENDENT_VERIFICATION.md",
    "m3_run_results": "docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md",
    "m3_run_digest": "docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json",
}
# Read-only probes of the current state of what the two blockers wait for.
P = {
    "frz_matrix": "docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md",
    "ladder": "docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md",
    "ent_baseline": "tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json",
}
OPD = f"{EC}/OPERATOR_DECISIONS_2026-12-14.md"
FULL = "FULL_REQUAL_REQUIRED"
CLASSES = ("NO_PRODUCT_DELTA", "TARGETED_REPLAY", FULL)
BLOCKER_KEYS = ("missing_input", "owner", "revision", "unblocking_input")
FRZ_ROWS = ("FRZ-BND-05", "FRZ-PRD-07", "FRZ-BND-01")
STATUSES = ("MET", "MET WITH RESIDUE", "NOT MET", "OPEN (verifier)")


AF = "docs/project/maintainers/qualification/arch_freeze_program"


class DossierError(Exception):
    """An input is missing, inconsistent or unparsable; the dossier is not built."""


def closure_evidence() -> list[str]:
    """What the published ARCH-FREEZE records give for A3-004 part 2; each cited quote must exist."""
    cites = {
        f"{AF}/w7_records/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md": "| FRZ-BND-05 | PASS | STANDS | cited tests green in CI at the M3-identical tree |",
        f"{AF}/w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md": "full run 52233897973 (all non-skipped jobs success",
        f"{AF}/w7_records/rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md": "FRZ-PRD-07",
        f"{AF}/w7_records/AFS_W7_21_PROMOTION_MAP_M3.md": "FRZ-BND-01",
        f"{AF}/operator_decisions/OD-AF-112-ENTRY-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md": "promotion is a reserved decision",
        F["m3_run_results"]: "passed the step `Verify HEAD equals qualification SHA`",
    }
    for path, quote in cites.items():
        if quote not in read(path):
            raise DossierError(f"quote not found in {path}: {quote}")
    scope_quote = "Full CI runs `tests/unit` and gates; `tests/qualification` suites outside PT-B01 and the replay are not part of this verdict."
    if scope_quote not in read(f"{AF}/w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md"):
        raise DossierError("the full CI scope statement is not in the W7-02 record")
    carry, run, wp_l, pmap, od112, results = (f"`{p}`" for p in cites)
    digest = json.loads(read(F["m3_run_digest"]))

    def entry(name: str) -> dict:
        found = [v for k, v in _walk(digest) if k == f"tests/qualification/prod_q/{name}.py"]
        if len(found) != 1 or found[0]["passed"] != found[0]["tests"]:
            raise DossierError(f"run digest: {name} is not a single all-passed entry")
        return found[0]

    p2c = entry("test_prod_q_r1_r7_q_p2_c_http_execution_admission")
    p2n = entry("test_prod_q_r1_r7_q_p2_strict_production_integrated_e2e")
    return [
        "- Earlier related work over the ECS-S3 records (`ECS-S3-05`, `ECS-S3-06`, `ECS-S3-09`; EQOA-A3-026 and A3-028) did not by itself promote a row or replay on an integrated revision.",
        f"- After the ARCH-FREEZE closure, verdict on part 2: **PARTLY**. (a) Integrated revision: M3 is pinned on the ladder (delegate-pinned). (b) Replay on record, two CI runs. Full run 52233897973 at `924360fe`, equal to M3 outside documentation ({run}), covers `FRZ-BND-01`, `FRZ-BND-05` and the unit node of `FRZ-PRD-07` only: full CI does not run the `prod_q` nodes that `FRZ-PRD-07` cites, so the carry record's 'cited tests green in CI' overstates that run for this row ({carry}). Run 52758776104 ({results}) checked out exactly M3 and passed the step `Verify HEAD equals qualification SHA`; its digest (`{F['m3_run_digest']}`) shows the `FRZ-PRD-07` files green, P2-C admission {p2c['passed']}/{p2c['tests']} and P2 strict end-to-end {p2n['passed']}/{p2n['tests']}. Limits of that run: overall conclusion red, one unrelated `prod_q` node failed, results at file level. `FRZ-PRD-07` also has the auditor's own run at `ef79ae44` ({wp_l}). The row review did not execute the tests at M3. (c) Promotion: the three rows are `PASS` ({pmap}) under `OD-AF-112` point 8 ({od112}); that record says the Operator's reply names no SHA and no points. It answers the promotion half of OPD-15 only.",
        "- Remaining for A3-004 part 2: an independent verdict on `ECS-S5-28` part 2 that judges both runs against the clean replay of OPD-15, or runs a replay of the three rows itself. Neither run is a checkout of M3 for `FRZ-BND-01` and `FRZ-BND-05`. The finding stays `PLANNED`.",
    ]


def a6_closure_line() -> str:
    """The A6-004 state after the closure, with the independent OPD-14 verdict and its limits."""
    quote = "**My verdict on OPD-14: MET, scoped.**"
    if quote not in read(F["afclose_check"]):
        raise DossierError(f"quote not found in {F['afclose_check']}: {quote}")
    return (
        f"- A6-004 after the ARCH-FREEZE closure: the current pin is set in `{AF}/w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md` (FULL certifying run at M3) and signed as `OD-ENT-01` by the Operator's delegate (`iiac_evidence/ENT-AUDIT-X/operator_decisions/OD_ENT_01_AFS_W8_02.json`, `record_origin: operator-delegate`, baseline M3). "
        f'Independent verdict (`{F["afclose_check"]}`, section 4): "My verdict on OPD-14: MET, scoped." It covers the order OPD-14 fixes (certifying run first, then audit, certification, signature and promotion). '
        "Its limits: neither the auditor nor the certifier reran a test and findings F-W802-001 to 008 are open; the signature is by a delegate, on an Operator line that an agent session transcribed; M3 was pinned by delegation; the reviewer is an AI session, not an external audit. "
        "It does not disposition A6-004: part (b), the criterion-level mapping, is still not established (`"
        + F["a6_record"]
        + "`). The A6-004 finding stays `PLANNED`."
    )


def earlier_verification(root: Path = ROOT) -> dict:
    t = read(F["dossier_verification"], root)
    rev = find(r"^Verified revision: `development` @ `([0-9a-f]{40})`", t, "earlier verified revision").group(1)
    verdict = find(r"^## Overall verdict: (.+)$", t, "earlier verification verdict").group(1).strip()
    return {"file": F["dossier_verification"], "revision": rev, "verdict": verdict}


def _walk(node: object):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def add_current_blockers(surfaces: dict, root: Path) -> None:
    doc = json.loads(read(F["current_blockers"], root))
    current = doc["surface_blockers"]
    unknown = sorted(set(current) - {r["surface"] for r in surfaces["rows"]})
    if unknown:
        raise DossierError(f"current blockers for unknown surfaces: {unknown}")
    for r in surfaces["rows"]:
        b = current.get(r["surface"])
        if b is not None:
            if not all(str(b.get(k, "")).strip() for k in ("task", "missing", "owner", "revision", "clears")):
                raise DossierError(f"{r['surface']}: incomplete current blocker")
            r["current_blocker"] = b


def read(rel: str, root: Path = ROOT) -> str:
    p = root / rel
    if not p.is_file():
        raise DossierError(f"missing input: {rel}")
    return p.read_text(encoding="utf-8")


def sha(rel: str, root: Path = ROOT) -> str:
    return hashlib.sha256((root / rel).read_bytes()).hexdigest()


def find(pattern: str, text: str, what: str, flags: int = re.M) -> re.Match:
    m = re.search(pattern, text, flags)
    if not m:
        raise DossierError(f"cannot parse {what}")
    return m


def section(text: str, heading_regex: str, what: str) -> str:
    m = find(rf"^## {heading_regex}.*$", text, what)
    rest = text[m.end() :]
    n = re.search(r"^## ", rest, re.M)
    return rest[: n.start()] if n else rest


def table_rows(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows[1:] if rows else rows  # drop header


def bullet(block: str, label: str, what: str) -> str:
    m = find(rf"^- {re.escape(label)}: (.*)$", block, what)
    return m.group(1).strip()


# ---------------------------------------------------------------- findings


def parse_finding(
    key: str, rec: str, vaud: str, rec_heading: str, vaud_verdict_regex: str, finding_id: str, root: Path
) -> dict:
    rec_t, vaud_t = read(rec, root), read(vaud, root)
    rec_rev = find(r"^Revision: `development` @ `([0-9a-f]{40})`", rec_t, f"{key} record revision").group(1)
    vaud_rev = find(
        r"^Revision verified: `(?:origin/)?development` @ `([0-9a-f]{40})`", vaud_t, f"{key} V-AUD revision"
    ).group(1)
    verdict = find(vaud_verdict_regex, vaud_t, f"{key} V-AUD verdict", re.M | re.S).group(1)
    verifier = find(r"^Verifier: (.+)$", vaud_t, f"{key} verifier").group(1)
    disp_block = section(rec_t, r"\d+\. Disposition \(C-DSP\)", f"{key} disposition table")
    parts = []
    for cells in table_rows(disp_block):
        if len(cells) != 3:
            raise DossierError(f"{key}: disposition row is not 3 cells: {cells}")
        is_blocker = "EXACT BLOCKER" in cells[1]
        parts.append(
            {
                "item": cells[0],
                "disposition": cells[1],
                "kind": "EXACT_BLOCKER" if is_blocker else "DELIVERED",
                "evidence_link": cells[2],
            }
        )
    if not parts:
        raise DossierError(f"{key}: no disposition rows")
    blk = section(rec_t, rec_heading, f"{key} blocker section")
    blocker = {
        "quote": next((p["disposition"] for p in parts if p["kind"] == "EXACT_BLOCKER"), None),
        "missing_input": bullet(blk, "Missing input", f"{key} missing input"),
        "owner": bullet(blk, "Owner", f"{key} owner"),
        "unblocks": bullet(blk, "Unblocks it", f"{key} unblocking input"),
        "revision": rec_rev,
    }
    if blocker["quote"] is None or "not a disposition" not in blocker["quote"]:
        raise DossierError(f"{key}: no 'EXACT BLOCKER (not a disposition)' row")
    if "the matrix closure criterion" not in rec_t.lower() and "closure criterion" not in rec_t.lower():
        raise DossierError(f"{key}: record does not state the matrix closure criterion")
    stays_planned = bool(re.search(r"stays `PLANNED`", rec_t))
    return {
        "finding": finding_id,
        "record": rec,
        "record_revision": rec_rev,
        "record_sha256": sha(rec, root),
        "verification": vaud,
        "verification_sha256": sha(vaud, root),
        "verified_revision": vaud_rev,
        "independent_verdict": verdict,
        "verifier": verifier,
        "parts": parts,
        "delivered_parts": sum(p["kind"] == "DELIVERED" for p in parts),
        "blocker_parts": sum(p["kind"] == "EXACT_BLOCKER" for p in parts),
        "blocker": blocker,
        "matrix_status_after_record": "PLANNED" if stays_planned else "UNSTATED",
        "verdict_scope": "SCOPED" if verdict.endswith("SCOPED") else "UNSCOPED",
    }


def probe_state(root: Path) -> dict:
    """Current state of what the two blockers wait for, read from committed files (no git state)."""
    matrix = read(P["frz_matrix"], root)
    rows = {}
    for rid in FRZ_ROWS:
        m = re.search(rf"^\| {re.escape(rid)} \| (\w+) \|", matrix, re.M)
        if not m:
            raise DossierError(f"FRZ row {rid} not found in the acceptance matrix")
        rows[rid] = m.group(1)
    ladder = read(P["ladder"], root)
    rungs = {}
    for rung in ("G2", "R", "FCS", "M3"):
        m = re.search(rf"^\| {rung} \| (NOT SET|[^|]+) \|", ladder, re.M)
        if not m:
            raise DossierError(f"ladder rung {rung} not found")
        rungs[rung] = m.group(1).strip()
        if re.search(rf"^\| {rung} \| [^|]+ \| \*\*PENDING", ladder, re.M):
            rungs[rung] += " (PENDING, not current for this G2)"
    pin = json.loads(read(P["ent_baseline"], root))["check_manifest_digest"]
    a6 = read(F["a6_record"], root)
    recorded_pin = find(r"`check_manifest_digest = ([0-9a-f]{64})`", a6, "A6-004 recorded pin").group(1)
    return {
        "frz_rows_status": rows,
        "ladder_rungs": rungs,
        "ent_baseline_check_manifest_digest": pin,
        "a6_record_pin": recorded_pin,
        "pin_unchanged_since_a6_record": pin == recorded_pin,
        "files": {k: {"path": v, "sha256": sha(v, root)} for k, v in P.items()},
    }


# ---------------------------------------------------------------- surfaces


def spec_scope_ids(root: Path) -> list[str]:
    t = read(SPEC, root)
    sec = find(r"^#### ECS-S5-30 .*?(?=^#### )", t, "ECS-S5-30 section", re.M | re.S).group(0)
    scope = find(r"^- \*\*Scope:\*\* (.*?); classes ", sec, "ECS-S5-30 scope").group(1)
    ids = []
    for tok in [x.strip() for x in scope.split(",")]:
        ids.append("CODEOWNERS_DELTA" if tok.lower() == "codeowners delta" else tok)  # EBH-5/6/7 is one token
    out = ids
    return out


def join_surfaces(cls_rows: list[dict], bind_rows: list[dict], expected: list[str]) -> list[dict]:
    """Join S5-30 and S5-31 per surface; raise on a missing, duplicated, UNKNOWN or unbound surface."""
    ids = [r.get("surface") for r in cls_rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise DossierError(f"duplicated surface in classification: {dup}")
    if set(ids) != set(expected) or len(ids) != len(expected):
        raise DossierError(
            f"surface set differs from the specification: missing {sorted(set(expected) - set(ids))}, extra {sorted(set(ids) - set(expected))}"
        )
    bids = [r.get("surface") for r in bind_rows]
    bdup = sorted({i for i in bids if bids.count(i) > 1})
    if bdup:
        raise DossierError(f"duplicated surface in bindings: {bdup}")
    bind = {r["surface"]: r for r in bind_rows}
    out = []
    for r in cls_rows:
        s, cls = r["surface"], r.get("class")
        if cls == "UNKNOWN" or cls not in CLASSES:
            raise DossierError(f"{s}: class {cls!r} is not one of {CLASSES}")
        rev = str(r.get("qualified_revision", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise DossierError(f"{s}: qualified revision is not a full sha")
        row = {
            "surface": s,
            "class": cls,
            "qualified_revision": rev,
            "qualification_record": r.get("qualification_record"),
        }
        if cls == FULL:
            b = bind.get(s)
            if b is None:
                raise DossierError(f"{s}: FULL_REQUAL_REQUIRED without a binding row")
            if b.get("class") != cls:
                raise DossierError(f"{s}: binding class {b.get('class')!r} differs from the classification")
            tasks = list(b.get("owner_tasks") or [])
            blocker = b.get("blocker")
            if blocker is not None and not all(str(blocker.get(k, "")).strip() for k in BLOCKER_KEYS):
                raise DossierError(f"{s}: incomplete exact blocker")
            if not tasks and blocker is None:
                raise DossierError(f"{s}: FULL_REQUAL_REQUIRED without an owner task or an exact blocker")
            if b.get("binding") == "BOUND" and not tasks:
                raise DossierError(f"{s}: BOUND without an owner task")
            if b.get("binding") != "BOUND" and blocker is None:
                raise DossierError(f"{s}: binding {b.get('binding')!r} without an exact blocker")
            row.update(
                binding=b["binding"],
                owner_tasks=tasks,
                exact_blocker={k: blocker[k] for k in BLOCKER_KEYS} if blocker else None,
                requalification="NOT REQUALIFIED (owner has not acted; no PT-Q gate rerun by Campaign C)",
            )
        else:
            owner = (r.get("replay_or_owner") or {}).get("owner")
            if not owner:
                raise DossierError(f"{s}: {cls} without a stated owner")
            row.update(
                binding="NOT REQUIRED",
                owner_tasks=[],
                exact_blocker=None,
                owner_statement=owner,
                requalification="none required (zero product delta)",
            )
        out.append(row)
    stray = sorted(set(bind) - {r["surface"] for r in out if r["class"] == FULL})
    if stray:
        raise DossierError(f"binding rows for surfaces that are not FULL: {stray}")
    return out


def parse_surfaces(root: Path) -> dict:
    cls = json.loads(read(F["cls"], root))
    bind = json.loads(read(F["bind_json"], root))
    expected = spec_scope_ids(root)
    rows = join_surfaces(cls["rows"], bind["surfaces"], expected)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    if counts != cls["class_counts"]:
        raise DossierError(f"computed class counts {counts} differ from the file {cls['class_counts']}")
    if cls["surface_count"] != len(rows) or len(rows) != 18:
        raise DossierError("surface_count is not 18")
    binding_counts: dict[str, int] = {}
    for r in rows:
        binding_counts[r["binding"]] = binding_counts.get(r["binding"], 0) + 1
    v1, v2 = read(F["verdict_1"], root), read(F["verdict_2"], root)
    res1 = find(r"^## Result: (.+)$", v1, "first verdict result").group(1).strip()
    res2 = find(r"^## Result: (.+)$", v2, "second verdict result").group(1).strip()
    f_rows = table_rows(section(v2, r"Check 2: first verdict findings F1 to F9", "F1-F9 table"))
    first_findings = [{"finding": c[0], "state_at_v2": c[1]} for c in f_rows]
    v2_rows = table_rows(section(v2, "Findings", "V2 findings table"))
    v2_findings = [{"id": c[0], "severity": c[1]} for c in v2_rows if re.fullmatch(r"V2-\d", c[0])]
    rec = read(F["cls_record"], root)
    r2 = {}
    for c in table_rows(section(rec, r"R2 findings .*", "R2 table")):
        m = re.match(r"(V2-\d)", c[0])
        if m:
            r2[m.group(1)] = c[1]
    for v in v2_findings:
        v["claimed_state_after_r2"] = r2.get(v["id"], "NOT STATED")
        if v["id"] == "V2-4":
            v["claimed_state_after_r2"] = (
                "moved to ECS-S5-31-RR (R2: 'Not done here: owner tasks belong to ECS-S5-31-RR')"
            )
    verdict_files = sorted(p.name for p in (root / EC / "ECS-S5-30").glob("INDEPENDENT_VERDICT*.md"))
    if verdict_files != ["INDEPENDENT_VERDICT.md", "INDEPENDENT_VERDICT_V2.md"]:
        raise DossierError(f"unexpected verdict files in ECS-S5-30: {verdict_files}")
    return {
        "specification_scope_ids": expected,
        "surface_count": len(rows),
        "class_counts": counts,
        "unknown_count": 0,
        "binding_counts": binding_counts,
        "classification_base": cls["base"],
        "rows": rows,
        "verdicts": {
            "first": {"file": F["verdict_1"], "result": res1, "sha256": sha(F["verdict_1"], root)},
            "second": {"file": F["verdict_2"], "result": res2, "sha256": sha(F["verdict_2"], root)},
            "first_findings_state_at_v2": first_findings,
            "second_findings": v2_findings,
            "verdict_files_present": verdict_files,
            "r2_independently_verified": False,
        },
    }


# ---------------------------------------------------------------- replays


def _code_block(text: str) -> str:
    m = find(r"```text\n(.*?)```", text, "command block", re.S)
    return re.sub(r"\s*\n\s+", " ", m.group(1).strip())


def parse_replays(root: Path, surfaces: dict) -> dict:
    r1, r2 = read(F["replay_1"], root), read(F["replay_2"], root)
    rev1 = find(r"^- Revision: `([0-9a-f]{40})`", r1, "replay 1 revision").group(1)
    e1 = find(r"Exit code \*\*(\d+)\*\*: (\d+) passed, (\d+) failed", r1, "replay 1 exit")
    aborted = []
    prev = None
    for m in re.finditer(
        r"^\d\. (.*?exit (\d+).*?)$", section(r1, "Repeats and aborted attempts", "replay 1 aborted"), re.M
    ):
        nm = re.search(r"[Nn]ame `([^`]+)`", m.group(1))
        prev = nm.group(1) if nm else prev
        if int(m.group(2)) != 0 and "0 tests" in m.group(1):
            cause = (
                "refused because the name was already used by a different command"
                if "refused" in m.group(1)
                else "harness error"
            )
            aborted.append({"name": prev, "exit": int(m.group(2)), "cause": cause})
    if not aborted:
        raise DossierError("replay 1 aborted attempts not parsed")
    rev2 = find(r"^- Revision of the replay: `([0-9a-f]{40})`", r2, "replay 2 revision").group(1)
    e2 = find(r"Exit code \*\*(\d+)\*\*: (\d+) collected, \*\*(\d+) passed, (\d+) failed\*\*", r2, "replay 2 exit")
    failed = [
        m.group(1).strip()
        for m in re.finditer(r"^\d\. `([^`]+(?:::[^`]*)?)`", section_text(r2, "Failed tests:", "Exact path set"), re.M)
    ]
    if len(failed) != int(e2.group(4)):
        raise DossierError(f"replay 2 lists {len(failed)} failed tests, header says {e2.group(4)}")
    owners = []
    for c in table_rows(section(r2, "Exact path set .*", "replay 2 owner table")):
        owners.append({"last_change_commit": c[0], "owner": c[1], "paths": c[2]})
    bind = json.loads(read(F["bind_json"], root))
    unscoped = bind["unscoped_production_paths_at_head"]
    if unscoped["revision"] != rev2:
        raise DossierError("unscoped path set revision differs from replay 2 revision")
    counters = {}
    for c in table_rows(section(r2, r"`all_counters\(\)` at .*", "replay 2 counters")):
        counters[c[0]] = int(c[1].strip("*"))
    b3 = bind["carried_blockers"]["B3"]["owner"]
    b1 = bind["carried_blockers"]["B1"]["owner"]
    bt = find(
        r"exit (\d+), (\d+) passed in", section(r2, "Bindings test", "replay 2 bindings test"), "bindings test run"
    )
    full_n = surfaces["class_counts"].get(FULL, 0)
    targeted_n = surfaces["class_counts"].get("TARGETED_REPLAY", 0)
    runs = [
        {
            "id": "REPLAY_1",
            "record": F["replay_1"],
            "surface": "DUP-X (first step, FULL surface)",
            "command": _code_block(r1),
            "revision": rev1,
            "exit_code": int(e1.group(1)),
            "passed": int(e1.group(2)),
            "failed": int(e1.group(3)),
            "result": "GREEN" if int(e1.group(1)) == 0 else "RED",
            "aborted_attempts": aborted,
            "note": "gate files only; not PT-Q05 and not a DUP-X requalification",
        },
        {
            "id": "REPLAY_2 (run s531rr)",
            "record": F["replay_2"],
            "surface": "ROADMAP-REPLAY-X gate files and PDC-X unit files (FULL surfaces)",
            "command": _code_block(r2),
            "revision": rev2,
            "exit_code": int(e2.group(1)),
            "collected": int(e2.group(2)),
            "passed": int(e2.group(3)),
            "failed": int(e2.group(4)),
            "result": "GREEN" if int(e2.group(1)) == 0 else "RED",
            "failed_tests": failed,
            "note": "the replay gate is red; recorded as red, never as a pass",
        },
        {
            "id": "bindings test (S5-31)",
            "record": F["replay_2"],
            "surface": "binding record check, no surface",
            "command": "uv run pytest tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py -v -rs",
            "revision": f"{rev2} (uncommitted tree)",
            "exit_code": int(bt.group(1)),
            "passed": int(bt.group(2)),
            "failed": 0,
            "result": "GREEN" if int(bt.group(1)) == 0 else "RED",
            "note": "REPLAY_2 states the test was not run before the edits",
        },
    ]
    causes = [
        {
            "cause": f"{len(unscoped['paths'])} production paths since repin base {unscoped['repin_base'][:9]} without a ledger row",
            "failed_tests": [failed[0]],
            "owners": sorted({o["owner"] for o in owners}),
            "gate_owner": b1,
        },
        {
            "cause": f"counter historical_evidence_invalidated_by_later_changes = {counters.get('historical_evidence_invalidated_by_later_changes')} (expected 0)",
            "failed_tests": failed[1:],
            "owners": [b3],
            "gate_owner": b3,
        },
        {
            "cause": f"counter vendor_neutrality_replay_failures = {counters.get('vendor_neutrality_replay_failures')} (expected 0)",
            "failed_tests": failed[2:],
            "owners": [b3],
            "gate_owner": b3,
        },
    ]
    return {
        "targeted_replay_surfaces": targeted_n,
        "full_surfaces": full_n,
        "runs": runs,
        "red_runs": [r["id"] for r in runs if r["result"] == "RED"],
        "red_causes_and_owners": causes,
        "counters_at_replay_2": counters,
        "unscoped_path_count": len(unscoped["paths"]),
        "carried_blockers": {
            k: {"state": v["state"], "owner": v["owner"]} for k, v in bind["carried_blockers"].items()
        },
        "pt_q_gates_rerun": False,
        "ladder_state_at_binding": {
            "revision": bind["base_revision"],
            "quote": bind["ladder_state"]["quote"],
        },
    }


def section_text(text: str, start_marker: str, end_marker: str) -> str:
    a = text.find(start_marker)
    b = text.find(end_marker, a)
    if a < 0 or b < 0:
        raise DossierError(f"cannot slice {start_marker!r}..{end_marker!r}")
    return text[a:b]


# ---------------------------------------------------------------- acceptance and assembly

NOT_PROVEN = [
    "That any FULL surface is requalified: none was; the 17 stay un-requalified until their ARCH-FREEZE owner acts, and no PT-Q gate was rerun here.",
    "That A3-004 part 2 or A6-004 part (b) is closed: both findings stay PLANNED in the matrix; closure needs the exact blockers lifted.",
    "That the ROADMAP-REPLAY-X gate passes: REPLAY_2 is red (5 failed); which paths make up the two red counters was not traced by any input.",
    "That the ECS-S5-30 R2 corrections (PR 1753) were verified independently: the second verdict reviews the state before R2 and no later verdict exists.",
    "That the path sets and AST kind split of the classification are complete: the second verdict did not review 13 of the 17 path sets nor the kind split of the 932 B2 paths.",
    "That the PDC-X, EBH-7 and DUP-X Operator-mode suites pass: they were not run (REPLAY_1 ran 3 DUP-X files, REPLAY_2 ran 3 PDC-X unit files).",
    "That this revision of the dossier is independently verified: this is the producer's work; the recorded verification (INDEPENDENT_VERIFICATION.md) covers an earlier revision.",
    "That this revision of the dossier is reproducible by anyone other than its producer: only an earlier revision was reproduced by a separate verifier.",
    "That later merged work did or did not satisfy an exact blocker beyond the file probes in section 1.3 (a probe of three committed files, not an audit).",
    "That the qualification status of any surface, FRZ row or register row changed: this dossier changes none.",
]


def assemble(root: Path = ROOT) -> dict:
    a3 = parse_finding(
        "A3-004",
        F["a3_record"],
        F["a3_vaud"],
        r"\d+\. Exact blocker",
        r"^## Overall verdict\s+(\w+)",
        "EQOA-A3-004",
        root,
    )
    a6 = parse_finding(
        "A6-004",
        F["a6_record"],
        F["a6_vaud"],
        r"\d+\. Part held: exact blocker",
        r"^Verdict: \*\*(\w+)\*\*",
        "EQOA-A6-004",
        root,
    )
    probes = probe_state(root)
    surfaces = parse_surfaces(root)
    add_current_blockers(surfaces, root)
    earlier = earlier_verification(root)
    replays = parse_replays(root, surfaces)
    spec = read(SPEC, root)
    acc = (
        find(r"#### ECS-S5-32 .*?^- \*\*Acceptance:\*\* (.*?)$", spec, "ECS-S5-32 acceptance", re.M | re.S)
        .group(1)
        .strip()
    )
    findings = [a3, a6]
    n_full_disp = sum(1 for f in findings if f["blocker_parts"] == 0)
    n_bound = sum(1 for r in surfaces["rows"] if r["class"] == FULL and r["owner_tasks"])
    n_blocked = sum(1 for r in surfaces["rows"] if r["exact_blocker"])
    red = replays["red_runs"]
    cmd_build = f"uv run python {BUILDER_REL} --check"
    table = [
        {
            "clause": "2/2 findings dispositioned",
            "status": "NOT MET" if n_full_disp < 2 else "MET",
            "detail": f"Literal reading: {n_full_disp} of 2 findings have every part dispositioned. Both carry a delivered part ({a3['delivered_parts']}+{a6['delivered_parts']}) confirmed by an independent {a3['independent_verdict']}/{a6['independent_verdict']} verdict, and one part each that its own record calls 'EXACT BLOCKER (not a disposition)' ({a3['blocker_parts']}+{a6['blocker_parts']}). The residue is named in section 1; both findings stay PLANNED.",
            "path": f"{a3['record']}; {a6['record']}",
            "command": f"grep -n 'EXACT BLOCKER' {a3['record']} {a6['record']}",
        },
        {
            "clause": "18/18 surfaces classified, 0 UNKNOWN",
            "status": "MET WITH RESIDUE" if not surfaces["verdicts"]["r2_independently_verified"] else "MET",
            "detail": f"{surfaces['surface_count']} rows, classes {surfaces['class_counts']}, {surfaces['unknown_count']} UNKNOWN, every row has a qualified revision and an owner or exact blocker (builder enforces). Residue: the second verdict ({surfaces['verdicts']['second']['result']}) predates the R2 corrections; no independent verdict covers R2.",
            "path": F["cls"],
            "command": cmd_build,
        },
        {
            "clause": "replays complete (run, exit code, revision recorded)",
            "status": "MET",
            "detail": f"{replays['targeted_replay_surfaces']} surfaces are TARGETED_REPLAY; the replays that exist are recorded with command, revision and exit code: {', '.join(r['id'] + ' exit ' + str(r['exit_code']) for r in replays['runs'])}.",
            "path": f"{F['replay_1']}; {F['replay_2']}",
            "command": f"grep -n 'Exit code' {F['replay_1']} {F['replay_2']}",
        },
        {
            "clause": "replay gate green",
            "status": "NOT MET" if red else "MET",
            "detail": f"Red run(s): {', '.join(red) or 'none'}; {replays['runs'][1]['failed']} failed of {replays['runs'][1]['collected']} at {replays['runs'][1]['revision'][:9]}. Causes and owners are in section 3; recorded as red, not as a pass.",
            "path": F["replay_2"],
            "command": f"grep -n 'Exit code' {F['replay_2']}",
        },
        {
            "clause": "bindings complete (every FULL surface: owner task or exact blocker)",
            "status": "MET WITH RESIDUE" if n_blocked else "MET",
            "detail": f"{surfaces['class_counts'].get(FULL, 0)} of {surfaces['class_counts'].get(FULL, 0)} FULL surfaces carry an owner task ({n_bound}) or an exact blocker ({n_blocked}; some carry both). Residue: the owner tasks are not shown as finished here (ladder {', '.join(f'{k} {v}' for k, v in probes['ladder_rungs'].items())}); this dossier requalifies no surface.",
            "path": F["bind_json"],
            "command": f"uv run pytest tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py; {cmd_build}",
        },
        {
            "clause": "dossier independently verified",
            "status": "OPEN (verifier)",
            "detail": f"Open for this revision: the producer does not verify its own dossier. ECS-S5-32-V verified an earlier revision only ({earlier['revision']}): {earlier['verdict']}.",
            "path": earlier["file"],
            "command": "(verifier)",
        },
        {
            "clause": "dossier reproducible",
            "status": "OPEN (verifier)",
            "detail": f"The producer's --check exits 0. A separate verifier reproduced the earlier revision {earlier['revision'][:12]} only; reproduction of this revision is the open part.",
            "path": f"{BUILDER_REL}",
            "command": cmd_build,
        },
    ]
    for r in table:
        if r["status"] not in STATUSES:
            raise DossierError(f"bad status {r['status']}")
    return {
        "item": "ECS-S5-32-D",
        "specification": SPEC,
        "literal_acceptance": acc,
        "producer_revision": PRODUCER_REVISION,
        "role": "producer; independent verification is the separate item ECS-S5-32-V and is OPEN for this revision",
        "earlier_verification": earlier,
        "inputs": {k: {"path": v, "sha256": sha(v, root)} for k, v in sorted(F.items())},
        "findings": findings,
        "current_state_probes": probes,
        "surfaces": surfaces,
        "replays": replays,
        "acceptance_table": table,
        "campaign_closure_vs_requalification": "Campaign C closure is an accounting of dispositions, classifications, replays and bindings. It requalifies nothing: FULL_REQUAL_REQUIRED surfaces stay un-requalified until their ARCH-FREEZE owner acts, and PT-Q gates are never rerun by this dossier.",
        "does_not_prove": NOT_PROVEN,
    }


# ---------------------------------------------------------------- rendering


def esc(s: object) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render(d: dict) -> str:
    L: list[str] = []
    w = L.append
    w("# ECS-S5-32: Campaign C dossier (producer record)\n")
    w(f"Specification: `{d['specification']}` (ECS-S5-32, contracts C-DSP, C-AUD; evidence V-DSP, V-AUD).")
    w(
        f"Producer revision: `development` @ `{d['producer_revision']}`. Generated by `{BUILDER_REL}` from the committed records of ECS-S5-28..31; `--check` fails on any drift."
    )
    w(f'Literal acceptance: "{d["literal_acceptance"]}"\n')
    w(
        'This is the producer\'s dossier. It is **not** independently verified: the clause "dossier independently verified" is **OPEN** for the separate verifier item ECS-S5-32-V. It changes no product code, specification, register, matrix or qualification status.\n'
    )
    e = d["earlier_verification"]
    w(
        f"Earlier verification: `{e['file']}` covers revision `{e['revision']}`, not this text. Its overall verdict: {e['verdict']}.\n"
    )
    w("## 0. Acceptance table\n")
    w("| Clause | Status | Detail | Path | Reproducing command |")
    w("|---|---|---|---|---|")
    for r in d["acceptance_table"]:
        w(f"| {esc(r['clause'])} | **{r['status']}** | {esc(r['detail'])} | `{r['path']}` | `{esc(r['command'])}` |")
    w("")
    w(f"Campaign closure vs requalification: {d['campaign_closure_vs_requalification']}\n")
    w("## 1. Findings A3-004 and A6-004\n")
    for f in d["findings"]:
        w(f"### {f['finding']}\n")
        w(f"- Disposition record: `{f['record']}` at `{f['record_revision']}` (producer record).")
        w(
            f"- Independent verification: `{f['verification']}`, verdict **{f['independent_verdict']}** at `{f['verified_revision']}`; scope: {f['verdict_scope']} (the verdict confirms the delivered part and the blocker statement; it does not close the finding). Verifier: {f['verifier']}"
        )
        w(f"- Matrix status after the record: `{f['matrix_status_after_record']}`.\n")
        w("| Part | Disposition (quoted) | Kind | Evidence link |")
        w("|---|---|---|---|")
        for p in f["parts"]:
            w(f"| {esc(p['item'])} | {esc(p['disposition'])} | {p['kind']} | {esc(p['evidence_link'])} |")
        b = f["blocker"]
        w(f'\nExact blocker (quoted from the record: "{b["quote"]}"):')
        w(f"- Missing input: {b['missing_input']}")
        w(f"- Owner: {b['owner']}")
        w(f"- Revision: `{b['revision']}`")
        w(f"- Unblocking input: {b['unblocks']}\n")
    n = sum(f["blocker_parts"] == 0 for f in d["findings"])
    w('### 1.1 Is "2/2 findings dispositioned" met?\n')
    w(
        f'**{d["acceptance_table"][0]["status"]} (literal).** {n} of 2 findings have every part dispositioned. The V-AUD of ECS-S5-28 says part 2 of A3-004 "is an EXACT BLOCKER, not a disposition" (its row 14, `CONFIRMED_SCOPED`) and the ECS-S5-29 record says the same of A6-004 part (b); under the specification\'s section 1.8 a blocker is a recorded statement, not a disposition. What exists is 2/2 findings with an evidenced, independently confirmed partial disposition plus a named residue. Whether that residue is acceptable for closing Campaign C is for the verifier and the orchestrator; this dossier does not decide it.\n'
    )
    p = d["current_state_probes"]
    w("### 1.2 Residue summary\n")
    w("| Finding | Delivered parts | Blocker parts | Blocker owner | Revision of the blocker |")
    w("|---|---|---|---|---|")
    for f in d["findings"]:
        w(
            f"| {f['finding']} | {f['delivered_parts']} | {f['blocker_parts']} | {esc(f['blocker']['owner'])} | `{f['blocker']['revision'][:9]}` |"
        )
    w("\n### 1.3 Has later merged work satisfied a blocker? (probe, not a decision)\n")
    w(
        "Probes read three committed files of the tree this dossier was rebuilt on (`sha256` in the JSON): the FRZ acceptance matrix, the SHA ladder and the ENT-AUDIT-X baseline pin.\n"
    )
    w(
        f"- A3-004 waits for a clean integrated revision, an independent replay of {', '.join(FRZ_ROWS)} and Operator promotion. Matrix status now: "
        + "; ".join(f"{k} `{v}`" for k, v in p["frz_rows_status"].items())
        + ". Ladder: "
        + "; ".join(f"{k} `{v}`" for k, v in p["ladder_rungs"].items())
        + "."
    )
    for line in closure_evidence():
        w(line)
    w(
        f"- A6-004: decision D-5 is recorded as OPD-14 (`{OPD}`): first requalify, then promote again. Baseline pin `{p['ent_baseline_check_manifest_digest'][:16]}...` equals the pin the A6-004 record quotes: **{p['pin_unchanged_since_a6_record']}**."
        + (
            " The pin was not promoted again since that record."
            if p["pin_unchanged_since_a6_record"]
            else " The pin was promoted again after that record; whether the requalification OPD-14 requires came first is for the independent verifier, not for this dossier."
        )
    )
    w(a6_closure_line())
    w(
        "- Finding: **this dossier lifts neither blocker; both keep the state their records give them until an independent verdict says otherwise.** Reproduce: `grep -nE 'FRZ-(BND-05|PRD-07|BND-01) ' "
        + P["frz_matrix"]
        + "`, `grep -nE '^\\| (G2|R|FCS|M3) ' "
        + P["ladder"]
        + "`, `grep check_manifest_digest "
        + P["ent_baseline"]
        + "`.\n"
    )
    w("## 2. The 18 surfaces\n")
    s = d["surfaces"]
    w(
        f"Classification: `{F['cls']}` (base `{s['classification_base']}`); owners and blockers: `{F['bind_json']}`. Counts: {s['surface_count']} surfaces, classes {json.dumps(s['class_counts'], sort_keys=True)}, UNKNOWN {s['unknown_count']}, bindings {json.dumps(s['binding_counts'], sort_keys=True)}. EBH-5/6/7 is one surface.\n"
    )
    w("| Surface | Class | Qualified revision | Binding | Owner task(s) or exact blocker |")
    w("|---|---|---|---|---|")
    for r in s["rows"]:
        if r["exact_blocker"] and r["owner_tasks"]:
            who = ", ".join(r["owner_tasks"]) + " ; BLOCKER: " + r["exact_blocker"]["missing_input"][:140]
        elif r["exact_blocker"]:
            who = "BLOCKER: " + r["exact_blocker"]["missing_input"][:140] + f" (owner: {r['exact_blocker']['owner']})"
        elif r["owner_tasks"]:
            who = ", ".join(r["owner_tasks"])
        else:
            who = r["owner_statement"]
        cur = r.get("current_blocker")
        if cur:
            tasks = ", ".join(r["owner_tasks"])
            who = (tasks + " ; " if tasks else "") + "BLOCKER (ECS-S7-04, at M3): " + cur["missing"]
        w(f"| {r['surface']} | {r['class']} | `{r['qualified_revision'][:10]}` | {r['binding']} | {esc(who)} |")
    w(
        "\nEvery blocker has the four fields missing input, owner, revision, unblocking input in the JSON (`surfaces.rows[].exact_blocker`).\n"
    )
    w(
        f"Where `{F['current_blockers']}` holds a surface blocker, the table shows that current text (JSON `surfaces.rows[].current_blocker`, with owner and revision) and `exact_blocker` keeps the ECS-S5-31 record. Every other blocker text is the ECS-S5-31 record, written before M3 was pinned.\n"
    )
    v = s["verdicts"]
    w("### 2.1 Verdicts on the classification\n")
    w(f"- First verdict `{v['first']['file']}`: **{v['first']['result']}**; superseded, not edited.")
    w(
        f"- Second verdict `{v['second']['file']}`: **{v['second']['result']}**. It moved PDC-X, DUP-X and ROADMAP-REPLAY-X to FULL (the first verdict found them too low)."
    )
    w(
        f"- Verdict files present in ECS-S5-30: {', '.join(v['verdict_files_present'])}. No independent verdict covers the R2 corrections (PR 1753): `r2_independently_verified` is {str(v['r2_independently_verified']).lower()}.\n"
    )
    w("| First-verdict finding | State at the second verdict |")
    w("|---|---|")
    for x in v["first_findings_state_at_v2"]:
        w(f"| {esc(x['finding'])} | {esc(x['state_at_v2'])} |")
    w("\n| Second-verdict finding | Severity | State claimed by the producer (R2 or ECS-S5-31-RR) |")
    w("|---|---|---|")
    for x in v["second_findings"]:
        w(f"| {x['id']} | {x['severity']} | {esc(x['claimed_state_after_r2'])} |")
    w("\nThe states in the last table are the producers' claims; none is independently verified.\n")
    r = d["replays"]
    w("## 3. Replays\n")
    w(
        f"{r['targeted_replay_surfaces']} surfaces are TARGETED_REPLAY and {r['full_surfaces']} are FULL_REQUAL_REQUIRED. PT-Q gates rerun by this dossier: {str(r['pt_q_gates_rerun']).lower()}. Ladder when ECS-S5-31 bound the replay owners (`{r['ladder_state_at_binding']['revision']}`): {r['ladder_state_at_binding']['quote']}; the rungs of this tree are in section 1.3.\n"
    )
    w("| Run | Revision | Exit code | Result | Counts | Record |")
    w("|---|---|---|---|---|---|")
    for x in r["runs"]:
        cnt = f"{x['passed']} passed, {x['failed']} failed" + (
            f", {x['collected']} collected" if "collected" in x else ""
        )
        w(f"| {x['id']} | `{x['revision']}` | **{x['exit_code']}** | {x['result']} | {cnt} | `{x['record']}` |")
    w("")
    for x in r["runs"]:
        w(f"- {x['id']}: `{x['command']}`")
    for x in r["runs"]:
        for a in x.get("aborted_attempts", []):
            w(f"- Aborted attempt of {x['id']}: name `{a['name']}`, exit {a['exit']} ({a['cause']}, 0 tests).")
    w("\n### 3.1 Red run and the owners of its causes\n")
    w(f"Red runs: {', '.join(r['red_runs'])}. Failed tests:")
    for t in r["runs"][1]["failed_tests"]:
        w(f"- `{t}`")
    w("")
    w("| Cause | Failed tests (position) | Owners |")
    w("|---|---|---|")
    ft = r["runs"][1]["failed_tests"]
    for c in r["red_causes_and_owners"]:
        pos = ", ".join(str(ft.index(t) + 1) for t in c["failed_tests"])
        w(f"| {esc(c['cause'])} | {pos} | {esc('; '.join(c['owners']))} |")
    w(
        "\nThe cause rows are those of REPLAY_2; failed tests 3 to 5 carry both counter violations, so the position lists overlap. Counters at the replay: "
        + ", ".join(f"{k} {v}" for k, v in r["counters_at_replay_2"].items())
        + ".\n"
    )
    w(
        "Carried blockers (state per `REQUALIFICATION_BINDINGS.json`): "
        + "; ".join(f"{k} {v['state']}" for k, v in r["carried_blockers"].items())
        + ".\n"
    )
    w("## 4. What the dossier does not prove\n")
    for i, t in enumerate(d["does_not_prove"], 1):
        w(f"{i}. {t}")
    w("\n## 5. Inputs (sha256 in the JSON)\n")
    for k, v in d["inputs"].items():
        w(f"- `{v['path']}`")
    w("\n## 6. Observations on the inputs (reported, not fixed)\n")
    w(
        '- `REQUALIFICATION_BINDINGS.md/.json` still say "part 1" and "part 2" although ECS-S5-31 has no parts (second verdict, remark V2-5, wording only: the classification record applied it to its own text only). This dossier calls the bindings test "bindings test (S5-31)"; no class or clause depends on the wording.'
    )
    w(
        '- The ECS-S5-31 TOOL-LIFE-X note says the classification text "review NOT ACCEPTED (D-1)" is stale (the re-review is ACCEPTED at `f3ae49ef4`). The class stays FULL_REQUAL_REQUIRED; the stale text is in ECS-S5-30 and is not corrected here. No clause effect.'
    )
    w(
        "- `SURFACE_JUDGEMENTS.json` carries blocker B1 as `OPEN` (state at the classification base); `REQUALIFICATION_BINDINGS.json` carries it later as `PATH_SETTLED_PART_1_OVERTAKEN_RED_AT_HEAD`. The later state is the one used here."
    )
    w(
        "- REPLAY_2 states that the bindings test was not run before its edits, so its state at `3b6cfd043` is unknown; it is green after them."
    )
    w(
        "- REPLAY_1 notes that two assertions of a DUP-X gate file were re-pointed after the qualified revision (assessed there as re-pointed, not strengthened); the gate was not changed."
    )
    w(
        "- The ECS-S5-28 V-AUD corrects two wordings of the A3-004 record (rows 2 and 11, `CONFIRMED_SCOPED`); the record was not edited.\n"
    )
    return "\n".join(L) + "\n"


def build(root: Path = ROOT) -> tuple[str, str]:
    d = assemble(root)
    return json.dumps(d, indent=2, sort_keys=True, ensure_ascii=False) + "\n", render(d)


def main(argv: list[str]) -> int:
    try:
        js, md = build()
    except DossierError as e:
        print(f"DOSSIER ERROR: {e}", file=sys.stderr)
        return 2
    if "--check" in argv:
        bad = []
        for p, text in ((OUT_JSON, js), (OUT_MD, md)):
            if not p.is_file() or p.read_bytes().decode("utf-8") != text:
                bad.append(p.name)
        if bad:
            print(f"DRIFT: {', '.join(bad)} differ from the inputs; rebuild", file=sys.stderr)
            return 1
        print("campaign C dossier: no drift")
        return 0
    OUT_JSON.write_bytes(js.encode("utf-8"))
    OUT_MD.write_bytes(md.encode("utf-8"))
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
