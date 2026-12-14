# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501
"""AFS-W2-03-P28: build the second Operator package rows (read-only on the register).

Reads ``register.jsonl`` and the P23 settlement table, assigns every open row (INGESTED or TRIAGED) a route R1-R7,
resolves the cited evidence against the working tree, and writes one JSON line per row plus the cards.
It changes no register row. Every proposed value carries its basis; where the evidence does not decide a value
the value is the string ``UNDECIDED`` with the reason.

Usage: ``python build_eder_second_operator_package_p28.py [--check]`` (run from the repository root).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[6]
QUAL = ROOT / "docs/project/maintainers/qualification"
TRIAGE = QUAL / "arch_freeze_program/eder_triage"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
TABLE = TRIAGE / "EDER_SETTLEMENT_TABLE_AFS_W2_03_P23.jsonl"
CREC = TRIAGE / "EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_C.md"
OUT = TRIAGE / "EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl"
PRIOR = (
    "EDER_EXAMINATION_AFS_W2_03_P8.md", "EDER_EXAMINATION_AFS_W2_03_P11.md",
    "EDER_NON_AUTHOR_READ_AFS_W2_03_P9.md", "EDER_NON_AUTHOR_READ_AFS_W2_03_P19.md",
    "EDER_PRE_G2_CODE_CHECK_AFS_W2_03_P25.md", "EDER_DECISION_RECORD_AFS_W2_03_P5.md",
)  # fmt: skip

RM = "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
Q = "docs/project/maintainers/qualification"
ALIAS = {
    "RM": RM,
    "SPEC": "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md",
    "MX": f"{Q}/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md",
    "VBN": f"{Q}/ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md",
    "ANCHOR": f"{Q}/PROD_Q_R1_R7_Q_LEGACY_HISTORY_TRUST_ANCHOR_GATE_QUALIFICATION_EVIDENCE.md",
    "IMPL": f"{Q}/PROD_Q_R1_R7_Q_IMPL_01_R2_FINAL_DURABILITY_AND_QUALIFICATION.md",
    "PKGD": f"{Q}/PROD_Q_R1_R7_Q_C_PACKAGE_D_INDEPENDENT_ACCEPTANCE_READINESS.md",
    "HTTPT": "tests/qualification/prod_q/test_prod_q_r1_strict_http_invocation_identity_qualification.py",
    "CHK": f"{Q}/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
    "W204": f"{Q}/ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md",
    "ADD": f"{Q}/historical_certification_campaign/HISTORICAL_CERTIFICATION_CAMPAIGN_ADDENDUM_2026-11-08.md",
    "W4REC": f"{Q}/enterprise_campaign/ECS-S3-09/W4_ACCOUNTING_RECORD.md",
    "KRR": f"{Q}/arch_freeze_program/KNOWN_RED_REGISTER.md",
    "W208": f"{Q}/AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md",
}
BASES = {"R": "", "Q": Q, "EC": f"{Q}/enterprise_campaign", "PRE": f"{Q}/pre_ent_enterprise_certification",
         "AFP": f"{Q}/arch_freeze_program", "ARCH": "docs/project/architecture",
         "OD": f"{Q}/platform_domain_completeness/operator_decisions", "PDC": f"{Q}/platform_domain_completeness"}  # fmt: skip

# Rows kept out of every group card (Operator order of AFS-W2-03-P28), plus D-0742 (live defect named in P27).
KEPT_OUT = {
    "EDER-D-0740": "live defect D-0742: the STATE-X suite does not collect (P27 LEFT_OUT)",
    "EDER-D-0364": "impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03)",
    "EDER-D-0371": "impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03)",
    "EDER-F-0116": "Q4 security decision: code guard on the dynamic loader, not an exception (P27)",
    "EDER-D-0646": "severity HIGH, impact UNKNOWN: five unknown_role tenant surfaces",
    "EDER-D-0742": "live defect: the STATE-X suite does not collect (P27 LEFT_OUT)",
}

# ---- routes for open rows outside the P23 table (agent proposal from disposition, track and title) --------------
OUT_ROUTE: dict[str, tuple[str, str, str]] = {}


def _o(route: str, group: str, why: str, ids: str) -> None:
    for i in ids.split():
        OUT_ROUTE[f"EDER-{i}"] = (route, group, why)


_o("R5:code", "O-CODE-FIX", "FIX_PENDING_AFTER_PDC, track CODE_FIX; state at head not re-verified (P9/P5 note cited)",
   "F-0111 F-0112 F-0113 F-0114 F-0115 F-0118 F-0126 F-0127 F-0128 F-0141 F-0144 F-0145 F-0157 F-0178 F-0179")  # fmt: skip
_o("R5:code", "O-CODE-FIX", "track CODE_FIX; a code or tooling change is the finishing step", "D-0082 D-0135")
_o("R5:later run", "O-LATER-RUN", "track VERIFY_TEST: a recorded run or test is the finishing step",
   "F-0020 F-0136 F-0140 F-0188 F-0207 F-0210 D-0038 D-0073 D-0165 D-0736 D-0742 D-0740")  # fmt: skip
_o("R5:later run", "O-PRODQ-LIVE", "live-scoped deferral owned by PROD-Q: finished by the PROD-Q live run",
   "D-0047 D-0048 D-0049 D-0057 D-0059")  # fmt: skip
_o("R5:docs/records", "O-DOCS", "track DOC_PATCH or requalification record: finished by a document or record",
   "F-0228 D-0042 D-0111 D-0162 D-0164 D-0477 D-0481 D-0486 D-0488 D-0491 D-0492 D-0494 D-0496 D-0499 D-0500 D-0501 D-0659 D-0769")  # fmt: skip
_o("R5:docs/records", "O-DOCS", "git ls-files lists one tracked file under platform_proofs/test_*; remove it from the index or record why",
   "D-0040")  # fmt: skip
_o("R1", "O-R1", "evidence submitted by P5; closable by a non-implementer reviewer, audit need no", "D-0085")
_o("R3", "O-R3", "same subject as the survivor", "F-0006 F-0230")
_o("R6", "O-DECISION", "track DECISION: an Operator or ARCH-FREEZE-owner ruling is the finishing step",
   "F-0005 F-0019 F-0024 F-0026 F-0034 F-0052 F-0063 F-0066 F-0071 F-0079 F-0087 F-0090 F-0102 F-0105 F-0117 F-0122 F-0125 "
   "F-0129 F-0133 F-0149 F-0152 F-0162 F-0163 F-0165 F-0175 F-0184 F-0187 F-0189 F-0193 F-0194 F-0196 F-0197 F-0198 "
   "F-0202 F-0204 F-0206 F-0208 F-0212 F-0215 F-0219 F-0233 F-0237 F-0238 D-0016 D-0021 D-0041 D-0046 D-0051 D-0065 "
   "D-0076 D-0078 D-0079 D-0083 D-0105 D-0157 D-0163 D-0166 D-0167 D-0168 D-0169 D-0170 D-0172 D-0173 D-0660")  # fmt: skip
_o("R6", "O-ACCEPT", "accepted as stated or accepted limitation: only the Operator can accept it",
   "F-0015 F-0043 F-0169 D-0062 D-0063 D-0064 D-0535 D-0562 D-0658 D-0672 D-0751 D-0757")  # fmt: skip
OUT_SURVIVOR = {"EDER-F-0006": "EDER-N-0004", "EDER-F-0230": "EDER-F-0117"}

# ---- verdicts of the seven R7 rows (read at the head SHA of this change) -----------------------------------------
R7: dict[str, tuple[str, str, str, str]] = {
    "EDER-F-0139": (
        "R2",
        "FIXED-EVIDENCE-READY",
        "wiring now fails closed: memory_wiring.py:358-361 raises ORG_STORE_UNSUPPORTED_BACKEND on the MongoDB branch under strict posture; "
        "validate_organization_and_session_admission (memory_provider_admission.py:750) is called at memory_wiring.py:515 and :565; "
        "MEMORY_ARCHITECTURE.md:535 names the supported org-store backend; tests/unit/applications/test_fc2_memory_org_session_admission.py "
        "7 passed (EDER_P28_GATE_RUNS.txt). Missing: the independent audit the row requires (audit need yes).",
        "docs/project/architecture/MEMORY_ARCHITECTURE.md:535",
    ),  # fmt: skip
    "EDER-N-0003": (
        "R5:code",
        "OPEN-TASK",
        "wiring_posture.py exists (intergrax/applications/_shared/wiring_posture.py) but AFS_W3_21_QUALITY_GATE_CLOSURE.md:266 (R-051-3) "
        "records A4-007 as not closed by design; the threading callers are product follow-up under AFS-W3-12.",
        f"{Q}/AFS_W3_21_QUALITY_GATE_CLOSURE.md:266",
    ),  # fmt: skip
    "EDER-N-0004": (
        "R5:code",
        "OPEN-TASK",
        "no ECAP executable exists at the head SHA (find over the tree: only documents named *ecap*); owner task AFS-W3G-06 "
        "(ARCH_FREEZE_DELIVERY_SPECIFICATION.md:684).",
        "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md:684",
    ),  # fmt: skip
}
_SKIP = (
    "The row's counts reproduce from A7/skips.json and skip_hits.jsonl at head ({n}). The 'extended EBH-7 / QUAL-X skip register' "
    "does not exist: tests/qualification/ebh_7/_ebh7_skip_disposition_register.py holds 9 records (4 EBH-7 sites); "
    "DW2_A7-037_SKIP_COMPARISON.md lists 162 real sites outside it and no owner; FOLLOWUP_N1_RECORD.md:38 leaves the extension to the orchestrator."
)
for _id, _n in (("0040", "284 no_ci, 13 high-surface"), ("0041", "69 importorskip, 17 high-surface"),
                ("0042", "330 conditional, 150 high-surface"), ("0043", "8 unconditional, 1 high-surface")):  # fmt: skip
    R7[f"EDER-X-{_id}"] = ("R5:docs/records", "OPEN-TASK", _SKIP.format(n=_n),
        f"{Q}/enterprise_quality_oversight/campaign_a/A7/skips.json")  # fmt: skip

# ---- severity proposals for the 36 UNRATED rows (rubric: one row at a time, evidence opened) -------------------
SEV: dict[str, tuple[str, str]] = {}


def _s(sev: str, why: str, ids: str) -> None:
    for i in ids.split():
        SEV[f"EDER-{i}"] = (sev, why)


_s("MEDIUM", "same live-qualification family as D-0062/D-0063/D-0064 (FRZ-PRD/REG live deferred to PROD-Q, rated MEDIUM)",
   "D-0047 D-0048 D-0049 D-0057 D-0059 D-0178 D-0179")  # fmt: skip
_s(
    "MEDIUM",
    "same live Redis behavioral-matrix debt as F-0019 (rated MEDIUM); static gates pass, live run missing",
    "D-0185 D-0190 D-0191 D-0192",
)
_s(
    "LOW",
    "resolved by a recorded run (test_npsc4_2 27 passed at this head, EDER_P28_GATE_RUNS.txt); only the closing review is missing",
    "D-0206",
)
_s(
    "LOW",
    "document defect (closed ledger row without SHA), corrected in the roadmap; evidence completeness only",
    "D-0236",
)
_s("LOW", "template placeholder row ('Fill on closure'); evidence completeness only", "D-0459")
_s(
    "LOW",
    "optional decision about a separate auditor session; evidence completeness only; sibling D-0078 rated LOW",
    "D-0079",
)
_NOEV = "no rating: the rubric needs the cited evidence opened and this row's evidence was not read in this package"
for _i, _why in (
    ("D-0046", "possible HIGH: Decision-03 trust anchor, multi-instance first-writer PIS; Operator list"),
    ("D-0051", "possible HIGH: Decision-03 multi-instance first-writer PIS; Operator list"),
    ("D-0204", "the row says only 'DS-6 undecided'; the cited decision file does not state what DS-6 asked, so no consequence can be rated"),
    ("D-0296", "possible HIGH (duplicate POST not deduplicated on the HTTP path); siblings D-0327/D-0270 rated MEDIUM; Operator list"),
    ("D-0325", "composite of D-0327, D-0296, D-0270, D-0362: the strictest member decides and D-0296 is undecided"),
    ("D-0364", "possible HIGH (no production history-continuity wiring); blocked on the unowned D03 ruling; Operator list"),
    ("D-0371", "possible HIGH (no history-continuity predicate on the shipped provider-invocation path); Operator list"),
    ("D-0395", "possible HIGH (anchor trust domain, global PIS, cross-store continuity unproven); siblings D-0339..D-0341 rated LOW; Operator list"),
    ("D-0518", "evidence is an untracked workspace file (ws:A2/cert_rows.jsonl) that cannot be opened; rubric: leave UNRATED"),
    ("D-0177", "state of three gap-register BLOCKERs at head not re-verified; two reported closed, one open"),
    ("D-0182", _NOEV), ("D-0274", _NOEV), ("D-0275", _NOEV), ("D-0282", _NOEV), ("D-0287", _NOEV),
    ("D-0393", _NOEV), ("D-0428", _NOEV), ("D-0447", _NOEV),
):  # fmt: skip
    SEV[f"EDER-{_i}"] = ("UNDECIDED", _why)
for _i in ("D-0278", "D-0289", "D-0366"):
    SEV[f"EDER-{_i}"] = (
        "n/a",
        "row leaves by supersession (R3); if the supersession is refused, rate it with its survivor",
    )

_OWNER_GAP = ("OPEN-UNOWNED", "no owner")


def jl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def file_index() -> dict[str, list[str]]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    idx: dict[str, list[str]] = defaultdict(list)
    for p in out.splitlines():
        idx[p.rsplit("/", 1)[-1]].append(p)
    return idx


_LINES: dict[str, list[str]] = {}


def lines_of(rel: str) -> list[str] | None:
    p = ROOT / rel
    if not p.is_file():
        return None
    if rel not in _LINES:
        _LINES[rel] = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return _LINES[rel]


def check_ref(rel: str, line: int | None) -> dict[str, Any]:
    got = lines_of(rel)
    if got is None:
        return {"path": rel, "line": line, "resolves": False, "why": "file not found at head"}
    if line is not None and not 1 <= line <= len(got):
        return {"path": rel, "line": line, "resolves": False, "why": f"line beyond end ({len(got)} lines)"}
    snippet = got[line - 1].strip()[:160] if line is not None else None
    return {"path": rel, "line": line, "resolves": True, "text": snippet}


_PATH_RE = re.compile(r"(?<![\w.])((?:[A-Z]{1,5})\\[\w\\./\-]+?\.\w{1,5})(?::(\d+))?")
_ALIAS_RE = re.compile(r"\b(RM|SPEC|MX|VBN|ANCHOR|IMPL|PKGD|HTTPT|CHK|W204|ADD|W4REC|KRR|W208):(\d+)")


_BARE_RE = re.compile(r"(?<![\w\\/.])((?:[\w\-]+[\\/])*[\w\-]+\.(?:md|py|jsonl|json|txt|yaml|yml))(?::(\d+))?")


_STRIP = ("Q/", "EC/", "ARCH/", "CAP/", "R/")


def resolve_loose(rel: str, line: int | None, idx: dict[str, list[str]]) -> dict[str, Any]:
    """Try the path as written, under the qualification dirs, then by unique file name or unique suffix."""
    rel = rel.replace("\\", "/")
    cands = [rel]
    for pre in _STRIP:
        if rel.startswith(pre):
            r2 = rel[len(pre) :]
            cands += [r2, f"{Q}/{r2}", f"{Q}/enterprise_campaign/{r2}", f"docs/project/architecture/{r2}"]
    cands += [f"{Q}/{rel}", f"{Q}/enterprise_campaign/{rel}", f"docs/project/architecture/{rel}"]
    for c in cands:
        ref = check_ref(c, line)
        if ref["resolves"]:
            return ref
    hits = idx.get(rel.rsplit("/", 1)[-1], [])
    tail = rel.split("/", 1)[-1]
    suf = [h for h in hits if h.endswith("/" + tail) or h == tail]
    pick = suf if len(suf) == 1 else (hits if len(hits) == 1 else [])
    if pick:
        ref = check_ref(pick[0], line)
        ref["note"] = "found by file name"
        return ref
    return check_ref(rel, line)


def refs_of(text: str, idx: dict[str, list[str]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for m in _ALIAS_RE.finditer(text):
        found.append(check_ref(ALIAS[m.group(1)], int(m.group(2))))
    for m in _PATH_RE.finditer(text):
        head, _, rest = m.group(1).partition("\\")
        if head not in BASES:
            continue
        base = BASES[head]
        rel = rest.replace("\\", "/")
        found.append(resolve_loose(f"{base}/{rel}" if base else rel, int(m.group(2)) if m.group(2) else None, idx))
    for m in _BARE_RE.finditer(text):
        rel = m.group(1).replace("\\", "/")
        if any(x["path"].endswith(rel) for x in found):
            continue
        found.append(resolve_loose(rel, int(m.group(2)) if m.group(2) else None, idx))
    seen: set[tuple[Any, ...]] = set()
    uniq = []
    for r in found:
        key = (r["path"], r["line"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def register_refs(row: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for s in row.get("source_evidence", []):
        m = re.match(r"^(?P<p>[^@]+)@(?P<sha>[0-9a-f]{40})(?::(?P<l>\d+))?", s)
        if not m or s.startswith("ws:"):
            out.append({"path": s, "line": None, "resolves": False, "why": "untracked workspace reference (ws:)"})
            continue
        ref = check_ref(m.group("p"), int(m.group("l")) if m.group("l") else None)
        ref["cited_sha"] = m.group("sha")
        out.append(ref)
    return out


def parse_audit_lists() -> tuple[set[str], set[str]]:
    """Doc-defect ids (C decision D2) and run-based ids (D2b)."""
    d2: set[str] = set()
    d2b: set[str] = set()
    for line in CREC.read_text(encoding="utf-8").splitlines():
        if line.startswith("| D2 |"):
            d2 = set(re.findall(r"EDER-[DFNX]-\d{4}", line))
        if line.startswith("| D2b |"):
            d2b = set(re.findall(r"EDER-[DFNX]-\d{4}", line))
    return d2, d2b


def prior_reads() -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for name in PRIOR:
        p = TRIAGE / name
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        for rid in set(re.findall(r"EDER-[DFNX]-\d{4}", text)):
            out[rid].append(name)
    return out


def blockers_of(row: dict[str, Any], gate: Any, templates: frozenset[str]) -> list[str]:
    return list(gate.triage_blockers(row, templates))


def split_route(route: str) -> tuple[str, str]:
    r, _, scope = route.partition(":")
    return r, scope


def propose(r: dict[str, Any], reg: dict[str, Any]) -> dict[str, Any]:
    b = set(r["blockers_now"])
    rid, route = r["reg_id"], r["route"]
    ev_ok = bool(r["evidence_refs"]) and all(x["resolves"] for x in r["evidence_refs"])
    surv_ok = bool(r["survivors"]) and all(v != "MISSING" for v in r["survivors"].values()) and not r["survivor_chain"]
    p: dict[str, Any] = {}
    if "IMPACT_UNKNOWN" in b:
        if route == "R3" and surv_ok:
            p["impact"] = (
                "NONE",
                "debt is carried by the survivor "
                + ", ".join(r["survivors"])
                + "; this row adds none (needs the supersession accepted)",
            )
        elif route == "R4" and ev_ok:
            p["impact"] = ("NONE", "not a debt per the cited evidence, which resolves at head")
        elif route in ("R1", "R2") and ev_ok and r["route_source"].startswith("P23 table (FIXED"):
            p["impact"] = (
                "NONE",
                "fixed per the cited evidence (conditional: holds only if the closing reviewer confirms it)",
            )
        elif r["dossier"] and r["dossier"] == r["finding_level"] and r["dossier"] != "UNKNOWN":
            p["impact"] = (r["dossier"], "dossier and finding level agree")
        else:
            p["impact"] = (
                "UNDECIDED",
                "no source gives an impact class; owner, ARCH-FREEZE owner and Operator rule it (register README 6)",
            )
    if "CLOSURE_CONDITION_TEMPLATE" in b:
        txt = {
            "R3": "Closed as superseded by {s}: the survivor's closure condition covers this row's subject and the survivor's state is recorded.",
            "R4": "A reviewer who is not the implementer confirms at an exact SHA that the cited evidence shows the item is not a debt.",
            "R1": "A reviewer who is not the implementer confirms the cited fix evidence at an exact SHA.",
            "R2": "A reviewer who is not the implementer confirms the cited fix evidence at an exact SHA; the independent audit runs at wave head if the audit need is yes.",
            "R5": "The owner task {o} delivers the finishing step ({sc}); the delivery is cited by SHA and read by a non-implementer.",
            "R6": "A tracked, SHA-pinned Operator decision records the outcome (accept, defer or fix).",
        }[route]
        if route == "R5" and not r["owner_task"]:
            p["closure"] = ("UNDECIDED", "no owner task named; owner gap")
        elif route in ("R3", "R4", "R1", "R2") and not ev_ok and not (route == "R3" and surv_ok):
            p["closure"] = ("UNDECIDED", "cited evidence does not resolve at head")
        else:
            p["closure"] = (
                txt.format(s=", ".join(r["survivors"]), o=r["owner_task"], sc=r["scope"] or "to be named"),
                "route text; owner may edit",
            )
    if "AUDIT_NEED_UNDECIDED" in b:
        if route in ("R3", "R4"):
            p["audit"] = ("no", "duplicate or not-a-debt rows need no audit (C record D6)")
        elif route in ("R1", "R2"):
            if r["_d2b"]:
                p["audit"] = ("yes", "closing evidence is a run the implementer cannot self-certify (C record D2b)")
            elif r["_d2"]:
                p["audit"] = ("no", "document defect (C record D2)")
            elif ev_ok and all(x["path"].endswith((".md", ".jsonl", ".txt")) for x in r["evidence_refs"]):
                p["audit"] = ("no", "closing evidence is a document only (C record D2 pattern)")
            elif ev_ok:
                p["audit"] = ("yes", "closing evidence is code or a run (C record D2b pattern)")
            else:
                p["audit"] = ("UNDECIDED", "evidence does not resolve")
        else:
            p["audit"] = ("UNDECIDED", "decided when the owner task delivers (C record D6)")
    if "SEVERITY_UNRATED" in b:
        v = SEV.get(rid, ("UNDECIDED", "no rating basis read"))
        p["severity"] = v
    if "OWNER_NOT_CONFIRMED" in b:
        p["owner"] = ("UNDECIDED", "owner is assigned by the ARCH-FREEZE owner; no agent proposal")
    if "TRACK_UNCLASSIFIED" in b:
        p["track"] = ("UNDECIDED", "track is set by the owner")
    return p


def finish(rows: list[dict[str, Any]], reg: dict[str, Any]) -> int:
    for r in rows:
        r["proposal"] = propose(r, reg)
        r.pop("_d2"), r.pop("_d2b")
        sev = r["severity"]
        why = []
        if rid_kept := KEPT_OUT.get(r["reg_id"]):
            why.append("kept out: " + rid_kept)
        if sev in ("HIGH", "BLOCKER") or (r["proposal"].get("severity", ("", ""))[1].startswith("possible HIGH")):
            why.append("severity HIGH (or possibly HIGH): Operator list")
        if r["impact"] == "BLOCKS":
            why.append("BLOCKS is set by the ARCH-FREEZE owner and Operator")
        r["excluded_from_group_cards"] = why
        r["impact_unknown_unresolved"] = (
            r["impact"] == "UNKNOWN" and r["proposal"].get("impact", ("",))[0] == "UNDECIDED"
        )
        r["undecided"] = sorted(k for k, v in r["proposal"].items() if v[0] == "UNDECIDED")
    cards = build_cards(rows)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for c in cards:
            f.write(json.dumps({"kind": "card", **c}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_md(rows, cards)
    print(len(rows), Counter(r["route"] for r in rows), {c["card"]: len(c["rows"]) for c in cards})
    return 0


def sid(x: str) -> str:
    return x.replace("EDER-", "")


def build_cards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def ok(r: dict[str, Any]) -> bool:
        return not r["excluded_from_group_cards"]

    def card(key, title, ask, yes, no, rec, sel, unk_excl=False):  # type: ignore[no-untyped-def]
        def ok2(r: dict[str, Any]) -> bool:
            return ok(r) and not (unk_excl and r["impact"] == "UNKNOWN")

        def why(r: dict[str, Any]) -> list[str]:
            return r["excluded_from_group_cards"] or [
                "impact UNKNOWN: accepting or deciding needs a known impact class"
            ]

        inc = [r["reg_id"] for r in rows if sel(r) and ok2(r)]
        exc = {r["reg_id"]: why(r) for r in rows if sel(r) and not ok2(r)}
        unk = [r["reg_id"] for r in rows if sel(r) and ok2(r) and r["impact_unknown_unresolved"]]
        return {"card": key, "title": title, "ask": ask, "if_yes": yes, "if_no": no, "recommendation": rec,
                "rows": inc, "excluded": exc, "impact_unknown_listed_not_decided": unk}  # fmt: skip

    cs = [
        card(
            "C1",
            "Supersessions (R3)",
            "Declare each listed row superseded by the named survivor.",
            "Each row becomes SUPERSEDED (an Operator-set state) and leaves the open count; its debt stays on the survivor.",
            "The rows stay open as duplicates and each needs its own closure.",
            "Yes where the survivor is open and covers the same subject; the survivor of a row is in the row record.",
            lambda r: r["route"] == "R3" and not r["survivor_chain"] and r["state"] in ("INGESTED", "TRIAGED"),
        ),
        card(
            "C2",
            "Not a debt (R4)",
            "Declare each listed row not a debt on the cited evidence.",
            "Each row becomes WITHDRAWN (an Operator-set state); the evidence is the record.",
            "The rows stay open and each needs a non-implementer review to close.",
            "Yes for rows whose evidence resolves at head; rows with unresolved evidence are listed as excluded.",
            lambda r: (
                r["route"] == "R4" and bool(r["evidence_refs"]) and all(x["resolves"] for x in r["evidence_refs"])
            ),
        ),
        card(
            "C3",
            "Accept as stated or limitation record (R6, accept groups)",
            "Accept each listed row as a stated limitation (EXCEPTION_ACCEPTED) with a tracked record.",
            "Each row becomes EXCEPTION_ACCEPTED; the risk is the Operator's.",
            "The rows stay open and the underlying work must be done.",
            "Operator's judgement; the agent does not recommend risk acceptance beyond rows whose own text says the limitation is declared.",
            lambda r: (
                r["route"] == "R6" and r["group"] in ("O-ACCEPT",) or (r["route"] == "R6" and "ACC" in r["group"])
            ),
            True,
        ),
        card(
            "C4",
            "Decisions needed (R6, decision groups)",
            "Record the missing Operator or ARCH-FREEZE-owner decision for each listed row.",
            "Rows get a tracked decision and can move to closing review or planned work.",
            "Rows stay open and block nothing new, but cannot progress.",
            "Decide per group; see the row group names.",
            lambda r: r["route"] == "R6" and not (r["group"] == "O-ACCEPT" or "ACC" in r["group"]),
            True,
        ),
        card(
            "C5",
            "Triage values (INGESTED rows)",
            "Confirm the proposed impact, closure condition and audit need for each listed row so it can reach TRIAGED.",
            "The owner enters the values; the gate then moves the row to TRIAGED.",
            "Rows stay INGESTED.",
            "Yes where every blocker has a proposal; values marked UNDECIDED are not asked here.",
            lambda r: (
                r["state"] == "INGESTED" and r["proposal"] and not r["undecided"] and r["route"] not in ("R3", "R4")
            ),
        ),
        card(
            "C6",
            "Severity ratings (UNRATED rows)",
            "Confirm the proposed severity for each listed row (LOW, MEDIUM, INFO only).",
            "The owner records OWNER_RATED in the severity log.",
            "Rows stay UNRATED and cannot reach TRIAGED.",
            "Yes; each proposal states its basis. HIGH-leaning rows are excluded and listed separately.",
            lambda r: r["proposal"].get("severity", ("UNDECIDED",))[0] in ("LOW", "MEDIUM", "INFO"),
        ),
        card(
            "C7",
            "Owner gaps",
            "Name an owning task for each listed real-work row (R5) that has none.",
            "The row has a finishing owner and its closure condition can be written.",
            "The row stays open with nobody to finish it.",
            "Yes; the owner task is the spec task that already covers the subject, chosen by the ARCH-FREEZE owner.",
            lambda r: (
                r["route"] == "R5"
                and (not r["owner_task"] or "UNOWNED" in r["route_source"] or "no owner" in r["route_source"].lower())
            ),
        ),
    ]
    return cs


FIXED_TEXT = """
## Verdicts of the seven R7 rows (evidence at head 6b809e96b665755d41cde9b56f6310026505fd34)

- F-0139: route R2. Wiring fails closed (memory_wiring.py:358-361, admission at :515 and :565), docs name the supported backend (MEMORY_ARCHITECTURE.md:535), test_fc2_memory_org_session_admission.py 7 passed. Missing: the independent audit the row requires. Not closed.
- N-0003: route R5 code, owner AFS-W3-12. wiring_posture.py exists, but AFS_W3_21_QUALITY_GATE_CLOSURE.md:266 records A4-007 as not closed by design.
- N-0004: route R5 code, owner AFS-W3G-06. No ECAP executable exists at head. F-0006 is the likely duplicate (R3 to N-0004).
- X-0040..X-0043: route R5 docs/records. The row counts reproduce exactly from A7/skip_hits.jsonl (284, 69, 330, 8). The extended skip register with owners does not exist (the EBH-7 register holds 9 records).

## What is missing for the three P19 rows (not closed here)

- D-0659: test_d7_fencing_two_process.py re-run at head: 2 passed. Missing: the gap register line (PDC_GAP_REGISTER.md:132) names the test but shows no result. The owner records it there, or decides the audit report row (PASS_SCOPED) meets the clause. Route R5 docs/records.
- D-0660: tests re-run at head pass (xd05 2 passed, rw_recovery 3 passed; the P19 red is gone). Missing: the tracked Operator decision on commissioning, or an exception record. Route R6.
- D-0769: the NPSC gate test passes at head (27 and 4 passed, EDER_P28_GATE_RUNS.txt). Missing: the closure text in the roadmap still says the allowlist FAIL is retained and cites no run; it needs updating to cite this log, then a non-author review. Route R5 docs.

## Side fact: second citation of a non-ancestor SHA

The one row outside the P27 set citing 650673b6e45c884a20a69bcd704016eb8355f5c9 is EDER-D-0085 (field current_head_evidence, "Guard file alone: 12 passed"). That commit exists only on the P9 branch. The correct citation is 70cac819765beb60c9c217756347e936471118ec (PR 1804 merge, an ancestor of development): both files of the guard are byte-identical there and at head. The guard file was re-run at head: 12 passed (EDER_P28_GATE_RUNS.txt). The row text is not edited here.

## Register state

No register row was changed. Counts before and after: INGESTED 502, TRIAGED 337, EXCEPTION_ACCEPTED 156, CLOSED 78 (open 839). ec_register_triage.py --check passes.
"""


def write_md(rows: list[dict[str, Any]], cards: list[dict[str, Any]]) -> None:
    by = Counter(r["route"] for r in rows)
    L = [
        "# EDER second Operator package (AFS-W2-03-P28)",
        "",
        "Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W2-03).",
        "",
        "Status: PROPOSAL. Nothing here accepts risk, closes a row or changes a register value. Every row is listed in the "
        "jsonl next to this file with its route, evidence references (each marked resolves true or false at head) and proposals. "
        "Where evidence does not decide a value the value is UNDECIDED with the reason.",
        "",
        f"Open rows covered: {len(rows)} (INGESTED {sum(r['state'] == 'INGESTED' for r in rows)}, TRIAGED {sum(r['state'] == 'TRIAGED' for r in rows)}).",
        "Routes: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())) + ".",
        "",
    ]
    for c in cards:
        L += [
            f"## {c['card']}: {c['title']} ({len(c['rows'])} rows)",
            "",
            f"Ask: {c['ask']}",
            f"If yes: {c['if_yes']}",
            f"If no: {c['if_no']}",
            f"Recommendation: {c['recommendation']}",
            "",
            "Rows: " + (", ".join(sid(x) for x in c["rows"]) or "none"),
            "",
        ]
        if c["impact_unknown_listed_not_decided"]:
            L += [
                f"Rows on this card whose impact stays UNDECIDED: {len(c['impact_unknown_listed_not_decided'])} (listed in the jsonl; no impact is asked here).",
                "",
            ]
        if c["excluded"]:
            L += [
                f"Excluded from this card ({len(c['excluded'])}): "
                + "; ".join(f"{sid(k)} ({v[0][:70]})" for k, v in c["excluded"].items()),
                "",
            ]
    L += ["## Rows kept out of every group card", ""]
    ro = {r["reg_id"]: r for r in rows}
    for k, v in KEPT_OUT.items():
        r = ro.get(k)
        L.append(
            f"- {sid(k)}: state {r['state'] if r else 'n/a'}, severity {r['severity'] if r else 'n/a'}, impact {r['impact'] if r else 'n/a'}; {v}."
        )
    L += ["", "## Open rows by route", ""]
    for rt in sorted(by):
        L.append(f"- {rt}: {by[rt]}")
    L += ["", "## R5 rows by what finishes them", ""]
    fin: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["route"] == "R5":
            sc = r["scope"] or ""
            k = (
                "code or tests"
                if sc.startswith(("code", "tests"))
                else ("later run" if "later run" in sc else "docs/records now")
            )
            fin[k].append(f"{sid(r['reg_id'])}:{(r['owner_task'] or 'no owner task')[:24]}")
    for k, v in fin.items():
        L += [f"### {k} ({len(v)})", "", ", ".join(v), ""]
    L += FIXED_TEXT.splitlines()
    undec = [r for r in rows if r["undecided"]]
    L += [
        "## Rows with an UNDECIDED proposal",
        "",
        f"{len(undec)} rows; the reason is in each row record under `proposal`.",
        "",
    ]
    (OUT.with_suffix(".md")).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from scripts.qualification import ec_register_triage as gate

    reg_rows = jl(REGISTER)
    reg = {r["reg_id"]: r for r in reg_rows}
    templates = gate.template_texts(reg_rows)
    table = {t["reg_id"]: t for t in jl(TABLE)}
    idx = file_index()
    d2, d2b = parse_audit_lists()
    reads = prior_reads()
    is_open = {k for k, r in reg.items() if r["lifecycle_state"] in ("INGESTED", "TRIAGED")}
    out_rows: list[dict[str, Any]] = []

    for rid in sorted(is_open):
        row = reg[rid]
        t = table.get(rid)
        route, scope, source, group, why = "", "", "", "", ""
        survivor = ""
        if rid in R7:
            route_s, verdict, why, ref_path = R7[rid]
            route, scope = split_route(route_s)
            source = f"P28 verdict {verdict}"
            group = "R7-" + verdict
        elif rid in OUT_ROUTE:
            route_s, group, why = OUT_ROUTE[rid]
            route, scope = split_route(route_s)
            source = "P28 proposal (row outside the P23 table)"
            survivor = OUT_SURVIVOR.get(rid, "")
        elif t:
            route = t["route"]
            scope = t.get("scope", "")
            source = f"P23 table ({t['source_verdict']})"
            survivor = t.get("survivor_or_owner", "") if route == "R3" else ""
            group = t.get("group", "")
            why = t["evidence"]
        else:
            raise SystemExit(f"{rid}: no route")
        if rid in {"EDER-D-0659", "EDER-D-0769"}:
            route, scope = "R5", "docs/records"
        if rid == "EDER-D-0660":
            route, scope = "R6", ""
        # evidence
        text_for_refs = why if (t or rid in R7 or rid in OUT_ROUTE) else ""
        refs = refs_of(text_for_refs, idx)
        if rid in R7:
            refs.append(
                check_ref(
                    R7[rid][3].rsplit(":", 1)[0], int(R7[rid][3].rsplit(":", 1)[1]) if ":" in R7[rid][3] else None
                )
            )
        rrefs = register_refs(row)
        # survivors
        surv_ids = re.findall(r"EDER-[DFNX]-\d{4}", survivor)
        surv_states = {s: reg[s]["lifecycle_state"] if s in reg else "MISSING" for s in surv_ids}
        chain = [s for s in surv_ids if s in table and table[s]["route"] in ("R3", "R4")]
        out_rows.append(
            {
                "kind": "row",
                "reg_id": rid,
                "state": row["lifecycle_state"],
                "route": route,
                "scope": scope,
                "route_source": source,
                "route_note": why[:600],
                "group": group,
                "owner_ref": row["owner_ref"],
                "severity": row["severity"],
                "impact": row["frz_arch_freeze_impact"],
                "audit_need": row["needs_independent_audit"],
                "blockers_now": blockers_of(row, gate, templates),
                "survivors": surv_states,
                "survivor_chain": chain,
                "evidence_refs": refs,
                "register_refs": rrefs,
                "prior_reads": reads.get(rid, []),
                "pre_g2": bool(t and t.get("pre_g2")),
                "partial_inventory": (t or {}).get("partial_inventory", ""),
                "owner_task": (t or {}).get("survivor_or_owner", "") if route != "R3" else "",
                "owner_status": row["owner_status"],
                "next_track": row["next_track"],
                "dossier": row.get("frz_impact_dossier"),
                "finding_level": row.get("frz_impact_finding_level"),
                "closure_basis": row.get("next_track_basis", ""),
                "title": row["title"][:200],
                "_d2": rid in d2,
                "_d2b": rid in d2b,
            }
        )
    return finish(out_rows, reg)


if __name__ == "__main__":
    sys.exit(main())
