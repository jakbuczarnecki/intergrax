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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eder_p28_product_work as PWD  # noqa: E402
import eder_p28_rework_data as RD  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
QUAL = ROOT / "docs/project/maintainers/qualification"
TRIAGE = QUAL / "arch_freeze_program/eder_triage"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
TABLE = TRIAGE / "EDER_SETTLEMENT_TABLE_AFS_W2_03_P23.jsonl"
CREC = TRIAGE / "EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_C.md"
OUT = TRIAGE / "EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl"
AE = TRIAGE / "EDER_P28_AGENT_EDITS_PROPOSED.jsonl"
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
                "CONDITIONAL on the supersession being accepted: debt is carried by the survivor "
                + ", ".join(r["survivors"])
                + "; this row adds none",
            )
        elif route == "R4" and ev_ok:
            p["impact"] = (
                "NONE",
                "CONDITIONAL on the not-a-debt verdict being confirmed: not a debt per the cited evidence, which resolves at head",
            )
        elif route in ("R1", "R2") and ev_ok and r["route_source"].startswith("P23 table (FIXED"):
            p["impact"] = (
                "NONE",
                "CONDITIONAL on the closing reviewer confirming the fix: fixed per the cited evidence",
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


RS = {"UNRATED": -1, "INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "BLOCKER": 4}
RI = {"UNKNOWN": -1, "NONE": 0, "CONDITIONS": 1, "BLOCKS": 2}
RA = {"tbd": -1, "no": 0, "yes": 1}
_STATE_OFF = ("EXCEPTION_ACCEPTED", "CLOSED")


def c1_status(r: dict[str, Any], reg: dict[str, Any]) -> dict[str, Any] | None:
    """C1 candidate check: None when the row is not an R3 supersession candidate."""
    if r["route"] != "R3" or r["survivor_chain"] or r["state"] not in ("INGESTED", "TRIAGED"):
        return None
    det: dict[str, dict[str, str]] = {}
    off: list[tuple[str, str]] = []
    raises: list[dict[str, str]] = []
    for sv in r["survivors"]:
        sr = reg.get(sv)
        if sr is None:
            off.append(("SURVIVOR_MISSING", f"survivor {sv} is not in the register"))
            continue
        d = {
            "state": sr["lifecycle_state"],
            "severity": sr["severity"],
            "impact": sr["frz_arch_freeze_impact"],
            "audit": sr["needs_independent_audit"],
        }
        det[sv] = d
        if d["state"] in _STATE_OFF:
            if d["state"] == "CLOSED":
                off.append(
                    (
                        "SURVIVOR_CLOSED",
                        f"survivor {sv} is CLOSED: a closed survivor carries no open debt. Needs: a reviewer who is not the implementer reads the closure evidence of {sv} against this row's field; if it covers the field the row is closed or superseded on that evidence, if not the row stays open on its own evidence. No Operator step.",
                    )
                )
            else:
                off.append(
                    (
                        "SURVIVOR_EXCEPTION",
                        f"survivor {sv} is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.",
                    )
                )
        for key, rank, fld, lab in (
            ("severity", RS, "severity", "severity"),
            ("impact", RI, "frz_arch_freeze_impact", "impact"),
            ("audit", RA, "needs_independent_audit", "audit need"),
        ):
            mine = {"severity": r["severity"], "impact": r["impact"], "audit": r["audit_need"]}[key]
            if rank[d[key]] < rank[mine]:
                raises.append({"survivor": sv, "field": fld, "from": d[key], "to": mine})
    if raises:
        txt = "; ".join(f"survivor {x['survivor']} {x['field']} {x['from']} -> {x['to']}" for x in raises)
        off.append(
            (
                "SURVIVOR_WEAKER",
                f"survivor carries a weaker value than this row ({txt}). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.",
            )
        )
    if r["reg_id"] in RD.C1_NOT_CONFIRMED:
        off.append(
            (
                "COVERAGE_NOT_SHOWN",
                "survivor coverage is not shown from both row texts: "
                + RD.C1_NOT_CONFIRMED[r["reg_id"]]
                + ". Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.",
            )
        )
    return {
        "survivor_detail": det,
        "off": [{"kind": k, "text": t} for k, t in off],
        "raises": raises,
        "on_card": not off,
    }


def agent_edits(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Field edits an agent may make under the agent tier of the merge guard (proposed, never applied here)."""
    e: list[dict[str, Any]] = []
    p = r["proposal"]
    imp = p.get("impact")
    if imp and r["impact"] == "UNKNOWN" and imp[0] in ("NONE", "CONDITIONS"):
        e.append(
            {
                "field": "frz_arch_freeze_impact",
                "from": "UNKNOWN",
                "to": imp[0],
                "basis": imp[1],
                "conditional": imp[1].startswith("CONDITIONAL"),
            }
        )
    aud = p.get("audit")
    if aud and r["audit_need"] == "tbd" and aud[0] in ("yes", "no"):
        e.append(
            {"field": "needs_independent_audit", "from": "tbd", "to": aud[0], "basis": aud[1], "conditional": False}
        )
    sev = p.get("severity")
    if sev and r["severity"] == "UNRATED" and sev[0] in ("LOW", "MEDIUM", "INFO"):
        e.append(
            {
                "field": "severity",
                "from": "UNRATED",
                "to": sev[0],
                "basis": sev[1],
                "conditional": False,
                "also": "severity_source entry citing the basis",
            }
        )
    return e


def next_action(r: dict[str, Any], reg: dict[str, Any]) -> str:
    c4 = RD.C4.get(r["reg_id"])
    if c4:
        return f"{c4['qid']}: {c4['recommendation']} (cite: {str(c4['cite'])[:160]})"
    if r["reg_id"] in KEPT_OUT:
        return "kept out: " + KEPT_OUT[r["reg_id"]]
    rt = r["route"]
    if rt == "R5":
        return f"finish by {r['owner_task'] or 'an owner task still to be named (C7)'}: {r['scope'] or 'to be named'}"
    if rt == "R3":
        return (
            "supersession into "
            + ", ".join(r["survivors"])
            + " once the survivor carries the row's severity, impact and audit need"
        )
    if rt in ("R1", "R2"):
        return "closing review by a non-implementer on the cited evidence" + (
            "; independent audit G6" if rt == "R2" else ""
        )
    if rt == "R4":
        return "Operator declares not-a-debt on resolving evidence (C2), or a reviewer closes it"
    cc = reg[r["reg_id"]].get("closure_condition", "")
    return "decision needed, from the row's own closure condition: " + cc[:220].replace("\n", " ")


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
        r["impact_none_conditional"] = bool(
            r["proposal"].get("impact")
            and r["proposal"]["impact"][0] == "NONE"
            and r["proposal"]["impact"][1].startswith("CONDITIONAL")
        )
        r["c1"] = c1_status(r, reg)
        r["c3"] = RD.C3.get(r["reg_id"])
        r["c4"] = RD.C4.get(r["reg_id"])
        r["agent_edits"] = agent_edits(r)
        r["next_action"] = next_action(r, reg)
        pw = PWD.PW.get(r["reg_id"])
        r["product_work"] = (
            dict(zip(("verdict", "evidence", "fix", "size", "freeze_relevance", "checked"), pw, strict=True))
            if pw
            else None
        )
        r["scope_original"] = r["scope"]
        if r["product_work"] and r["product_work"]["verdict"] == "FIXED_AT_HEAD":
            # the code exists: nothing asks anyone for code; a reviewer confirms the closure condition on the committed run
            if (r["scope"] or "").startswith(("code", "tests")):
                r["scope"] = "docs/records"
            r["next_action"] = (
                "FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the "
                "committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence"
            )
    cards = build_cards(rows)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for c in cards:
            f.write(json.dumps({"kind": "card", **c}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    raise_edits = {}
    for r in rows:
        for x in (r["c1"] or {}).get("raises", []):
            raise_edits[(x["survivor"], x["field"])] = x
    with AE.open("w", encoding="utf-8", newline="\n") as f:
        f.write(
            json.dumps(
                {
                    "kind": "header",
                    "status": "PROPOSED, NOT APPLIED",
                    "tier": "agent tier of the merge guard: only fills UNKNOWN/UNRATED/tbd or raises; nothing is lowered; no accepted, deferred, superseded or withdrawn state",
                    "note": "rows marked conditional wait for the named review or acceptance before the edit is made",
                }
            )
            + "\n"
        )
        for r in rows:
            if r["agent_edits"]:
                f.write(
                    json.dumps(
                        {"kind": "row_edit", "reg_id": r["reg_id"], "route": r["route"], "edits": r["agent_edits"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        for (sv, fld), x in sorted(raise_edits.items()):
            f.write(
                json.dumps(
                    {
                        "kind": "survivor_raise",
                        "reg_id": sv,
                        "field": fld,
                        "to": x["to"],
                        "from_row_values": "raise only when every row superseded into it is covered; current value "
                        + x["from"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    write_md(rows, cards)
    print(len(rows), Counter(r["route"] for r in rows), {c["card"]: len(c["rows"]) for c in cards})
    return 0


def sid(x: str) -> str:
    return x.replace("EDER-", "")


def build_cards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def ok(r: dict[str, Any]) -> bool:
        return not r["excluded_from_group_cards"]

    def card(key, title, ask, yes, no, rec, sel, unk_excl=False, force=False):  # type: ignore[no-untyped-def]
        def ok2(r: dict[str, Any]) -> bool:
            return (force or ok(r)) and not (unk_excl and r["impact"] == "UNKNOWN")

        def why(r: dict[str, Any]) -> list[str]:
            return r["excluded_from_group_cards"] or [
                "impact UNKNOWN: accepting or deciding needs a known impact class"
            ]

        inc = [r["reg_id"] for r in rows if sel(r) and ok2(r)]
        exc = {r["reg_id"]: why(r) for r in rows if sel(r) and not ok2(r)}
        unk = [r["reg_id"] for r in rows if sel(r) and ok2(r) and r["impact_unknown_unresolved"]]
        return {"card": key, "title": title, "ask": ask, "if_yes": yes, "if_no": no, "recommendation": rec,
                "rows": inc, "excluded": exc, "impact_unknown_listed_not_decided": unk}  # fmt: skip

    def c1_on(r: dict[str, Any]) -> bool:
        return bool(r["c1"] and r["c1"]["on_card"])

    cs = [
        card(
            "C1",
            "Supersessions (R3), survivor checked",
            "Declare each listed row superseded by the survivor named next to it. Only rows whose survivor is open, carries at least the row's severity, impact and audit need, and covers the same subject (checked from both row texts) are listed.",
            "Each row becomes SUPERSEDED (an Operator-set state) and leaves the open count; its debt stays on the survivor.",
            "The rows stay open as duplicates and each needs its own closure.",
            "Yes for the listed rows.",
            c1_on,
            force=True,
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
            "Accept as a declared limitation (one line per row)",
            "Accept each listed row as a limitation (EXCEPTION_ACCEPTED) with a tracked record. Only rows whose own text declares the limitation, or that the table says only the Operator can accept, and that no owner task resolves, are listed.",
            "Each row becomes EXCEPTION_ACCEPTED; the risk is the Operator's.",
            "The rows stay open and the underlying work must be done.",
            "see the line of each row",
            lambda r: bool(r["c3"]),
            force=True,
        ),
        card(
            "C4",
            "Decisions that only the Operator can answer",
            "Answer the questions Q1-Q6 and Q8 below (Q7 was withdrawn: D-0125 is FIXED_AT_HEAD) (each lists exact question, options, recommendation, consequence).",
            "Rows follow the consequence of the chosen option.",
            "Rows stay open without a next step.",
            "Answer 'as recommended' to every question: the consequence line of each row says what happens.",
            lambda r: bool(r["c4"] and r["c4"]["card"]),
            force=True,
        ),
        card(
            "C5",
            "Closure-condition text (INGESTED rows)",
            "Approve the closure-condition text of each route for the listed rows (R5 rows are not asked: their closure condition is already written; the text replaces the register template; a non-empty condition can only be rewritten by the Operator tier). Impact and audit need of the same rows are agent edits, not asked.",
            "The condition is written; with the agent edits the gate can move the row to TRIAGED.",
            "Rows stay INGESTED.",
            "Yes where every blocker has a proposal; values marked UNDECIDED are not asked here.",
            lambda r: (
                r["state"] == "INGESTED"
                and r["proposal"]
                and not r["undecided"]
                and r["route"] not in ("R3", "R4", "R5")
            ),
        ),
        card(
            "C6",
            "Severity ratings (UNRATED rows)",
            "None: setting LOW, MEDIUM or INFO on an UNRATED row is an agent-tier edit (it only fills an unrated value). HIGH-leaning rows are in the excluded list.",
            "n/a",
            "n/a",
            "No Operator step.",
            lambda r: False,
        ),
        card(
            "C7",
            "Owner gaps on Operator-owned rows",
            "Name an owning task for each listed real-work row (R5) whose owner keys are Operator-only (owner_ref OPERATOR). Rows owned by another stage are listed under agent work: the ARCH-FREEZE owner names the owner, an agent writes it.",
            "The row has a finishing owner and its closure condition can be written.",
            "The row stays open with nobody to finish it.",
            "Yes; the owner task is the spec task that already covers the subject.",
            lambda r: (
                r["route"] == "R5"
                and (not r["owner_task"] or "UNOWNED" in r["route_source"] or "no owner" in r["route_source"].lower())
                and r["owner_ref"] == "OPERATOR"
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


def _sv(r: dict[str, Any]) -> str:
    d = (r["c1"] or {}).get("survivor_detail", {})
    return "; ".join(f"{sid(k)} ({v['state']}, {v['severity']}/{v['impact']}/{v['audit']})" for k, v in d.items())


ORDER = {"EDER-D-0371": 1, "EDER-D-0364": 2}


def product_work_md(rows: list[dict[str, Any]]) -> list[str]:
    pw = [r for r in rows if r["product_work"]]
    cnt = Counter(r["product_work"]["verdict"] for r in pw)
    chk = Counter(r["product_work"]["checked"] for r in pw)
    L = [
        "## Product work before G2",
        "",
        "Checked at development tip 008513a0e676a01de4e548a419035b394460ef28 (candidate stabilization point S). Scope: the 46 R5 rows whose scope was code or tests (field scope_original; the 24 whose verdict is FIXED_AT_HEAD are now scope docs/records: nothing asks for code), D-0125, D-0163, D-0742, D-0740, F-0116, D-0646 and every other open row whose closure could need a change under intergrax/, agents/ or applications/ (F-0136, F-0140, F-0207, D-0073). No product code was changed here. Each verdict is a field `product_work` in the row record (verdict, evidence, fix, size, freeze_relevance, checked).",
        "",
        "| Verdict | Rows |",
        "|---|---|",
    ]
    for v in ("FIXED_AT_HEAD", "LIVE_PRODUCT", "NOT_PRODUCT", "UNDECIDED"):
        L.append(f"| {v} | {cnt.get(v, 0)} |")
    L += [
        f"| total | {len(pw)} |",
        "",
        f"How each verdict was checked: RERUN {chk.get('RERUN', 0)} (the named gate or test file was run once at the tip, logged in EDER_P28_GATE_RUNS.txt), READ {chk.get('READ', 0)} (code read or grepped at the tip), P25 {chk.get('P25', 0)} (carried over from the P25 record at base 2b83e2d27, not re-run).",
        "",
        "### LIVE_PRODUCT (ordered by freeze relevance)",
        "",
    ]
    live = sorted(
        (r for r in pw if r["product_work"]["verdict"] == "LIVE_PRODUCT"), key=lambda r: ORDER.get(r["reg_id"], 9)
    )
    for r in live:
        w = r["product_work"]
        L += [
            f"- {sid(r['reg_id'])}: {w['evidence']}. Fix: {w['fix']}. Size: {w['size']}. Freeze relevance: {w['freeze_relevance']}.",
        ]
    L += [
        "",
        "No LIVE_PRODUCT row is a freeze criterion or is required by the specification."
        if all("not a freeze criterion" in r["product_work"]["freeze_relevance"] for r in live)
        else "",
        "",
        "### UNDECIDED",
        "",
    ]
    for r in pw:
        w = r["product_work"]
        if w["verdict"] == "UNDECIDED":
            L.append(
                f"- {sid(r['reg_id'])}: {w['evidence']}. {w['freeze_relevance']}. If decided in favour of a change: {w['fix']}."
            )
    L += ["", "### FIXED_AT_HEAD", ""]
    for r in pw:
        w = r["product_work"]
        if w["verdict"] == "FIXED_AT_HEAD":
            L.append(f"- {sid(r['reg_id'])} [{w['checked']}]: {w['evidence']}")
    L += ["", "### NOT_PRODUCT", ""]
    for r in pw:
        w = r["product_work"]
        if w["verdict"] == "NOT_PRODUCT":
            L.append(f"- {sid(r['reg_id'])} [{w['checked']}]: {w['evidence']}")
    return [*L, ""]


def write_md(rows: list[dict[str, Any]], cards: list[dict[str, Any]]) -> None:
    by = Counter(r["route"] for r in rows)
    ro = {r["reg_id"]: r for r in rows}
    cd = {c["card"]: c for c in cards}
    c1_off = [r for r in rows if r["c1"] and not r["c1"]["on_card"]]
    c1_all = [r for r in rows if r["c1"]]
    ed = [r for r in rows if r["agent_edits"]]
    n_edit = Counter(x["field"] for r in ed for x in r["agent_edits"])
    n_cond = sum(1 for r in ed for x in r["agent_edits"] if x["conditional"])
    c4q = {q: [k for k, v in RD.C4.items() if v["qid"] == q] for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q8")}
    rec = [k for k, v in RD.C4.items() if v["qid"] == "recorded"]
    L = [
        "# EDER second Operator package (AFS-W2-03-P28, reworked)",
        "",
        "Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W2-03).",
        "",
        "Status: PROPOSAL. Nothing here accepts risk, closes a row or changes a register value. Agent edits are listed, not applied. Every row is in the jsonl next to this file (route, evidence references each marked resolves true or false at head, proposals, survivor data, next action). Where evidence does not decide a value the value is UNDECIDED with the reason.",
        "",
        "## Summary (one page)",
        "",
        "| Card | Rows | What is asked | Recommendation | What stays open afterwards |",
        "|---|---|---|---|---|",
        f"| C1 supersessions | {len(cd['C1']['rows'])} | declare the row superseded by the survivor shown next to it | yes for all listed | {len(c1_off)} duplicate rows taken off the card stay open (survivor closed, survivor an Operator exception, survivor to be raised first, or coverage not shown); see C1 |",
        f"| C2 not a debt | {len(cd['C2']['rows'])} | declare not a debt on resolving evidence | yes | {len(cd['C2']['excluded'])} rows with unresolved evidence |",
        f"| C3 declared limitations | {len(cd['C3']['rows'])} | accept as a limitation, one line per row | accept D-0062, D-0063, D-0064, D-0535, D-0562; no recommendation for F-0015 | the debt stays on its later task or trigger; 6 rows that were here are work and moved to R5 |",
        f"| C4 questions | {len(cd['C4']['rows'])} (7 questions, Q7 withdrawn, Q8 not renumbered) | Q1-Q6 and Q8 below | answer as recommended | {len(rec)} rows go to agent work or review (no question, answer exists); D-0166 waits for Q4 |",
        f"| C5 closure text | {len(cd['C5']['rows'])} | approve the closure-condition text per route | yes | rows with an UNDECIDED value stay INGESTED |",
        "| C6 severity | 0 | none | none | severity edits are agent work (below) |",
        f"| C7 owner gaps | {len(cd['C7']['rows'])} | name an owner task for Operator-owned rows | yes | other owner gaps wait for the ARCH-FREEZE owner (agent work list) |",
        "",
        f"Open rows covered: {len(rows)} (INGESTED {sum(r['state'] == 'INGESTED' for r in rows)}, TRIAGED {sum(r['state'] == 'TRIAGED' for r in rows)}). Routes: "
        + ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
        + ".",
        f"Agent work not applied: {len(ed)} rows with field edits ({', '.join(f'{k} {v}' for k, v in sorted(n_edit.items()))}); {n_cond} are conditional on a review or acceptance. The exact edits are in EDER_P28_AGENT_EDITS_PROPOSED.jsonl.",
        f"Rows with BLOCKS impact or HIGH severity are on no group card: list at the end ({sum(1 for r in rows if r['excluded_from_group_cards'])} rows, each with its next action).",
        f"Product work before G2 (section below): {', '.join(f'{k} {v}' for k, v in sorted(Counter(r['product_work']['verdict'] for r in rows if r['product_work']).items()))}; the LIVE_PRODUCT rows are not freeze criteria. C5 no longer lists the R5 rows (their closure condition is already written).",
        "",
        "## C1: supersessions",
        "",
        f"Checked for every R3 row ({len(c1_all)}): survivor state, survivor severity, impact and audit need against the row's (never lowered), and from both row texts that the survivor covers the same subject. All closure conditions of these rows are the register template text, so the comparison rests on title, source evidence and the table note. {len(cd['C1']['rows'])} rows are on the card, {len(c1_off)} are off.",
        "",
        "Survivor shown as id (state, severity/impact/audit need).",
        "",
        "| Row | Survivor |",
        "|---|---|",
    ]
    for k in cd["C1"]["rows"]:
        L.append(f"| {sid(k)} | {_sv(ro[k])} |")
    L += ["", f"### Taken off C1 ({len(c1_off)} rows) and what each needs", ""]
    for kind, head in (
        ("SURVIVOR_CLOSED", "Survivor CLOSED"),
        ("SURVIVOR_EXCEPTION", "Survivor EXCEPTION_ACCEPTED"),
        ("SURVIVOR_WEAKER", "Survivor weaker than the row"),
        ("COVERAGE_NOT_SHOWN", "Coverage not shown"),
        ("SURVIVOR_MISSING", "Survivor missing"),
    ):
        grp = [r for r in c1_off if any(o["kind"] == kind for o in r["c1"]["off"])]
        if not grp:
            continue
        L += [f"#### {head} ({len(grp)})", ""]
        for r in grp:
            t = next(o["text"] for o in r["c1"]["off"] if o["kind"] == kind)
            L.append(f"- {sid(r['reg_id'])} -> {_sv(r)}: {t}")
        L.append("")
    L += [
        f"## C2: not a debt ({len(cd['C2']['rows'])} rows)",
        "",
        f"Ask: {cd['C2']['ask']}",
        f"Recommendation: {cd['C2']['recommendation']}",
        "",
        "Rows: " + (", ".join(sid(x) for x in cd["C2"]["rows"]) or "none"),
        "",
    ]
    if cd["C2"]["excluded"]:
        L += [f"Excluded ({len(cd['C2']['excluded'])}): " + "; ".join(f"{sid(k)}" for k in cd["C2"]["excluded"]), ""]
    L += [
        f"## C3: declared limitations ({len(cd['C3']['rows'])} rows)",
        "",
        "One line per row: risk accepted | evidence | review or expiry condition | later task | recommendation.",
        "",
    ]
    for k in cd["C3"]["rows"]:
        c = RD.C3[k]
        L.append(
            f"- {sid(k)}: risk: {c['risk']} | evidence: {c['evidence']} | review: {c['review']} | later task: {c['later_task']} | recommendation: {c['rec']}"
        )
    L += ["", "Rows that were on C3 and are work, not acceptance (now R5):", ""]
    for k in sorted(RD.RE):
        if k in ("EDER-D-0658", "EDER-D-0672", "EDER-D-0751", "EDER-D-0757", "EDER-F-0043", "EDER-F-0169"):
            v = RD.RE[k]
            L.append(f"- {sid(k)}: {v[0]} {v[1]}, finished by {v[3]}; {v[4]}")
    L += ["", f"## C4: questions for the Operator ({len(cd['C4']['rows'])} rows)", ""]
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q8"):
        ids = c4q[q]
        c = RD.C4[ids[0]]
        L += [
            f"### {q}: rows {', '.join(sid(i) for i in ids)}",
            "",
            f"- Question: {c['question']}",
            f"- Options: {c['options']}",
            f"- Recommendation: {c['recommendation']}",
            f"- Consequence: {c['consequence']}",
            f"- Decision record cited: {c['cite']}",
            "",
        ]
    d = RD.C4["EDER-D-0166"]
    L += [
        "### Not asked now",
        "",
        f"- D-0166: {d['recommendation']}; {d['consequence']}. Cited: {d['cite']}",
        "",
        f"### The answer already exists: agent work or review, no Operator step ({len(rec)} rows)",
        "",
    ]
    for k in rec:
        r = RD.RE[k]
        L.append(f"- {sid(k)}: route {r[0]} {r[1]}, finished by {r[3]}. Cited: {RD.C4[k]['cite']}")
    L += [
        "",
        f"## C5: closure-condition text ({len(cd['C5']['rows'])} rows)",
        "",
        f"Ask: {cd['C5']['ask']}",
        "",
        "Text per route (the first listed row of each route is the example; each row's own text is in the jsonl `proposal.closure`):",
        "",
    ]
    seen: set[str] = set()
    for k in cd["C5"]["rows"]:
        r = ro[k]
        if r["route"] not in seen:
            seen.add(r["route"])
            n = sum(1 for x in cd["C5"]["rows"] if ro[x]["route"] == r["route"])
            L.append(
                f"- {r['route']} ({n} rows), example {sid(k)}: {r['proposal'].get('closure', ('(no template to replace: closure condition already written)',))[0]}"
            )
    L += [
        "",
        "Rows: " + ", ".join(sid(x) for x in cd["C5"]["rows"]),
        "",
        "## C6: severity ratings",
        "",
        cd["C6"]["ask"],
        "",
        f"## C7: owner gaps ({len(cd['C7']['rows'])} rows on the card)",
        "",
        cd["C7"]["ask"],
        "",
        "Rows: " + (", ".join(sid(x) for x in cd["C7"]["rows"]) or "none"),
        "",
    ]
    own = [
        r
        for r in rows
        if r["route"] == "R5"
        and (not r["owner_task"] or "no owner" in r["route_source"].lower() or "UNOWNED" in r["route_source"])
        and r["owner_ref"] != "OPERATOR"
    ]
    L += [
        f"Owner gaps on rows owned by another stage (ARCH-FREEZE owner names the owner; agent writes the owner_ref edit): {len(own)} rows: "
        + ", ".join(sid(r["reg_id"]) for r in own),
        "",
    ]
    L += [
        "## Agent work (not applied)",
        "",
        "Allowed to an agent by the agent tier of the merge guard: filling an UNKNOWN impact, a tbd audit need or an UNRATED severity (never lowering), owner_ref of rows not owned by OPERATOR, lifecycle moves INGESTED/TRIAGED/PLANNED, closure of a row on non-implementer evidence. Operator tier: any ACCEPTED, DEFERRED, EXCEPTION, SUPERSEDED or WITHDRAWN state, rewriting a non-empty closure condition (template text counts), BLOCKS or HIGH ratings, owner fields of OPERATOR-owned rows.",
        "",
        f"- Rows with proposed field edits: {len(ed)}. By field: "
        + ", ".join(f"{k} {v}" for k, v in sorted(n_edit.items()))
        + f". Conditional (wait for the named review or acceptance): {n_cond}.",
        "- Survivor raises needed before supersession can be asked: see `survivor_raise` lines in EDER_P28_AGENT_EDITS_PROPOSED.jsonl.",
        "- Impact NONE proposals marked CONDITIONAL (they hold only if the supersession, the not-a-debt verdict or the closing review is confirmed): "
        + str(sum(1 for r in rows if r["impact_none_conditional"]))
        + " rows (`impact_none_conditional` in the jsonl).",
        "",
        "## Rows with BLOCKS impact or HIGH severity: next action per row",
        "",
    ]
    for r in rows:
        if r["excluded_from_group_cards"]:
            L.append(f"- {sid(r['reg_id'])} ({r['impact']}/{r['severity']}, {r['route']}): {r['next_action']}")
    L += ["", "## Rows kept out of every group card", ""]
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
    L += product_work_md(rows)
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
        reowner = ""
        if rid in RD.RE:
            route, scope, group, reowner, why = RD.RE[rid]
            source = "P28 rework reroute"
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
                "owner_task": reowner or ((t or {}).get("survivor_or_owner", "") if route != "R3" else ""),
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
