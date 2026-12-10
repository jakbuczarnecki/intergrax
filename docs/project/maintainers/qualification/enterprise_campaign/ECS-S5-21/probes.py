"""ECS-S5-21 (WB07) static probes. Read-only. Oracles are preregistered in PREREGISTRATION.md."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _s5_probe_lib as L  # noqa: E402

EXCLUDED_SUFFIXES = ("Error", "Kind")


def a2_043() -> None:
    paths = [
        "intergrax/runtime/resilience",
        "intergrax/llm_adapters/__init__.py",
        "intergrax/memory/default_memory_control_plane.py",
        "intergrax/runtime/execution",
    ]
    base_ok = L.rev_resolves(L.BASELINE_258)
    commits = 0
    if base_ok:
        commits = len(L.git("rev-list", f"{L.BASELINE_258}..HEAD", "--", *paths).split())
    records = []
    qual = L.ROOT / "docs/project/maintainers/qualification"
    for p in sorted(qual.rglob("*.md")):
        rel = p.relative_to(L.ROOT).as_posix()
        if "/eqo_closure/runs/" in rel or "/enterprise_campaign/" in rel or "/campaign_a/" in rel:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"(?i)requalif", text) and re.search(r"EBH-2[EGH]|HARNESS-W4", text):
            records.append(rel)
    static = "RECORD_FOUND" if records else "RECORD_ABSENT"
    L.emit(
        "EQOA-A2-043",
        "post-baseline commits on certified surfaces + requalification record search",
        {"baseline_resolves": base_ok, "post_baseline_commits": commits, "record_files": records[:10]},
        static,
    )


def a2_049() -> None:
    sys.path.insert(0, str(L.ROOT))
    from tests.qualification.trace_x._trace_x_p6_restart_resume_classification import (  # noqa: PLC0415
        classify_restart_resume_path,
    )

    prefixes = [
        "intergrax/runtime/execution/",
        "intergrax/runtime/events/",
        "intergrax/integrations/",
        "intergrax/skills/",
        "intergrax/queueing/",
        "intergrax/long_running/",
    ]
    observed = {p: classify_restart_resume_path(p + "__probe_not_in_inventory__.py").name for p in prefixes}
    canon = [p for p, c in observed.items() if c == "A_CANONICAL_RESUME"]
    L.emit(
        "EQOA-A2-049",
        "classify a synthetic uninventoried module under each resume directory prefix",
        {"classes": observed, "auto_canonical_prefixes": canon},
        "CONFIRMED_DEFAULT_CANONICAL" if canon else "REFUTED_FAIL_CLOSED",
    )


def a4_034() -> None:
    mechs = []
    for c in L.class_defs(*L.PRODUCT_DIRS):
        if "RetryBudget" not in c["name"]:
            continue
        bases = " ".join(c["bases"])
        if c["name"].endswith(EXCLUDED_SUFFIXES) or "Error" in bases:
            continue
        if re.search(r"Enum|Protocol|BaseModel", bases):
            continue
        c = dict(c)
        c["prod_refs_outside_own_file"] = L.word_refs(c["name"], c["path"], *L.PRODUCT_DIRS)
        mechs.append(c)
    dormant = [m["name"] for m in mechs if m["prod_refs_outside_own_file"] == 0]
    L.emit(
        "EQOA-A4-034",
        "concrete retry-budget mechanism classes in intergrax/agents/applications",
        {"mechanisms": mechs, "unreferenced_outside_own_file": dormant},
        "CONFIRMED_MULTIPLE_MECHANISMS" if len(mechs) > 1 else "REFUTED_SINGLE_MECHANISM",
    )


def a4_045() -> None:
    pat = re.compile(r"(?i)artifact_?ref(erence)?")
    vocab = [
        c
        for c in L.class_defs("intergrax")
        if pat.search(c["name"]) and c["name"] != "DurableArtifactRef" and "Resolver" not in c["name"]
    ]
    arch_docs = [p for p in (L.ROOT / "docs/project/architecture").glob("*.md")]
    arch_text = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in arch_docs}
    unmapped = []
    for v in vocab:
        src = L.read(v["path"])
        mapped = "DurableArtifactRef" in src or any(
            v["name"] in t and "DurableArtifactRef" in t for t in arch_text.values()
        )
        if not mapped:
            unmapped.append(f"{v['name']} ({v['path']})")
    L.emit(
        "EQOA-A4-045",
        "artifact-reference vocabulary classes and their mapping to DurableArtifactRef",
        {"vocabulary_count": len(vocab), "unmapped": unmapped},
        "CONFIRMED_UNMAPPED_VOCABULARIES" if unmapped else "REFUTED_ALL_MAPPED",
    )


if __name__ == "__main__":
    a2_043()
    a2_049()
    a4_034()
    a4_045()
    L.finish("ECS-S5-21")
