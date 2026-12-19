"""ECS-S5-24 (WB10) static probes. Read-only. Oracles are preregistered in PREREGISTRATION.md."""
# ruff: noqa: E501

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _s5_probe_lib as L  # noqa: E402

A2_019_RANGE = f"{L.BASELINE_258}..HEAD"
SURFACE = ("intergrax/runtime/long_running", "intergrax/runtime/retry", "intergrax/runtime/execution_terminal")
GATE_FILES = (
    "tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py",
    "tests/qualification/trace_x/test_trace_x_p6_adversarial_bundle.py",
    "tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py",
    "tests/qualification/trace_x/test_trace_x_p4_r5_closed_world.py",
    "tests/qualification/state_x/test_state_x_final_r1_closed_world.py",
)
RECORDS = (
    "docs/project/maintainers/qualification/DUP_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md",
    "docs/project/maintainers/qualification/EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md",
)
ABSENT_ARTEFACTS = ("exports/ROADMAP_REPLAY_X_B6_R2_FINAL_AUDIT.zip",)


def a2_019() -> None:
    changed = L.git("diff", "--name-status", A2_019_RANGE, "--", *SURFACE).splitlines()
    classifier = L.read("tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py")
    impact_map_named = "intergrax/platform/enterprise_audit/impact_map.py" in classifier
    L.emit(
        "EQOA-A2-019",
        "P6 surface files changed since the accepted baseline; gate files present (verdict of record comes from PT24)",
        {
            "changed_surface_files_since_258bbf6": len(changed),
            "gate_files_present": {g: bool(L.read(g)) for g in GATE_FILES},
            "impact_map_path_named_in_p6_classifier": impact_map_named,
        },
        "SURFACE_CHANGED_GATES_PRESENT" if changed and all(L.read(g) for g in GATE_FILES) else "NO_SURFACE_CHANGE",
    )


def a5_012() -> None:
    changed = L.git("diff", "--name-status", A2_019_RANGE, "--", "intergrax", "agents", "applications").splitlines()
    added = sum(1 for c in changed if c.startswith("A"))
    L.emit(
        "EQOA-A5-012",
        "product files changed since the baseline (context for the closed-world gates; verdict of record comes from PT24)",
        {"changed_product_files_since_258bbf6": len(changed), "added": added},
        "DRIFT_PRESENT" if changed else "NO_DRIFT",
    )


def a2_030() -> None:
    present = {a: (L.ROOT / a).is_file() for a in ABSENT_ARTEFACTS}
    tracked_logs = [
        f
        for f in L.git("ls-files").splitlines()
        if re.search(r"(?i)(dup_x|ebh_?7|roadmap_replay_x).*\.(log|zip|xml)$", f)
    ]
    wording = {}
    for rec in RECORDS:
        text = L.read(rec)
        wording[rec] = {
            "exists": bool(text),
            "mentions_not_rerun": bool(re.search(r"(?i)(did not|not) re-?run", text)),
            "mentions_tmp_proof_path": ".tmp/proof" in text or "exports/" in text,
        }
    n_dup = sum(
        len(re.findall(r"^def test_", p.read_text(encoding="utf-8", errors="replace"), re.M))
        for p in (L.ROOT / "tests/qualification/dup_x").glob("test_*.py")
    )
    recoverable = any(present.values()) or bool(tracked_logs)
    L.emit(
        "EQOA-A2-030",
        "named audit artefacts present in the repository; tracked log/zip/xml artefacts for DUP-X, ROADMAP-REPLAY-X, EBH-7",
        {
            "named_artefacts_present": present,
            "tracked_log_zip_xml_artefacts": tracked_logs[:20],
            "audit_record_wording": wording,
            "dup_x_test_function_count": n_dup,
        },
        "ARTEFACTS_RECOVERABLE" if recoverable else "ARTEFACTS_ABSENT",
    )


if __name__ == "__main__":
    a2_019()
    a5_012()
    a2_030()
    L.finish("ECS-S5-24")
