"""ECS-S3-13: resolve independent_audit_ref of the enterprise debt register.

Read-only over the register, the ECS-S3-11 derivation and the ARCH-FREEZE SHA ladder.
Deterministic: no clock, no git, sorted output.
Usage: python derive_audit_refs.py --output-dir <dir>
"""

import argparse
import collections
import json
import os
import re
import sys

Q = "docs/project/maintainers/qualification"
REGISTER = Q + "/enterprise_debt_register/register.jsonl"
DERIVATION = Q + "/enterprise_campaign/ECS-S3-11/derivation.jsonl"
LADDER = Q + "/ARCH_FREEZE_SHA_LADDER.md"
SHA = re.compile(r"\b[0-9a-f]{40}\b")
PIN = re.compile(r"(Evidence pin|Source SHA)", re.I)
RUNGS = ("G2", "R", "FCS", "M3")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def unset_rungs():
    out = []
    with open(LADDER, encoding="utf-8") as f:
        for line in f:
            c = [x.strip() for x in line.split("|")]
            if len(c) > 3 and c[1] in RUNGS and c[2] == "NOT SET":
                out.append(c[1])
    return sorted(out)


def pinned_sha(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if PIN.search(line):
                m = SHA.search(line)
                if m:
                    return m.group(0)
    return None


def resolve(r, in_der, unset):
    """Classify one register row; None when the row is out of scope.

    A reference without an independent_audit_binding is its own class
    (REF_WITHOUT_BINDING). It is never RESOLVED: fail-closed, the binding is the
    only source of the audit campaign and revision rule. Like the other blocker
    classes it is reported, it does not change the exit status.
    """
    ref, need = r.get("independent_audit_ref"), r.get("needs_independent_audit")
    if not ref and need != "yes":
        return None
    row = {
        "reg_id": r["reg_id"],
        "needs_independent_audit": need,
        "ref": ref,
        "in_ecs_s3_11_derivation": in_der,
    }
    b = r.get("independent_audit_binding")
    if not ref:
        row.update(
            resolution="MISSING_REF_BLOCKER",
            detail="audit need = yes but no independent_audit_ref; owner: " + str(r.get("owner_ref")),
        )
    elif not b:
        row.update(
            resolution="REF_WITHOUT_BINDING",
            detail="independent_audit_ref present but independent_audit_binding missing; "
            "not counted as a bound audit; owner: " + str(r.get("owner_ref")),
        )
    elif b["audit_campaign"] == "ARCH-FREEZE":
        row.update(
            resolution="FREEZE_BLOCKER",
            audit=b["audit_node_id"],
            settled_in="ECS-S7-07",
            detail="named ARCH-FREEZE audit has no exact revision: ladder rungs {} are NOT SET".format(",".join(unset)),
            reaudit_on_freeze_sha=b["re_audit_required_on_freeze_sha"],
        )
    else:
        p, sha = b["existing_audit_ref"], pinned_sha(b["existing_audit_ref"])
        if sha:
            row.update(
                resolution="RESOLVED",
                audit=p,
                sha=sha,
                historical_verdict=b["historical_verdict"],
                reaudit_on_freeze_sha=b["re_audit_required_on_freeze_sha"],
                detail=f"{p} @ {sha}",
            )
        else:
            row.update(
                resolution="MISSING_REF_BLOCKER",
                detail="audit file missing or names no exact revision: "
                + str(p)
                + "; owner: "
                + str(r.get("owner_ref")),
            )
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    reg = jl(REGISTER)
    der = {d["reg_id"] for d in jl(DERIVATION)}
    unset = unset_rungs()
    out = []
    for r in sorted(reg, key=lambda x: x["reg_id"]):
        row = resolve(r, r["reg_id"] in der, unset)
        if row:
            out.append(row)
    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "audit_refs.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for row in out:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    cnt = collections.Counter(x["resolution"] for x in out)
    need = collections.Counter(r["needs_independent_audit"] for r in reg)
    print(
        json.dumps(
            {
                "rows": len(out),
                "by_resolution": dict(sorted(cnt.items())),
                "needs_audit_counts": dict(sorted(need.items())),
                "unset_rungs": unset,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
