# © Artur Czarnecki. All rights reserved.

"""Verify an audit export with the Python standard library only.

    python -I verify.py <directory> --tenant <tenant id> --digest <sha256:...>

The digest is the one the approving person saw; take it from outside the export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MANIFEST = "manifest.json"
APPROVAL = "approval.json"
_PATH = re.compile(r"[A-Za-z0-9_-]{1,100}(\.[A-Za-z0-9]{1,8})?(/[A-Za-z0-9_-]{1,100}\.json)?")


def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _files(root: Path, findings: list[str]) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            findings.append(f"{name}: a link is not part of an export")
        elif path.is_file():
            found[name] = path.read_bytes()
    return found


def _check(files: dict[str, bytes], tenant: str, digest: str, findings: list[str]) -> None:
    manifest_bytes = files.get(MANIFEST)
    if manifest_bytes is None or sha256(manifest_bytes) != digest:
        findings.append("manifest.json: missing, or not the approved digest")
        return
    manifest = json.loads(manifest_bytes)
    if manifest["tenant_id"] != tenant:
        findings.append("manifest.json: another tenant")
    listed = {item["path"]: item["sha256"] for item in manifest["files"]}
    for name in sorted(set(files) - set(listed) - {MANIFEST, APPROVAL}):
        findings.append(f"{name}: not listed in the manifest")
    for name, expected in sorted(listed.items()):
        if not _PATH.fullmatch(name):
            findings.append("manifest.json: an unsafe file name")
        elif name not in files:
            findings.append(f"{name}: missing")
        elif sha256(files[name]) != expected:
            findings.append(f"{name}: changed")
    if findings:
        return
    approval = json.loads(files.get(APPROVAL, b"{}"))
    if approval.get("approved_artifact_digest") != digest or approval.get("tenant_id") != tenant:
        findings.append("approval.json: missing, or not the approval of this export")
    records = json.loads(files["records.json"])["records"]
    for entry in records:
        if entry["content"] == "ABSENT":
            continue
        body = files.get(entry["path"])
        if body is None:
            findings.append(f"records.json: {entry['path']} is missing")
            continue
        if entry["content"] == "RECORD" and sha256(body) != entry["record_digest"]:
            findings.append(f"{entry['path']}: not the recorded digest")
        if json.loads(body).get("tenant_id", tenant) != tenant:
            findings.append(f"{entry['path']}: another tenant")
    known = {entry["record_digest"] for entry in records}
    writes = json.loads(files["writes.json"])["writes"]
    reported = {(item["code"], item["write_id"]) for item in json.loads(files["findings.json"])["findings"]}
    for row in writes:
        approval_of_write = row["approval"]
        if approval_of_write is None:
            if ("WRITE_WITHOUT_APPROVAL", row["write_id"]) not in reported:
                findings.append(f"writes.json: {row['write_id']} has no approval and no finding")
        elif approval_of_write["approved_digest"] != row["proposal_digest"]:
            findings.append(f"writes.json: {row['write_id']} is approved for another proposal")
        if row["proposal_digest"] is not None and row["proposal_digest"] not in known:
            findings.append(f"writes.json: {row['write_id']} names a proposal that is not in the export")
    if manifest["write_count"] != len(writes) or manifest["record_count"] != len(records):
        findings.append("manifest.json: the counts do not match the content")


def verify(root: Path, tenant: str, digest: str) -> list[str]:
    findings: list[str] = []
    try:
        _check(_files(root, findings), tenant, digest, findings)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        findings.append("the export cannot be read as an audit export")
    return findings


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--digest", required=True)
    options = parser.parse_args(arguments)
    findings = verify(options.directory, options.tenant, options.digest)
    for finding in findings:
        print(finding)
    print("VERIFICATION FAILED" if findings else "VERIFIED")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
