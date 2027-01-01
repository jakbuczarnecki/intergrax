# © Artur Czarnecki. All rights reserved.

"""Offline verifier and replay check of a portable SFX package.

Standard library only: the exporter copies this file into the package as ``verify.py``.
Run it as ``python -I verify.py <directory> --tenant <id> --digest <sha256:...>``, with the
tenant and the package digest received from the sender outside the package.

Record files are canonical JSON without ``canonical_digest``, so the SHA-256 of a record
file is the digest of the record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LABEL = "NOT PRODUCTION"
BUNDLE_SCHEMA = "sfx.poc_bundle.v1"
MANIFEST = "manifest.json"
NOTICE = "NOTICE.txt"
REPORT_TEXT = "report/business_report.md"
EVIDENCE_INDEX = "evidence/index.json"
VERIFIER = "verify.py"
PURPOSES = ("REPRODUCTION", "INTERNAL_DEMONSTRATION")
RECORDS = (
    "approval",
    "blueprint",
    "evaluation_report",
    "evaluation_verdict",
    "run_report",
    "run_result",
    "test_plan",
)
# Records that carry their own tenant; the verdict contract (CON-R2-05) has none.
_TENANT_RECORDS = ("approval", "blueprint", "evaluation_report", "run_report", "run_result", "test_plan")

_SECRET_VARIABLE = (
    r"(?-i:\b[A-Z0-9_]{0,64}(?:SECRET|TOKEN(?!S)|PASSWORD|PASSWD|CREDENTIAL"
    r"|API_KEY|ACCESS_KEY|PRIVATE_KEY|SIGNING_KEY)[A-Z0-9_]{0,64})"
)
_MIXED_VALUE = r"(?=[^\s\"']{0,256}[0-9])(?=[^\s\"']{0,256}[A-Za-z])[A-Za-z0-9/+=_.\-]{8,}"
# Keys, tokens and webhook addresses that other vendors mark with a fixed beginning.
_VENDOR_FORMATS = (
    r"(?-i:(?<![A-Za-z0-9])(?:"
    r"ASIA[0-9A-Z]{16}\b"
    r"|xapp-[0-9]-[A-Za-z0-9-]{20,}"
    r"|ya29\.[A-Za-z0-9_-]{20,}|GOCSPX-[A-Za-z0-9_-]{20,}"
    r"|whsec_[A-Za-z0-9+/=]{24,}"
    r"|SG\.[A-Za-z0-9_-]{16,32}\.[A-Za-z0-9_-]{32,}|xkeysib-[a-f0-9]{32,}|key-[a-f0-9]{32}\b"
    r"|npm_[A-Za-z0-9]{36}|pypi-AgE[A-Za-z0-9_-]{32,}|rubygems_[a-f0-9]{48}|dckr_pat_[A-Za-z0-9_-]{20,}"
    r"|gl(?:dt|rt|ptt|ft|cbt|soat|agent)-[A-Za-z0-9_-]{20,}"
    r"|hf_[A-Za-z0-9]{30,}|do[opr]_v1_[a-f0-9]{64}|hv[sbr]\.[A-Za-z0-9_-]{24,}|[A-Za-z0-9]{14}\.atlasv1\.[A-Za-z0-9_-]{32,}"
    r"|dapi[a-f0-9]{32}|shp(?:at|ca|pa|ss)_[a-fA-F0-9]{32}|sq0(?:atp|csp)-[A-Za-z0-9_-]{22,}"
    r"|lin_api_[A-Za-z0-9]{32,}|ntn_[A-Za-z0-9]{40,}|figd_[A-Za-z0-9_-]{32,}|PMAK-[a-f0-9]{24}-[a-f0-9]{34}"
    r"|pul-[a-f0-9]{40}|sbp_[a-f0-9]{40}|NRAK-[A-Z0-9]{27}|glsa_[A-Za-z0-9]{32}_[a-f0-9]{8}|AT[AC]TT3[A-Za-z0-9_=-]{20,}"
    r"|AGE-SECRET-KEY-1[A-Z0-9]{58}|PuTTY-User-Key-File-[0-9]:"
    r"|[0-9]{8,10}:AA[A-Za-z0-9_-]{33}(?![A-Za-z0-9_-])"
    r"|[A-Za-z0-9_~.]{3}8Q~[A-Za-z0-9_~.-]{34}"
    r"))"
)
_WEBHOOKS = (
    r"(?<![a-z0-9])(?:hooks\.slack\.com/(?:services|workflows|triggers)/[a-z0-9/]{30,}"
    r"|webhook\.office\.com/webhookb2/[a-z0-9@/-]{30,}"
    r"|discord(?:app)?\.com/api/webhooks/[0-9]{17,20}/[a-z0-9_-]{60,})"
)
_SECRETS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----",
        r"\bsk-[A-Za-z0-9_-]{20,}",
        r"\bgh[pousr]_[A-Za-z0-9]{20,}",
        r"\bgithub_pat_[A-Za-z0-9_]{20,}",
        r"\bglpat-[A-Za-z0-9_-]{20,}",
        r"\b(?-i:AIza)[A-Za-z0-9_-]{35}",
        r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}",
        # The words "Authorization: Basic authentication" hold no capital or digit inside a word.
        r"\bauthorization[\"']?[ \t]*[:=][ \t]*[\"']?basic[ \t]+"
        r"(?-i:(?=[A-Za-z0-9+/]{0,256}[a-z0-9+/][A-Z0-9=])[A-Za-z0-9+/]{8,})",
        r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        _VENDOR_FORMATS,
        _WEBHOOKS,
        r"\bbearer\s+[A-Za-z0-9._~+/=\-]{20,}",
        # A JSON web token, found at its second part: the first part has no end a search could be bounded by.
        r"[A-Za-z0-9_-]{8}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
        # An environment variable named as a secret, with a value: a line of a settings file, or a mixed value anywhere.
        rf"(?m:^)[ \t]*(?:\#[ \t]*)?(?:export[ \t]+)?{_SECRET_VARIABLE}=[ \t]*[\"']?[^\s\"'$<{{]{{4,}}",
        rf"{_SECRET_VARIABLE}[ \t]*=[ \t]*(?:[(\[]\s{{0,64}}){{0,3}}[\"']?{_MIXED_VALUE}",
        r"\b(?P<field>password|passwd|client_secret|api[_-]?key|access[_-]?token)\b(?:[\"']?\s*[:=]\s*"
        # A comment after the name, then the marks of a list item.
        r"(?:\#[^\r\n]{0,512}[\r\n]\s{0,64})?(?:-\s{1,8}){0,3}"
        r"(?:(?:[(\[]\s{0,64}){1,3}(?:[\"'][^\"'\r\n]{0,32}[\"']\s{0,8},\s{0,64}){0,4})?"
        r"(?:[\"'][^\s\"']{4,}|[^\s\"',}]{4,})"
        # <password>changeme</password>, <entry key="password">hunter2x</entry>
        r"|[^<>]{0,64}>\s{0,64}(?:<!\[CDATA\[\s{0,64})?[^\s<>]{4,256}\s{0,64}(?:\]\]>)?\s{0,64}</"
        r"(?:[\w:.-]{0,64}(?P=field)|entry|property|setting|value|string))",
    )
)
_ABSOLUTE_PATHS = tuple(
    re.compile(pattern)
    for pattern in (
        r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\{1,2}|/)(?=[^\\/\s\"'])",
        r"(?<![A-Za-z0-9\\])\\\\(?:\\\\)?[A-Za-z0-9._-]+\\{1,2}[A-Za-z0-9._$-]",
        r"(?<![A-Za-z0-9_.\-/])/(?:home|Users|root|tmp|var|etc|opt|srv|mnt|private|workspace)/",
    )
)
#: A whole port, or a whole template or word that stands for one; "$ecr/et1" and "{x/1" are none.
_PORT = (
    r"(?:(?:6553[0-5]|655[0-2][0-9]|65[0-4][0-9]{2}|6[0-4][0-9]{3}|[1-5]?[0-9]{1,4})"
    r"|(?:\$?\{[^{}\s@]{1,64}\}|\{\{[^{}\s@]{1,64}\}\}|<[^<>\s@]{1,64}>|\[[^\[\]\s@]{1,64}\]|%?\([^()\s@]{1,64}\)[ds]?"
    r"|%[0-9]{0,2}[ds]"
    r"|%\w{1,64}%){1,3}"
    r"|\$?(?:(?i:(?:[a-z0-9]{1,32}_){0,4}port(?:_[a-z0-9]{1,32}){0,2})|[a-z]{1,32}Port))(?=[/?#])"
)
#: A user name and a password may hold characters that otherwise end an address in a text.
_URL = re.compile(
    r"[A-Za-z0-9+.\-]://("
    r"(?:[^\s\"'<>\\/?#`]*@"
    # "user:p/ss@host"; "host:8080/a@b" and "{host}:{port}/a@b" hold a port.
    rf"|[^\s\"'<>\\/?#`@:]{{0,128}}:(?!{_PORT})(?:<(?![/!]))?[^\s\"'<>\\`@]{{1,256}}@)?"
    r")([^\s\"'<>\\)\]}`,]*)"
)
#: A reader of addresses drops a line break and may take a backslash for a slash: the host stands after the "@".
_HIDDEN_HOST = re.compile(
    r"://(?:(?:localhost|127\.0\.0\.1)[^/?#\"'<>` ]{0,256}"
    r"|[^\s\"'<>\\/?#`@]{1,256}(?:\\[nrt]?|[\t\r\n]){1,3})@",
    re.IGNORECASE,
)
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "json-schema.org", "example.com", "example.org", "example.net")
_RESERVED_SUFFIXES = (".example", ".invalid", ".test", ".example.com", ".example.org", ".example.net")
#: A string that does not end on its line goes on to the end of it: no quote in it is tried again.
_JSON_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*+(?:"|(?=\\?(?:\n|\Z)))')
_ENDED_STRING = re.compile(r'"(?:[^"\\]|\\.)*+"')
#: A backslash with what it escapes; alone where JSON does not know the escape.
_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}|)')


def sha256(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _unescaped(text: str, depth: int = 3) -> Iterator[str]:
    """``text``, then the same with JSON strings and member names decoded, also JSON nested in a string."""
    yield text
    if not depth or "\\" not in text:
        return
    nested: list[str] = []

    def decode(match: re.Match[str]) -> str:
        literal = match.group(0)
        if "\\" not in literal:
            return literal
        # An unknown escape stays as it is written, so that the others are still read.
        known = _ESCAPE.sub(lambda found: found[0] if len(found[0]) > 1 else r"\\", literal)
        try:
            ended = _ENDED_STRING.fullmatch(known) is not None
            value = json.loads(known if ended else known + '"', strict=False)
        except ValueError:
            return literal
        nested.append(value)
        return f'"{value}"'

    decoded = _JSON_STRING.sub(decode, text)
    if nested:
        yield decoded
    for value in nested:
        yield from _unescaped(value, depth - 1)


def leak_findings(content: bytes) -> list[str]:
    """Kinds of forbidden material in one file; the matched text is never returned.

    The bytes are read as UTF-8 and as UTF-16 of either byte order, with or without BOM.
    """
    findings: dict[str, None] = {}
    for encoding in ("utf-8", "utf-16-le", "utf-16-be"):
        for text in _unescaped(content.decode(encoding, errors="replace")):
            findings.update(dict.fromkeys(_text_findings(text)))
    return list(findings)


def credential_format(text: str) -> bool:
    """True when the text holds a credential format or a variable named as a secret with a value."""
    # The last pattern also matches a named field of a data model, which only a package never holds.
    return any(pattern.search(text) for pattern in _SECRETS[:-1])


def url_targets(text: str) -> Iterator[tuple[str, str]]:
    """The authority and the rest of every URL written in the text."""
    for match in _URL.finditer(text):
        host = re.split(r"[/?#]", match.group(2), maxsplit=1)[0]
        yield (match.group(1) + host).lower(), match.group(2)[len(host) :]


def _text_findings(text: str) -> list[str]:
    findings: list[str] = []
    if any(pattern.search(text) for pattern in _SECRETS):
        findings.append("secret")
    if any(pattern.search(text) for pattern in _ABSOLUTE_PATHS):
        findings.append("absolute_path")
    if _HIDDEN_HOST.search(text):
        findings.append("url_credential")
        return findings
    for authority, _ in url_targets(text):
        if "@" in authority:
            findings.append("url_credential")
            break
        host = authority.rsplit(":", 1)[0] if not authority.endswith("]") else authority
        if host not in _LOCAL_HOSTS and not host.endswith(_RESERVED_SUFFIXES):
            findings.append("public_url")
            break
    return findings


def path_allowed(path: str) -> bool:
    """A relative POSIX path that stays inside the package on every platform."""
    if not path or path.startswith("/") or "\\" in path or ":" in path or "\x00" in path:
        return False
    return all(part not in ("", ".", "..") and not part.endswith((" ", ".")) for part in path.split("/"))


def tree_digest(files: dict[str, bytes]) -> str:
    """``generated_tree_digest`` (CF-8) over in-memory files."""
    pairs = [[name, sha256(files[name])] for name in sorted(files)]
    return sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _is_link(entry: os.stat_result) -> bool:
    if sys.platform == "win32" and entry.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    return stat.S_ISLNK(entry.st_mode)


def _read_directory(root: Path, findings: list[str]) -> tuple[dict[str, bytes], set[str]]:
    files: dict[str, bytes] = {}
    directories: set[str] = set()
    if not root.is_dir() or _is_link(os.lstat(root)):
        findings.append("root: the package is not a plain directory")
        return files, directories
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            path, relative = directory / name, prefix + name
            status = os.lstat(path)
            if _is_link(status):
                findings.append(f"{relative}: link or reparse point")
            elif stat.S_ISDIR(status.st_mode):
                directories.add(relative)
                pending.append((path, relative + "/"))
            elif stat.S_ISREG(status.st_mode) and status.st_nlink == 1:
                files[relative] = path.read_bytes()
            else:
                findings.append(f"{relative}: not a plain file")
    return files, directories


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate object member")
    return result


def _json(content: bytes) -> Any:
    return json.loads(content.decode("utf-8"), object_pairs_hook=_strict_object)


def _no_constant(token: str) -> Any:
    raise ValueError(f"{token} is not a JSON number")


def _canonical_numbers(value: Any) -> bool:
    """Whether the canonical form can hold every number of ``value``."""
    if isinstance(value, dict):
        return all(_canonical_numbers(item) for item in value.values())
    if isinstance(value, list):
        return all(_canonical_numbers(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return not isinstance(value, int) or abs(value) < 2**53


def _expected_value(text: str) -> Any:
    """The value of an expected outcome, read as the run read the answer: an object, an array or text."""
    if not text.lstrip().startswith(("{", "[")):
        return text
    try:
        value = json.loads(text, object_pairs_hook=_strict_object, parse_constant=_no_constant)
        if not _canonical_numbers(value):
            return text
    except (ValueError, RecursionError):
        return text
    if isinstance(value, dict):
        value.pop("canonical_digest", None)  # the canonical form leaves this member out
    return value


def _same(left: Any, right: Any) -> bool:
    """JSON equality; unlike ``==`` in Python, ``true`` is not ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same, left, right))
    return bool(left == right)


def _check_listing(
    manifest: dict[str, Any], files: dict[str, bytes], directories: set[str], findings: list[str]
) -> None:
    listed: dict[str, dict[str, Any]] = {}
    for entry in manifest["files"]:
        path = entry["path"]
        if not path_allowed(path) or path == MANIFEST:
            findings.append(f"{path!r}: path leaves the package or is reserved")
        elif path.casefold() in {item.casefold() for item in listed}:
            findings.append(f"{path}: listed twice")
        else:
            listed[path] = entry
    for path, entry in listed.items():
        content = files.get(path)
        if content is None:
            findings.append(f"{path}: missing")
        elif sha256(content) != entry["sha256"] or len(content) != entry["size"]:
            findings.append(f"{path}: changed")
    findings.extend(f"{path}: extra file" for path in sorted(set(files) - set(listed) - {MANIFEST}))
    parents = {"/".join(path.split("/")[:end]) for path in listed for end in range(1, len(path.split("/")))}
    findings.extend(f"{path}: extra directory" for path in sorted(directories - parents))


def _check_binding(
    manifest: dict[str, Any], files: dict[str, bytes], tenant_id: str, now: datetime, findings: list[str]
) -> None:
    if manifest["schema"] != BUNDLE_SCHEMA:
        findings.append("manifest: unknown schema")
    if manifest["label"] != LABEL:
        findings.append(f"manifest: the {LABEL} label is missing")
    for name in (NOTICE, REPORT_TEXT):
        if LABEL not in files[name].decode("utf-8").split("\n", 1)[0]:
            findings.append(f"{name}: the {LABEL} label is missing")
    if manifest["tenant_id"] != tenant_id:
        findings.append("manifest: the package is bound to another tenant")
    if manifest["purpose"] not in PURPOSES:
        findings.append("manifest: unknown purpose")
    if manifest["purpose"] == "INTERNAL_DEMONSTRATION":
        expires = manifest["expires_at"]
        if not isinstance(expires, str) or datetime.fromisoformat(expires) <= now:
            findings.append("manifest: the demonstration package has expired or has no expiry")
    if _json(files[EVIDENCE_INDEX])["tenant_id"] != tenant_id:
        findings.append(f"{EVIDENCE_INDEX}: another tenant")


def _replay(manifest: dict[str, Any], files: dict[str, bytes], findings: list[str]) -> None:
    """Check that the recorded results follow from the recorded inputs; no new verdict is made."""
    records: dict[str, Any] = {}
    for name in RECORDS:
        content = files[f"records/{name}.json"]
        records[name] = _json(content)
        if sha256(content) != manifest["records"][name]:
            findings.append(f"records/{name}.json: not the recorded digest")
    for name in _TENANT_RECORDS:
        if records[name]["tenant_id"] != manifest["tenant_id"]:
            findings.append(f"records/{name}.json: another tenant")

    digests = manifest["records"]
    run, evaluation = records["run_result"], records["evaluation_report"]
    verdict, plan = records["evaluation_verdict"], records["test_plan"]
    report, approval = records["run_report"], records["approval"]
    links = {
        "approval covers the blueprint": approval["approved_artifact_digest"] == digests["blueprint"],
        "run executed the blueprint": run["blueprint_digest"] == digests["blueprint"],
        "run executed the plan": run["test_plan_digest"] == digests["test_plan"],
        "evaluation is of the verdict": evaluation["verdict_digest"] == digests["evaluation_verdict"],
        "same run": run["run_id"] == evaluation["run_id"] == verdict["run_id"] == report["run_id"],
        "same code verdict": evaluation["code_verdict"] == run["code_verdict"],
        "same business verdict": evaluation["business_verdict"] == verdict["overall"],
        "same result label": run["result_label"] == manifest["result_label"],
    }
    findings.extend(f"replay: {name} does not hold" for name, holds in links.items() if not holds)

    package = {path.removeprefix("package/"): body for path, body in files.items() if path.startswith("package/")}
    if not package or tree_digest(package) != run["package_tree_digest"]:
        findings.append("replay: the packaged tree is not the tree that ran")

    observed = {item["case_id"]: item for item in run["observations"]}
    recorded = {item["test_id"]: item for item in evaluation["cases"]}
    planned = {item["test_id"]: item for item in plan["test_cases"]}
    if set(recorded) != set(planned) or set(observed) != set(planned):
        findings.append("replay: plan, run and evaluation name different cases")
        return
    for test_id, case in planned.items():
        output_json = observed[test_id]["output_json"]
        output = None if output_json is None else _json(output_json.encode("utf-8"))
        matches = observed[test_id]["status"] == "COMPLETED" and _same(
            output, _expected_value(case["expected_outcome"])
        )
        result, source = recorded[test_id]["result"], recorded[test_id]["source"]
        if recorded[test_id].get("inputs", []) != observed[test_id].get("inputs", []):
            findings.append(f"replay: {test_id} names other input digests than the run")
        if result == "PASS" and not matches:
            findings.append(f"replay: {test_id} is recorded PASS but the output does not match")
        if result == "FAIL" and source == "ORACLE_COMPARISON" and matches:
            findings.append(f"replay: {test_id} is recorded FAIL but the output matches")
    if verdict["overall"] == "PASS" and any(item["result"] != "PASS" for item in recorded.values()):
        findings.append("replay: overall PASS with a case that did not pass")


def verify_package(root: Path, *, tenant_id: str, bundle_digest: str, now: datetime | None = None) -> tuple[str, ...]:
    """Findings of one package directory; an empty tuple means it verified and replayed."""
    findings: list[str] = []
    try:
        files, directories = _read_directory(root, findings)
        manifest_bytes = files.get(MANIFEST)
        if manifest_bytes is None:
            return (*findings, f"{MANIFEST}: missing")
        if sha256(manifest_bytes) != bundle_digest:
            findings.append(f"{MANIFEST}: not the package digest the sender stated")
        manifest = _json(manifest_bytes)
        _check_listing(manifest, files, directories, findings)
        for path, content in sorted(files.items()):
            if path != VERIFIER:
                findings.extend(f"{path}: contains {kind}" for kind in leak_findings(content))
        _check_binding(manifest, files, tenant_id, now or datetime.now(UTC), findings)
        _replay(manifest, files, findings)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
        findings.append(f"package: unreadable or malformed ({type(exc).__name__})")
    return tuple(findings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Verify and replay an SFX package ({LABEL}).")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--digest", required=True)
    options = parser.parse_args(argv)
    findings = verify_package(options.directory, tenant_id=options.tenant, bundle_digest=options.digest)
    for finding in findings:
        print(finding)
    print("VERIFICATION FAILED" if findings else f"VERIFIED ({LABEL})")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
