"""Shared File Exchange contract: single source for paths, fields, SPEC and REPORT rules.

Dependency-free (stdlib only). Must not import from intergrax/, agents/ or applications/.
Guards and hooks migrate to this module in a later step; this module is not certification.

Contract selection is by a trusted activation commit, never by a header the artifact declares:
an artifact is judged under 1.5 iff its introducing commit descends from
``CONTRACT_1_5_ACTIVATION``. While that constant is ``None`` every artifact is legacy (1.4.2).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

# Trusted activation commit (full SHA) for contract 1.5; set when 1.5 is activated.
CONTRACT_1_5_ACTIVATION: str | None = "47c50fc84aa455d6dcacc9576c52e5209dc4de80"

LEGACY_VERSION = "1.4.2"
CURRENT_VERSION = "1.5"
# A tree carrying this module is a managed SDD repository: its activation must be provable.
MANAGED_CONTRACT_PATH = "scripts/governance/file_exchange_contract.py"
ACTIVATION_UNAVAILABLE = "Trusted File Exchange 1.5 activation history is unavailable: failing closed"

_DOMAIN_SLUG = r"[a-z0-9][a-z0-9-]*"
# A File Exchange domain is any existing directory coordination/<slug>/; nothing is enumerated here.
_DOMAIN_RE = f"(?:{_DOMAIN_SLUG})"


def domains(root: Path) -> tuple[str, ...]:
    """Domain slugs present as directories under ``coordination/`` of ``root`` (data, not a list)."""
    base = Path(root) / "coordination"
    if not base.is_dir():
        return ()
    return tuple(sorted(d.name for d in base.iterdir() if d.is_dir() and re.fullmatch(_DOMAIN_SLUG, d.name)))


_DIR_RE = r"[0-9]{4,}-[a-z0-9][a-z0-9-]*"
SPEC_PATH_PATTERN = rf"coordination/{_DOMAIN_RE}/{_DIR_RE}/SPEC\.md"
REPORT_PATH_PATTERN = rf"coordination/{_DOMAIN_RE}/{_DIR_RE}/REPORT\.md"
ARTIFACT_PATH_PATTERN = rf"coordination/{_DOMAIN_RE}/{_DIR_RE}/(?:SPEC|REPORT)\.md"
SPEC_PATH = re.compile(SPEC_PATH_PATTERN)
REPORT_PATH = re.compile(REPORT_PATH_PATTERN)
ARTIFACT_PATH = re.compile(ARTIFACT_PATH_PATTERN)


def artifact_path_valid(path: str, root: Path) -> bool:
    """A SPEC/REPORT path is valid only when its domain is an existing ``coordination/<dir>/`` of ``root``."""
    return bool(ARTIFACT_PATH.fullmatch(path)) and path.split("/")[1] in domains(root)


# Reconciled: SPEC_TEMPLATE.md and the checker know three modes; the Codex guard only two.
PUBLICATION_MODES = frozenset({"REPORT_ONLY", "DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION"})
PRODUCT_WRITING_MODES = PUBLICATION_MODES - {"REPORT_ONLY"}

# Explicit SDD / File Exchange delivery infrastructure (T13). Paths here may publish without a bound
# product SPEC. Tier product trees always require binding + independent-pass evidence.
SDD_INFRASTRUCTURE_PATH_PREFIXES = (
    "scripts/governance/",
    "scripts/hooks/",
    "scripts/ci/",
    "scripts/maintenance/",
    "tests/unit/governance/",
    "tests/unit/cursor/",
    "tests/unit/qualification/",
    "agent-env/",
    ".cursor/",
    ".claude/",
    ".codex/",
    ".githooks/",
    ".github/",
    "governance/tickets/",
    "coordination/README.md",
    "coordination/SPEC_TEMPLATE.md",
    "coordination/REPORT_TEMPLATE.md",
    "coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md",
    "docs/project/maintainers/",
)
TIER_PRODUCT_PATH_PREFIXES = ("intergrax/", "agents/", "applications/")

REPORT_STATUSES = frozenset({"COMPLETE", "PARTIAL", "BLOCKED", "FAILED"})
ITEM_STATUSES = frozenset({"PASS", "FAIL", "PENDING", "NOT_RUN", "BLOCKED"})
HARNESS_REJECT_EXIT = 125

REQUIRED_HEADINGS = (
    "## 1. Identity & References",
    "## 2. Objective",
    "## 3. Implementation",
    "## 4. Acceptance",
    "## 5. Constraints & Delivery",
)
DIRECTIVE_HEADING = "## Execution Directive"

SHA = re.compile(r"[0-9a-f]{40}")
_ID = re.compile(r"(?:R|CP)[0-9]+")
_ROW = re.compile(r"^\|\s*((?:R|CP)[0-9]+)\s*\|(.*)\|\s*$", re.M)
_EXPECT_EXIT = re.compile(r"Expected exit:\s*([0-9]+)")
_ORACLE = re.compile(r"Oracle:\s*\S")
_SOURCE = re.compile(r"Source:\s*\S")
_GATE = re.compile(r"([a-z0-9][a-z0-9-]*):(pre|post)")
_SHORT_SHA = re.compile(r"(?<![0-9A-Za-z])(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,39}(?![0-9A-Za-z])")
_FULL_SHA_TOKEN = re.compile(r"(?<![0-9A-Za-z])[0-9a-f]{40}(?![0-9A-Za-z])")
_RECEIPT = re.compile(r"<!-- FILE_EXCHANGE_RECEIPT -->\s*" + r"\x60{3}json\s*(.*?)\s*\x60{3}", re.S)


def path_has_prefix(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in prefixes)


def paths_explicit_sdd_infrastructure(paths: set[str]) -> bool:
    """True only when every changed path is on the explicit infrastructure allowlist."""
    if not paths:
        return True
    for rel in paths:
        if path_has_prefix(rel, TIER_PRODUCT_PATH_PREFIXES):
            return False
        if not path_has_prefix(rel, SDD_INFRASTRUCTURE_PATH_PREFIXES):
            return False
    return True


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# Replace refs would let local state show the checker objects other than those pushed.
_GIT = ("git", "--no-replace-objects", "-C")


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output([*_GIT, str(repo), *args], text=True, encoding="utf-8").strip()


def git_ok(repo: Path, *args: str) -> bool:
    return subprocess.run([*_GIT, str(repo), *args], check=False, capture_output=True).returncode == 0


def field(text: str, name: str) -> str:
    """Strict field parser: a required field must appear exactly once."""
    values = re.findall(r"^-\s+" + re.escape(name) + r":[ \t]*([^\r\n]+)\r?$", text, re.M)
    require(len(values) == 1, f"Expected exactly one {name} field")
    return values[0].strip()


def split_fields(value: str) -> set[str]:
    return set() if value == "NONE" else {item.strip() for item in value.split(";")}


def sha(value: Any) -> str:
    require(isinstance(value, str) and bool(SHA.fullmatch(value)), "Expected a full SHA")
    return value


def nonempty(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value.strip().upper()
        not in {
            "UNKNOWN",
            "NONE",
            "N/A",
            "PASS",
            "NOT_RUN",
        }
        and not re.fullmatch(r"<[^>]+>", value.strip())
    )


def template_version(text: str) -> str | None:
    """Declared version, None when no header line; malformed or repeated headers are errors."""
    lines = re.findall(r"^Template version:.*$", text, re.M)
    require(len(lines) <= 1, "Expected at most one Template version header")
    if not lines:
        return None
    match = re.match(r"Template version:\s*([0-9]+(?:\.[0-9]+)*)\.?(?=\s|$)", lines[0])
    require(match is not None, "Malformed Template version header")
    return match.group(1)


def object_type(repo: Path, value: str) -> str | None:
    result = subprocess.run(
        [*_GIT, str(repo), "cat-file", "-t", value],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


# ---------------------------------------------------------------- contract selection


def introducing_commit(repo: Path, path: str, tip: str) -> str:
    """First commit (reachable from tip) that added the artifact."""
    added = git(repo, "log", "--diff-filter=A", "--format=%H", tip, "--", path).splitlines()
    require(bool(added), f"No introducing commit for {path}")
    return added[-1]


def contract_for(repo: Path, introduced_by: str) -> str:
    """Return CURRENT_VERSION iff introduced_by descends from the trusted activation commit.

    The activation is the source constant of the trusted (range-base) copy of this module;
    no process environment or artifact header can change it. When the repository cannot prove
    the ancestry (shallow history, or a managed tree whose activation commit is missing) the
    selection fails closed instead of silently downgrading an applicable task to 1.4.2.
    """
    activation = CONTRACT_1_5_ACTIVATION
    if activation is None:
        return LEGACY_VERSION
    activation = sha(activation)
    if git_ok(repo, "merge-base", "--is-ancestor", activation, introduced_by):
        return CURRENT_VERSION
    shallow = git_ok(repo, "rev-parse", "--is-shallow-repository") and (
        git(repo, "rev-parse", "--is-shallow-repository") == "true"
    )
    require(not shallow, ACTIVATION_UNAVAILABLE)
    if object_type(repo, activation) != "commit":
        managed = git_ok(repo, "cat-file", "-e", f"{sha(introduced_by)}:{MANAGED_CONTRACT_PATH}")
        require(not managed, ACTIVATION_UNAVAILABLE)
    return LEGACY_VERSION


# ---------------------------------------------------------------- SPEC


def _check_headings(text: str) -> None:
    lines = text.splitlines()
    require(lines.count(DIRECTIVE_HEADING) == 1, "Missing or duplicated Execution Directive")
    start = lines.index(DIRECTIVE_HEADING)
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    require(any(item.strip() for item in body), "Empty Execution Directive")
    last = start
    for heading in REQUIRED_HEADINGS:
        require(lines.count(heading) == 1, f"Missing or duplicated heading: {heading}")
        position = lines.index(heading)
        require(position > last, f"Heading out of order: {heading}")
        last = position


def parse_gates(value: str) -> dict[str, str]:
    gates: dict[str, str] = {}
    for item in value.split(";"):
        match = _GATE.fullmatch(item.strip())
        require(match is not None, f"Gate needs a phase (name:pre|post): {item.strip()!r}")
        name, phase = match.groups()
        require(name not in gates, f"Duplicate gate: {name}")
        gates[name] = phase
    return gates


def spec_ids(text: str) -> list[str]:
    ids = [item.strip() for item in field(text, "Mandatory evidence IDs").split(";")]
    require(all(_ID.fullmatch(item) for item in ids), "Invalid evidence IDs")
    require(len(set(ids)) == len(ids), "Duplicate evidence IDs")
    return ids


def expected_exits(text: str) -> dict[str, int | None]:
    """Per mandatory ID: declared expected exit code, or None when an oracle is declared."""
    ids = spec_ids(text)
    rows: dict[str, str] = {}
    for item, rest in _ROW.findall(text):
        require(item not in rows, f"Duplicate requirement/checkpoint row: {item}")
        rows[item] = rest
    require(set(rows) == set(ids), "Requirement/checkpoint rows must match mandatory evidence IDs")
    result: dict[str, int | None] = {}
    for item in ids:
        require(len(_SOURCE.findall(rows[item])) == 1, f"{item}: needs one 'Source:' reference")
        exits, oracle = _EXPECT_EXIT.findall(rows[item]), bool(_ORACLE.search(rows[item]))
        require(
            len(exits) <= 1 and (len(exits) == 1 or oracle), f"{item}: needs one 'Expected exit: N' or an 'Oracle:'"
        )
        result[item] = int(exits[0]) if exits else None
        require(result[item] != HARNESS_REJECT_EXIT, f"{item}: exit 125 cannot be expected")
    return result


def _identity_section(text: str) -> str:
    start = text.find(REQUIRED_HEADINGS[0])
    end = text.find(REQUIRED_HEADINGS[1])
    return text[start:end] if start >= 0 and end > start else ""


def _check_identity_shas(repo: Path | None, text: str) -> None:
    section = _identity_section(text)
    require(not _SHORT_SHA.search(section), "Short SHA in identity section")
    if repo is None:
        return
    for value in sorted(set(_FULL_SHA_TOKEN.findall(section))):
        require(object_type(repo, value) in {"commit", "tree"}, f"Unknown SHA {value}")


def _check_baseline(repo: Path | None, text: str, strict: bool) -> None:
    values = re.findall(r"^-\s+Product baseline:\s*([^\r\n]+)\r?$", text, re.M)
    if not values and not strict:
        return
    require(len(values) == 1, "Expected exactly one Product baseline field")
    parts = [item.strip() for item in values[0].split("/")]
    if not strict:
        parts = [item.rstrip(".") for item in parts]  # Legacy SPECs end the field with a period.
    require(len(parts) == 2 and all(SHA.fullmatch(p) for p in parts), "Baseline must be full SHA / tree")
    if repo is None:
        return
    commit, tree = parts
    if not strict and object_type(repo, commit) is None:
        return  # Historical SPEC may cite commits that are not in this clone.
    require(object_type(repo, commit) == "commit", "Baseline is not a known commit")
    require(git(repo, "rev-parse", f"{commit}^{{tree}}") == tree, "Baseline tree mismatch")


def validate_spec(repo: Path | None, text: str, version: str) -> None:
    """Validate a SPEC under the contract chosen by contract_for (never by its own header)."""
    _check_headings(text)
    header = template_version(text)
    if version == LEGACY_VERSION:
        require(header != CURRENT_VERSION, "Artifact declares a contract it was not admitted under")
        _check_baseline(repo, text, strict=False)
        return
    require(version == CURRENT_VERSION, "Unknown contract version")
    require(header == CURRENT_VERSION, f"Template version must be {CURRENT_VERSION}")
    require(field(text, "Publication mode") in PUBLICATION_MODES, "Invalid publication mode")
    _check_identity_shas(repo, text)
    _check_baseline(repo, text, strict=True)
    expected_exits(text)
    require(bool(parse_gates(field(text, "Mandatory gates"))), "No mandatory gates")
    require(nonempty(field(text, "Acceptance record")), "Acceptance record must name a domain register row")
    new_files = split_fields(field(text, "New files"))
    scope = split_fields(field(text, "Product write paths"))
    require(new_files <= scope, "New files must be listed in Product write paths")
    if field(text, "Publication mode") == "REPORT_ONLY":
        require(not scope, "REPORT_ONLY requires Product write paths NONE")


# ---------------------------------------------------------------- REPORT


def report_status(text: str) -> str:
    status = field(text, "Status")
    require(status in REPORT_STATUSES, "Invalid report status")
    return status


def parse_receipt(text: str) -> dict[str, Any]:
    blocks = _RECEIPT.findall(text)
    require(len(blocks) == 1, "Expected one structured receipt")
    data = json.loads(blocks[0])
    require(isinstance(data, dict), "Receipt must be an object")
    return data


def check_witnesses(items: Any, required: set[str], exits: dict[str, int | None], complete: bool) -> None:
    require(isinstance(items, dict), "Witnesses must be an object")
    if complete:
        require(set(items) == required, "Missing or unexpected witness IDs")
    else:
        require(set(items) <= required, "Unexpected witness IDs")
    for key, item in items.items():
        require(isinstance(item, dict), f"{key}: witness must be an object")
        status = item.get("status")
        require(status in ITEM_STATUSES, f"{key}: invalid witness status")
        require(not complete or status == "PASS", f"{key}: COMPLETE requires PASS witness")
        code = item.get("exit_code")
        if status in {"PASS", "FAIL"} or code is not None:
            require(type(code) is int, f"{key}: missing exit code")
        if status != "PASS":
            continue  # Truthful non-PASS data is preserved as recorded.
        require(code != HARNESS_REJECT_EXIT, f"{key}: exit 125 is a rejected checkout, not a witness")
        want = exits.get(key)
        require(want is None or code == want, f"{key}: unexpected exit {code}, declared {want}")
        for name in ("command", "observed", "evidence"):
            require(nonempty(item.get(name)), f"{key}: missing concrete {name}")


def check_verifier(data: dict[str, Any], exits: dict[str, int | None]) -> None:
    """1.5 COMPLETE: a fresh verifier session replayed every R/CP on the same candidate and tree."""
    verifier = data.get("verifier")
    require(isinstance(verifier, dict), "Missing independent verifier envelope")
    executor_id = data.get("executor_session")
    require(
        nonempty(executor_id)
        and nonempty(verifier.get("session_id"))
        and nonempty(verifier.get("request_id"))
        and verifier["session_id"] != executor_id,
        "Missing or non-distinct verifier identity",
    )
    result = verifier.get("result")
    if isinstance(result, str):
        result = json.loads(result)
    require(isinstance(result, dict) and result.get("verdict") == "PASS", "Verifier did not return PASS")
    for key in ("spec_commit", "candidate", "tree"):
        require(result.get(key) == data[key], f"Verifier {key} mismatch")
    check_witnesses(result.get("witnesses"), set(exits), exits, True)


def check_gates(items: Any, spec_gates: dict[str, str], status: str) -> None:
    require(isinstance(items, dict), "Gates must be an object")
    complete = status == "COMPLETE"
    if complete:
        require(set(items) == set(spec_gates), "Missing or unexpected mandatory gates")
    else:
        require(set(items) <= set(spec_gates), "Unexpected gates")
    for key, gate in items.items():
        require(isinstance(gate, dict) and gate.get("status") in ITEM_STATUSES, f"{key}: invalid gate")
        state = gate["status"]
        if state == "PASS":
            require(nonempty(gate.get("evidence")), f"{key}: gate PASS without evidence")
        if complete:
            allowed = {"PASS"} if spec_gates[key] == "pre" else {"PASS", "PENDING"}
            require(state in allowed, f"{key}: {spec_gates[key]} gate is {state} in a COMPLETE report")


def validate_report(spec_text: str, report_text: str, version: str) -> dict[str, Any] | None:
    """Git-independent report rules for EVERY status. Returns the receipt (1.5) or None (legacy)."""
    status = report_status(report_text)
    header = template_version(report_text)
    if version == LEGACY_VERSION:
        require(header != CURRENT_VERSION, "Artifact declares a contract it was not admitted under")
        if status == "COMPLETE":
            parse_receipt(report_text)
        return None
    require(header == CURRENT_VERSION, f"Template version must be {CURRENT_VERSION}")
    data = parse_receipt(report_text)  # Every status carries identity.
    for key in ("spec_commit", "candidate", "tree"):
        sha(data.get(key))
    complete = status == "COMPLETE"
    exits = expected_exits(spec_text)
    check_witnesses(data.get("witnesses", {}), set(exits), exits, complete)
    check_gates(data.get("gates", {}), parse_gates(field(spec_text, "Mandatory gates")), status)
    if complete:
        check_verifier(data, exits)
    return data
