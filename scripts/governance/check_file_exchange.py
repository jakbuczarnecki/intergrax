#!/usr/bin/env python3
"""Small, dependency-free File Exchange evidence consistency check; not certification."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_file_exchange_contract():
    """Load the contract that sits next to this file.

    A trusted copy extracted from a range base must judge with the contract of that same base,
    never with whatever ``scripts.governance`` package the host (often the candidate) provides.
    The package import is used only when this file is that package's own checker.
    """
    here = Path(__file__).resolve().parent
    path = here / "file_exchange_contract.py"
    if here.name == "governance" and here.parent.name == "scripts":
        try:
            from scripts.governance import file_exchange_contract as mod

            if Path(mod.__file__).resolve() == path:
                return mod
        except ModuleNotFoundError:
            pass
    spec = importlib.util.spec_from_file_location("igx_fx_trusted_contract", path)
    if spec is None or spec.loader is None:
        raise ImportError("file_exchange_contract unavailable")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fxc = _load_file_exchange_contract()

_REPORT = fxc.REPORT_PATH
git, require, field, split_fields, sha, nonempty = (
    fxc.git,
    fxc.require,
    fxc.field,
    fxc.split_fields,
    fxc.sha,
    fxc.nonempty,
)


def ancestor(repo: Path, older: str, newer: str) -> None:
    require(
        subprocess.run(
            [*fxc._GIT, str(repo), "merge-base", "--is-ancestor", older, newer],
            check=False,
        ).returncode
        == 0,
        f"{older} is not an ancestor of {newer}",
    )


def candidate(repo: Path, expected: str, tree: str) -> None:
    require(git(repo, "rev-parse", "HEAD") == sha(expected), "Wrong candidate SHA")
    require(git(repo, "rev-parse", "HEAD^{tree}") == sha(tree), "Wrong candidate tree")
    require(not git(repo, "status", "--porcelain", "--untracked-files=no"), "Dirty tracked checkout")


def witnesses(items: Any, required: set[str]) -> None:
    require(isinstance(items, dict) and set(items) == required, "Missing or unexpected witness IDs")
    for key, item in items.items():
        require(isinstance(item, dict) and item.get("status") == "PASS", f"{key}: witness not PASS")
        require(type(item.get("exit_code")) is int, f"{key}: missing exit code")
        for name in ("command", "observed", "evidence"):
            require(nonempty(item.get(name)), f"{key}: missing concrete {name}")


def _delivery(repo: Path, spec: str, data: dict[str, Any], final: str, tree: str) -> None:
    baseline, base_tree = (sha(item.strip()) for item in field(spec, "Product baseline").split("/"))
    require(git(repo, "rev-parse", f"{baseline}^{{tree}}") == base_tree, "Baseline tree mismatch")
    mode = field(spec, "Publication mode")
    require(mode in fxc.PUBLICATION_MODES, "Invalid publication mode")
    product_commits = data.get("product_commits")
    require(isinstance(product_commits, list), "Missing product commit list")
    if mode == "REPORT_ONLY":
        require(final == baseline and tree == base_tree, "Report-only qualification substituted a candidate")
        require(not product_commits, "Report-only task cannot claim product commits")
    else:
        ancestor(repo, baseline, final)
        require(bool(product_commits), "Implementation requires actual product commits")
        scope = split_fields(field(spec, "Product write paths"))
        changed = set()
        for item in product_commits:
            product_commit = sha(item)
            parents = git(repo, "rev-list", "--parents", "-n", "1", product_commit).split()
            require(len(parents) == 2, "Product commit must have one parent")
            ancestor(repo, baseline, parents[1])
            ancestor(repo, product_commit, final)
            changed.update(git(repo, "diff", "--name-only", parents[1], product_commit).splitlines())
        require(bool(changed) and changed <= scope, "Missing or out-of-scope product delta")
        require(
            bool(git(repo, "diff", "--name-only", baseline, final, "--", *sorted(changed))),
            "No delivered product delta on final candidate",
        )


def _verifier(data: dict[str, Any], check: Any) -> None:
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
    check(result.get("witnesses"))


def _check_current(repo: Path, spec: str, report: str, spec_commit: str, report_commit: str) -> None:
    """Contract 1.5: identity is checked for every status; delivery only for COMPLETE."""
    fxc.validate_spec(repo, spec, fxc.CURRENT_VERSION)
    data = fxc.validate_report(spec, report, fxc.CURRENT_VERSION)
    require(data is not None, "Missing receipt")
    status = field(report, "Status")
    require(data["spec_commit"] == spec_commit, "Wrong SPEC commit")
    final, tree = sha(data["candidate"]), sha(data["tree"])
    require(fxc.git_ok(repo, "rev-parse", "--verify", "-q", f"{final}^{{commit}}"), "Unknown candidate commit")
    require(git(repo, "rev-parse", f"{final}^{{tree}}") == tree, "Candidate tree mismatch")
    ancestor(repo, final, report_commit)
    if status != "COMPLETE":
        return
    _delivery(repo, spec, data, final, tree)
    exits = fxc.expected_exits(spec)
    _verifier(data, lambda items: fxc.check_witnesses(items, set(exits), exits, True))


def check_report(repo: Path, report_path: str, report_commit: str) -> None:
    require(
        bool(_REPORT.fullmatch(report_path)) and fxc.artifact_path_valid(report_path, repo),
        "Invalid coordination report path",
    )
    report_commit = sha(report_commit)
    spec_path = report_path.removesuffix("REPORT.md") + "SPEC.md"
    history = git(repo, "log", "--format=%H", report_commit, "--", spec_path).splitlines()
    require(len(history) == 1, "Missing or changed immutable SPEC")
    spec_commit = history[0]
    spec = git(repo, "show", f"{spec_commit}:{spec_path}")
    version = fxc.contract_for(repo, spec_commit)
    header = fxc.template_version(spec)
    if version == fxc.LEGACY_VERSION:
        require(header != fxc.CURRENT_VERSION, "SPEC declares contract 1.5 without activation ancestry")
        if header != fxc.LEGACY_VERSION:
            return  # Historical contracts are not rewritten.
    report = git(repo, "show", f"{report_commit}:{report_path}")
    require(
        git(repo, "log", "--format=%H", report_commit, "--", report_path).splitlines() == [report_commit],
        "Expected the immutable report publication commit",
    )
    if version == fxc.CURRENT_VERSION:
        _check_current(repo, spec, report, spec_commit, report_commit)
        return
    require(
        fxc.template_version(report) != fxc.CURRENT_VERSION, "Report declares contract 1.5 without activation ancestry"
    )
    status = field(report, "Status")
    require(status in {"COMPLETE", "PARTIAL", "BLOCKED", "FAILED"}, "Invalid report status")
    if status != "COMPLETE":
        return  # Truthful failure reports must remain transportable.
    blocks = re.findall(r"<!-- FILE_EXCHANGE_RECEIPT -->\s*" + r"\x60{3}json\s*(.*?)\s*\x60{3}", report, re.S)
    require(len(blocks) == 1, "COMPLETE requires one structured receipt")
    data = json.loads(blocks[0])
    require(isinstance(data, dict), "Receipt must be an object")
    require(data.get("spec_commit") == spec_commit, "Wrong SPEC commit")
    final = sha(data.get("candidate"))
    tree = sha(data.get("tree"))
    require(git(repo, "rev-parse", f"{final}^{{tree}}") == tree, "Candidate tree mismatch")
    ancestor(repo, final, report_commit)
    _delivery(repo, spec, data, final, tree)
    required = split_fields(field(spec, "Mandatory evidence IDs"))
    require(bool(required) and all(re.fullmatch(r"(?:R|CP)[0-9]+", item) for item in required), "Invalid evidence IDs")
    declared = set(re.findall(r"^\|\s*(R[0-9]+)\s*\|", spec, re.M))
    require(declared <= required, "Requirement table missing from mandatory evidence IDs")
    witnesses(data.get("witnesses"), required)
    gates = data.get("gates")
    require(
        isinstance(gates, dict) and set(gates) == split_fields(field(spec, "Mandatory gates")),
        "Missing or unexpected mandatory gates",
    )
    for key, gate in gates.items():
        require(
            isinstance(gate, dict) and gate.get("status") == "PASS" and nonempty(gate.get("evidence")),
            f"{key}: mandatory gate not evidenced PASS",
        )
    _verifier(data, lambda items: witnesses(items, required))


def check_spec(repo: Path, spec_path: str, commit: str) -> None:
    """Validate a published SPEC under the contract selected by the trusted activation commit."""
    require(
        bool(fxc.SPEC_PATH.fullmatch(spec_path)) and fxc.artifact_path_valid(spec_path, repo),
        "Invalid coordination SPEC path",
    )
    commit = sha(commit)
    introduced = fxc.introducing_commit(repo, spec_path, commit)
    version = fxc.contract_for(repo, introduced)
    if version == fxc.CURRENT_VERSION:  # Legacy SPECs are not retroactively held to immutability here.
        history = git(repo, "log", "--format=%H", commit, "--", spec_path).splitlines()
        require(history == [introduced], "SPEC changed after publication")
    fxc.validate_spec(repo, git(repo, "show", f"{commit}:{spec_path}"), version)


ZERO_SHA = "0" * 40


def classify_range(repo: Path, base: str, tip: str) -> tuple[str, list[tuple[str, str]]]:
    """Classify ``base..tip`` by artifact type: EMPTY, SPEC, REPORT, PRODUCT or MIXED.

    Fails closed (ValueError) when either end is not a known commit or ``base`` is not an
    ancestor of ``tip`` (non fast-forward). Paths come from the real range diff.
    """
    base, tip = sha(base), sha(tip)
    require(base != ZERO_SHA and tip != ZERO_SHA, "Range ends must be real commits")
    for end in (base, tip):
        require(fxc.git_ok(repo, "rev-parse", "--verify", "-q", f"{end}^{{commit}}"), f"Unknown commit {end}")
    ancestor(repo, base, tip)
    raw = git(repo, "diff", "--name-status", "--no-renames", f"{base}..{tip}")
    entries = [(line.partition("\t")[0], line.partition("\t")[2]) for line in raw.splitlines() if line]
    kinds = set()
    for _, path in entries:
        if fxc.SPEC_PATH.fullmatch(path):
            kinds.add("SPEC")
        elif _REPORT.fullmatch(path):
            kinds.add("REPORT")
        else:
            kinds.add("PRODUCT")
    if not kinds:
        return "EMPTY", entries
    return (kinds.pop() if len(kinds) == 1 else "MIXED"), entries


def _product_paths(entries: list[tuple[str, str]]) -> set[str]:
    return {path for _, path in entries if not fxc.SPEC_PATH.fullmatch(path) and not _REPORT.fullmatch(path)}


def _spec_requires_independent_prepass(spec_text: str) -> bool:
    gates = fxc.parse_gates(fxc.field(spec_text, "Mandatory gates"))
    return gates.get("independent-pass") == "pre"


def _immutable_spec_commit(repo: Path, spec_path: str, tip: str) -> str:
    history = git(repo, "log", "--format=%H", tip, "--", spec_path).splitlines()
    require(len(history) == 1, f"Ambiguous or changed SPEC history for {spec_path}")
    return sha(history[0])


_TASK_ID = re.compile(r"\b([A-Z]{2,4})-([0-9]{4})\b")
_LEADING_TASK_ID = re.compile(r"([A-Z]{2,4})-([0-9]{4})(?![0-9A-Za-z_-])")


def domain_prefix(domain: str) -> str:
    """Deterministic task-ID prefix derived from the domain slug alone (no per-domain table).

    Initials of the hyphen-separated words; a single-word slug uses its first letter twice.
    """
    parts = [p for p in domain.split("-") if p]
    prefix = (parts[0][0] * 2 if len(parts) == 1 else "".join(p[0] for p in parts)).upper() if parts else ""
    require(
        bool(re.fullmatch(r"[A-Z]{2,4}", prefix)),
        f"Domain {domain!r} derives task-ID prefix {prefix!r} that does not match [A-Z]{{2,4}}",
    )
    return prefix


def validate_domain_prefixes(root: Path) -> dict[str, str]:
    """Prefix per existing domain; fails closed when a prefix is invalid or two domains derive the same one."""
    seen: dict[str, str] = {}
    for domain in fxc.domains(root):
        prefix = domain_prefix(domain)
        require(
            prefix not in seen, f"Domains {seen.get(prefix)!r} and {domain!r} derive the same task-ID prefix {prefix}"
        )
        seen[prefix] = domain
    return {domain: prefix for prefix, domain in seen.items()}


def spec_task_id(spec_path: str) -> str:
    _, domain, directory, _ = spec_path.split("/")
    return f"{domain_prefix(domain)}-{directory.split('-', 1)[0]}"


def _declared_predecessor(spec_text: str) -> str | None:
    """Task ID that leads the single Predecessor field (the task it supersedes), else None.

    Published SPECs follow the ID with prose (``EC-0006, coordination/... @ <sha>``); only a
    leading, delimited task ID counts.
    """
    values = re.findall(r"^-\s+Predecessor:[ \t]*([^\r\n]+?)[ \t]*\r?$", spec_text, re.M)
    if len(values) != 1:
        return None
    found = _LEADING_TASK_ID.match(values[0])
    return f"{found.group(1)}-{found.group(2)}" if found else None


def _published_in(repo: Path, path: str, base: str) -> str | None:
    """Introducing commit of an immutable artifact published in ``base`` history, else None."""
    history = git(repo, "log", "--format=%H", base, "--", path).splitlines()
    return sha(history[0]) if len(history) == 1 else None


def _admission_contract(repo: Path, path: str, introduced: str) -> str:
    """Contract of a published SPEC for T13 admission; a legacy SPEC must predate activation.

    Ancestry alone is pusher-controlled: a merge can introduce a SPEC through a side parent cut
    before activation. A SPEC judged 1.4.2 therefore must already exist in the activation tree.
    """
    version = fxc.contract_for(repo, introduced)
    activation = fxc.CONTRACT_1_5_ACTIVATION
    if version == fxc.LEGACY_VERSION and activation and fxc.object_type(repo, activation) == "commit":
        require(
            fxc.git_ok(repo, "cat-file", "-e", f"{fxc.sha(activation)}:{path}"),
            f"Legacy File Exchange SPEC {path} was not published before contract 1.5 activation",
        )
    return version


def _valid_successor(repo: Path, path: str, introduced: str) -> str | None:
    """Task ID superseded by a valid product-writing SPEC, else None."""
    text = git(repo, "show", f"{introduced}:{path}")
    try:
        fxc.validate_spec(repo, text, _admission_contract(repo, path, introduced))
        mode = fxc.field(text, "Publication mode")
    except ValueError:
        return None
    if mode not in fxc.PRODUCT_WRITING_MODES:
        return None
    return _declared_predecessor(text)


def closed_spec_paths(repo: Path, base: str, spec_paths: list[str]) -> set[str]:
    """SPECs that can no longer admit product, judged only from artifacts already published in ``base``.

    Completed: its REPORT is immutable in ``base`` history, passes ``check_report`` and is
    COMPLETE (PARTIAL/BLOCKED/FAILED reports are truthful but leave the task binding).
    Superseded: a valid product-writing SPEC published in ``base`` after it names exactly its task ID
    as Predecessor. A task ID shared by several SPEC directories is never closed by supersession.
    Anything unproven keeps the SPEC binding, which fails closed (ambiguity or missing evidence).
    """
    base = sha(base)
    validate_domain_prefixes(repo)
    closed: set[str] = set()
    introduced: dict[str, str] = {}
    for path in spec_paths:
        commit = _published_in(repo, path, base)
        if commit:
            introduced[path] = commit
        report_path = path[: -len("SPEC.md")] + "REPORT.md"
        report_commit = _published_in(repo, report_path, base)
        if not report_commit:
            continue
        try:
            check_report(repo, report_path, report_commit)
            status = fxc.field(git(repo, "show", f"{report_commit}:{report_path}"), "Status")
        except (ValueError, subprocess.CalledProcessError, json.JSONDecodeError):
            continue
        if status == "COMPLETE":
            closed.add(path)
    by_id: dict[str, list[str]] = {}
    for path in spec_paths:
        by_id.setdefault(spec_task_id(path), []).append(path)
    for path, commit in introduced.items():
        predecessor = _valid_successor(repo, path, commit)
        targets = by_id.get(predecessor or "", [])
        if predecessor == spec_task_id(path) or len(targets) != 1 or targets[0] not in introduced:
            continue
        older = introduced[targets[0]]
        if older != commit and fxc.git_ok(repo, "merge-base", "--is-ancestor", older, commit):
            closed.add(targets[0])
    return closed


def _base_spec_scope(spec_text: str) -> set[str] | None:
    """Declared product write scope of a SPEC text, or None when the field is unreadable."""
    try:
        return fxc.split_fields(fxc.field(spec_text, "Product write paths"))
    except ValueError:
        return None


def bound_file_exchange_product_tasks(
    repo: Path, base: str, tip: str, product_paths: set[str]
) -> list[tuple[str, str, str, str]]:
    """Active SPECs published in ``base`` whose write scope intersects ``product_paths``.

    Returns ``(spec_path, spec_commit, spec_text, contract_version)``. Everything is judged from
    ``base`` history, so candidate commits (edits, reverts, new artifacts) cannot alter which
    task binds. Completed and superseded SPECs never bind; a SPEC is judged under the contract
    its introducing commit selects. A SPEC that may touch the change but cannot be proven
    immutable and valid fails closed instead of silently dropping out.
    """
    if not product_paths:
        return []
    matches: list[tuple[str, str, str, str]] = []
    base, tip = sha(base), sha(tip)
    names = git(repo, "ls-tree", "-r", "--name-only", base, "coordination").splitlines()
    specs = [path for path in names if fxc.SPEC_PATH.fullmatch(path)]
    closed = closed_spec_paths(repo, base, specs)
    for spec_path in specs:
        if spec_path in closed:
            continue
        current = git(repo, "show", f"{base}:{spec_path}")
        declared = _base_spec_scope(current)
        if fxc.template_version(current) not in {fxc.LEGACY_VERSION, fxc.CURRENT_VERSION}:
            # Historical contracts (published before 1.5 activation, without a 1.4.2 header) never bind,
            # as check_report already treats them. After activation such a SPEC is invalid: fail closed
            # whenever it could touch this publication.
            if declared is not None and not declared & product_paths:
                continue
            first = _published_in(repo, spec_path, base)
            try:
                historical = first is not None and _admission_contract(repo, spec_path, first) == fxc.LEGACY_VERSION
            except ValueError:
                historical = False
            require(historical, f"Unverifiable File Exchange SPEC {spec_path} may bind this publication")
            continue
        require(declared is not None, f"Unreadable write scope in File Exchange SPEC {spec_path}")
        if not declared & product_paths:
            continue
        introduced = _published_in(repo, spec_path, base)
        require(introduced is not None, f"Ambiguous or changed SPEC history for {spec_path}")
        version = _admission_contract(repo, spec_path, introduced)  # fails closed on unprovable activation
        spec_text = git(repo, "show", f"{introduced}:{spec_path}")
        try:
            fxc.validate_spec(repo, spec_text, version)
            mode = fxc.field(spec_text, "Publication mode")
            scope = fxc.split_fields(fxc.field(spec_text, "Product write paths"))
        except ValueError as exc:
            require(False, f"Unverifiable File Exchange SPEC {spec_path} may bind this publication: {exc}")
            raise
        if mode not in fxc.PRODUCT_WRITING_MODES or not scope & product_paths:
            continue
        matches.append((spec_path, introduced, spec_text, version))
    return matches


def _current_tasks_touching(repo: Path, base: str, product_paths: set[str]) -> list[str]:
    """Contract-1.5 SPECs in ``base`` (open or closed) whose write scope intersects ``product_paths``."""
    names = git(repo, "ls-tree", "-r", "--name-only", base, "coordination").splitlines()
    touching = []
    for spec_path in (path for path in names if fxc.SPEC_PATH.fullmatch(path)):
        text = git(repo, "show", f"{base}:{spec_path}")
        if fxc.template_version(text) != fxc.CURRENT_VERSION:
            continue
        scope = _base_spec_scope(text)
        if scope is None or scope & product_paths:
            touching.append(spec_path)
    return touching


def prepublication_receipt_path(repo: Path, spec_commit: str) -> Path:
    return repo / ".tmp" / "file_exchange" / "prepublication" / f"{sha(spec_commit)}.json"


def check_product_prepublication_independent_pass(
    repo: Path, base: str, tip: str, entries: list[tuple[str, str]], kind: str
) -> None:
    """T13 (local routes): require verifier evidence before a bound File Exchange product push.

    Exactly one active SPEC may intersect the product paths, and it must cover all of them. A
    bound legacy (1.4.2) task keeps its legacy route (that contract had no prepublication
    receipt) only while no 1.5 task scope overlaps it; a bound 1.5 task must declare
    ``independent-pass:pre`` and present exact verifier evidence. Paths outside any
    binding are admitted only when all are explicit SDD infrastructure, which classifies the
    range and does not authorize it: the downstream ticket gates still decide that.
    Operator server-side pushes may bypass local hooks; this is not remote GitHub enforcement.
    """
    if kind != "PRODUCT":
        return
    product_paths = _product_paths(entries)
    base = sha(base)
    tip = sha(tip)
    bindings = bound_file_exchange_product_tasks(repo, base, tip, product_paths)
    if not bindings:
        if fxc.paths_explicit_sdd_infrastructure(product_paths):
            return
        require(False, "Unbound File Exchange product publication")
        return
    require(len(bindings) == 1, "Ambiguous File Exchange product task binding")
    spec_path, spec_commit, spec_text, version = bindings[0]
    scope = fxc.split_fields(fxc.field(spec_text, "Product write paths"))
    require(product_paths <= scope, f"Product publication exceeds the write scope of {spec_path}")
    if version == fxc.LEGACY_VERSION:
        require(
            not _current_tasks_touching(repo, base, product_paths),
            f"Legacy route of {spec_path} overlaps a File Exchange 1.5 task scope",
        )
        return
    require(
        _spec_requires_independent_prepass(spec_text),
        "Bound File Exchange 1.5 product task does not declare independent-pass:pre",
    )
    tip_tree = sha(git(repo, "rev-parse", f"{tip}^{{tree}}"))
    path = prepublication_receipt_path(repo, spec_commit)
    require(path.is_file(), "Missing prepublication independent-pass evidence")
    raw = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(raw, dict), "Prepublication receipt must be an object")
    require(raw.get("spec_commit") == spec_commit, "Prepublication receipt SPEC commit mismatch")
    require(raw.get("spec_path") == spec_path, "Prepublication receipt SPEC path mismatch")
    require(raw.get("candidate") == tip, "Prepublication receipt candidate mismatch")
    require(raw.get("tree") == tip_tree, "Prepublication receipt tree mismatch")
    require(git(repo, "show", f"{spec_commit}:{spec_path}") == spec_text, "Published SPEC identity mismatch")
    fxc.check_verifier(raw, fxc.expected_exits(spec_text))


def product_prepublication_error_trusted(repo: Path, base: str, tip: str) -> str | None:
    """Delegate to runtime-neutral publication admission (trusted range base)."""
    try:
        from scripts.governance import file_exchange_publication_admission as fpa
    except ModuleNotFoundError:
        import file_exchange_publication_admission as fpa  # type: ignore[no-redef]
    host = Path(__file__).resolve().parents[2]
    return fpa.trusted_product_publication_admission_error(repo, base, tip, host_root=host)


def product_prepublication_error(repo: Path, base: str, tip: str) -> str | None:
    try:
        kind, entries = classify_range(repo, base, tip)
        check_product_prepublication_independent_pass(repo, base, tip, entries, kind)
        return None
    except ValueError as exc:
        return str(exc)


def check_range(repo: Path, base: str, tip: str, expect: str | None = None, reject_mixed: bool = True) -> str:
    """Validate the explicit development range ``base..tip``; return its artifact kind.

    No implicit upstream: the caller supplies both ends (the real ref update). Published
    SPEC/REPORT artifacts are immutable. With ``expect`` the range must be exactly that artifact type (no mixing).
    """
    kind, entries = classify_range(repo, base, tip)
    require(not (reject_mixed and kind == "MIXED"), "Range mixes File Exchange artifacts with other paths")
    if expect is not None:  # guards bind a route to one artifact type; MIXED never matches
        require(kind in {expect, "EMPTY"}, f"Range kind {kind} is not the expected {expect}")
    base, tip = sha(base), sha(tip)
    for status, path in entries:
        if fxc.SPEC_PATH.fullmatch(path):
            require(status == "A", "Published File Exchange SPECs are immutable")
            added = git(repo, "log", "--diff-filter=A", "--format=%H", f"{base}..{tip}", "--", path).splitlines()
            require(bool(added), f"No introducing commit in range for {path}")
            check_spec(repo, path, added[-1])
        elif _REPORT.fullmatch(path):
            require(status == "A", "Published File Exchange reports are immutable")
            publication = git(repo, "log", "-1", "--format=%H", tip, "--", path)
            check_report(repo, path, publication)
    check_product_prepublication_independent_pass(repo, base, tip, entries, kind)
    return kind


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("candidate", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--sha", required=True)
        cmd.add_argument("--tree", required=True)
        if action == "run":
            cmd.add_argument("command", nargs=argparse.REMAINDER)
    rpt = sub.add_parser("report")
    rpt.add_argument("path")
    rpt.add_argument("--commit", required=True)
    spc = sub.add_parser("spec")
    spc.add_argument("path")
    spc.add_argument("--commit", required=True)
    rng = sub.add_parser("range")
    rng.add_argument("--from", dest="base", required=True)
    rng.add_argument("--to", dest="tip", required=True)
    rng.add_argument("--expect", choices=("SPEC", "REPORT", "PRODUCT"))
    args = parser.parse_args()
    try:
        if args.action == "range":
            check_range(args.repo, args.base, args.tip, args.expect, reject_mixed=True)
        elif args.action == "spec":
            check_spec(args.repo, args.path, args.commit)
        elif args.action == "report":
            check_report(args.repo, args.path, args.commit)
        else:
            candidate(args.repo, args.sha, args.tree)
            if args.action == "run":
                command = args.command
                if command and command[0] == "--":
                    command = command[1:]
                require(bool(command), "Missing witness command")
                print(f"[candidate] {args.sha} / {args.tree}: {command!r}", flush=True)
                result = subprocess.run(command, cwd=args.repo, check=False)
                candidate(args.repo, args.sha, args.tree)
                print(f"[witness] exit={result.returncode}", flush=True)
                return result.returncode
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] File Exchange: {exc}", file=sys.stderr)
        # A negative behavior witness may legitimately return 1; never let a
        # rejected checkout masquerade as that expected witness exit.
        return 125 if args.action == "run" else 1
    print("[OK] File Exchange consistency check (not certification)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
