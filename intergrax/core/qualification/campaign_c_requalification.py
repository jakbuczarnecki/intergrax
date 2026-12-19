# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Campaign C change-impact gate and targeted replay (EC-16, with the EC-15 reuse rules).

The committed layer record classifies every certification layer at one revision. This module rejects an
incomplete record, states for the target revision whether each classification still rests on evidence,
and runs the targeted replays the record names. It accepts nothing: formal gates stay with their owner.

``REEXECUTED``             the layer's targeted replay ran to an exit code at the target revision.
``INVALIDATED``            product inputs changed since the record's revision.
``REVALIDATION_REQUIRED``  anything else: doubt revalidates. The record holds no environment, so a layer
                           is never reported as reused.

Usage::

    python -m intergrax.core.qualification.campaign_c_requalification --layers <layers.jsonl> [--replay]

Exit code 2: the record is rejected. Exit code 1: a replay did not pass. Exit code 0: otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

CAMPAIGN_C_LAYER_IDS: frozenset[str] = frozenset(
    {
        "TOOL-LIFE-X",
        "SKILL-X",
        "DIST-SCALE-X",
        "TENANT-X",
        "CONFIG-X",
        "GOV-X",
        "CTRL-X",
        "TRACE-X",
        "STATE-X",
        "DUP-X",
        "COMPAT-X",
        "EBH-5/6/7",
        "ROADMAP-REPLAY-X",
        "ENT-AUDIT-X",
        "IIAC",
        "MCP-SERVER-X",
        "PDC-X",
        "CODEOWNERS_DELTA",
    }
)

PRODUCT_INPUTS: tuple[str, ...] = (
    "intergrax/",
    "agents/",
    "applications/",
    "tests/",
    "scripts/",
    "pyproject.toml",
    "uv.lock",
    "pytest.ini",
)

_OWNER_GATE = re.compile(r"PT-Q\d{2}")
# A witness is handed to pytest as an argument, so it must be a plain test module path, never an option.
_WITNESS = re.compile(r"tests/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py")


class LayerImpact(StrEnum):
    NO_PRODUCT_DELTA = "NO_PRODUCT_DELTA"
    TARGETED_REPLAY = "TARGETED_REPLAY"
    FULL_REQUAL_REQUIRED = "FULL_REQUAL_REQUIRED"


class LayerDisposition(StrEnum):
    REEXECUTED = "REEXECUTED"
    INVALIDATED = "INVALIDATED"
    REVALIDATION_REQUIRED = "REVALIDATION_REQUIRED"


class CampaignRecordError(ValueError):
    """The layer record cannot support a classification of every campaign surface."""


@dataclass(frozen=True)
class CampaignLayer:
    layer_id: str
    impact: LayerImpact
    owner_gate: str
    blocker: str
    recorded_revision: str
    witnesses: tuple[str, ...]


@dataclass(frozen=True)
class ReplayResult:
    revision: str
    witnesses: tuple[str, ...]
    exit_code: int | None
    summary: str


@dataclass(frozen=True)
class LayerVerdict:
    layer_id: str
    impact: LayerImpact
    owner_gate: str
    disposition: LayerDisposition
    reason: str


def _text(row: Mapping[str, object], key: str, layer_id: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CampaignRecordError(f"{layer_id}: {key} is missing")
    return value.strip()


def _layer(row: Mapping[str, object]) -> CampaignLayer:
    layer_id = _text(row, "layer_id", "<row>")
    declared = _text(row, "drift_class", layer_id)
    try:
        impact = LayerImpact(declared)
    except ValueError:
        raise CampaignRecordError(f"{layer_id}: impact class {declared!r} is not a classification") from None
    owner_gate = _text(row, "af_close_node", layer_id)
    if not _OWNER_GATE.fullmatch(owner_gate):
        raise CampaignRecordError(f"{layer_id}: owner gate {owner_gate!r} is not a PT-Q gate")
    raw = row.get("required_targeted_witness") or []
    if not isinstance(raw, list) or not all(isinstance(item, str) and _WITNESS.fullmatch(item) for item in raw):
        raise CampaignRecordError(f"{layer_id}: witnesses must be test module paths under tests/")
    if impact is LayerImpact.TARGETED_REPLAY and not raw:
        raise CampaignRecordError(f"{layer_id}: TARGETED_REPLAY names no witness")
    return CampaignLayer(
        layer_id=layer_id,
        impact=impact,
        owner_gate=owner_gate,
        blocker=_text(row, "exact_formal_blocker", layer_id),
        recorded_revision=_text(row, "ec03_head_sha", layer_id),
        witnesses=tuple(raw),
    )


def parse_campaign_layers(text: str) -> tuple[CampaignLayer, ...]:
    """Parse the JSON-lines record; every campaign surface must appear exactly once."""
    layers = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise CampaignRecordError(f"unreadable record line: {error}") from None
        if not isinstance(row, dict):
            raise CampaignRecordError("record line is not an object")
        layers.append(_layer(row))
    names = [layer.layer_id for layer in layers]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    missing = sorted(CAMPAIGN_C_LAYER_IDS - set(names))
    unknown = sorted(set(names) - CAMPAIGN_C_LAYER_IDS)
    if duplicated or missing or unknown:
        raise CampaignRecordError(f"surfaces duplicated={duplicated} missing={missing} unknown={unknown}")
    return tuple(layers)


def judge_layer(
    layer: CampaignLayer,
    *,
    target_revision: str,
    changed: frozenset[str] | None,
    replay: ReplayResult | None,
) -> LayerVerdict:
    """``changed`` is the paths changed since the record, or ``None`` when the revisions cannot be compared."""

    def verdict(disposition: LayerDisposition, reason: str) -> LayerVerdict:
        return LayerVerdict(layer.layer_id, layer.impact, layer.owner_gate, disposition, reason)

    # A replay answers only a TARGETED_REPLAY layer; it never settles a full requalification.
    if replay is not None and layer.impact is LayerImpact.TARGETED_REPLAY:
        if replay.revision != target_revision or replay.witnesses != layer.witnesses:
            return verdict(LayerDisposition.REVALIDATION_REQUIRED, "replay is of another revision or witness set")
        if replay.exit_code is None:
            reason = f"replay ended without an exit code: {replay.summary}"
            return verdict(LayerDisposition.REVALIDATION_REQUIRED, reason)
        return verdict(LayerDisposition.REEXECUTED, f"exit code {replay.exit_code}: {replay.summary}")
    if changed is None:
        return verdict(LayerDisposition.REVALIDATION_REQUIRED, "record revision is not an ancestor of the target")
    inputs = [path for path in changed if any(path == item or path.startswith(item) for item in PRODUCT_INPUTS)]
    if inputs:
        return verdict(LayerDisposition.INVALIDATED, f"{len(inputs)} product input path(s) changed since the record")
    return verdict(LayerDisposition.REVALIDATION_REQUIRED, "the record holds no environment to compare")


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def changed_since(root: Path, revision: str, target: str) -> frozenset[str] | None:
    if _git(root, "merge-base", "--is-ancestor", revision, target).returncode != 0:
        return None
    diff = _git(root, "diff", "--name-only", "--no-renames", revision, target)
    return frozenset(diff.stdout.splitlines()) if diff.returncode == 0 else None


def _stop_process_tree(process: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    # A virtual-environment launcher starts the interpreter as a child, which outlives a kill of the launcher alone.
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_replay(root: Path, layer: CampaignLayer, revision: str, *, timeout: float) -> ReplayResult:
    absent = [path for path in layer.witnesses if not (root / path).is_file()]
    if absent:
        return ReplayResult(revision, layer.witnesses, None, f"witness absent: {', '.join(absent)}")
    # Output goes to a file: a surviving grandchild would keep a pipe open past the timeout.
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as stream:
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", *layer.witnesses, "-q"],
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_process_tree(process)
            return ReplayResult(revision, layer.witnesses, None, "TIMEOUT")
        stream.seek(0)
        lines = stream.read().strip().splitlines()
    return ReplayResult(revision, layer.witnesses, code, lines[-1] if lines else "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campaign C change-impact gate (EC-16).")
    parser.add_argument("--layers", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--replay", action="store_true", help="run the targeted replays at HEAD")
    parser.add_argument("--timeout", type=float, default=1200.0, help="seconds per layer replay")
    args = parser.parse_args(argv)

    try:
        layers = parse_campaign_layers(args.layers.read_text(encoding="utf-8-sig"))
    except (OSError, CampaignRecordError) as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 2
    head = _git(args.root, "rev-parse", "HEAD").stdout.strip()
    if args.replay and _git(args.root, "status", "--porcelain").stdout.strip():
        print("REJECTED: working tree differs from HEAD; a replay would not name a revision", file=sys.stderr)
        return 2

    replays: dict[str, ReplayResult] = {}
    if args.replay:
        for layer in layers:
            if layer.impact is LayerImpact.TARGETED_REPLAY:
                replays[layer.layer_id] = run_replay(args.root, layer, head, timeout=args.timeout)

    rows = []
    for layer in layers:
        judged = judge_layer(
            layer,
            target_revision=head,
            changed=changed_since(args.root, layer.recorded_revision, head),
            replay=replays.get(layer.layer_id),
        )
        rows.append(
            {
                "layer_id": judged.layer_id,
                "impact": judged.impact.value,
                "owner_gate": judged.owner_gate,
                "disposition": judged.disposition.value,
                "reason": judged.reason,
                "blocker": layer.blocker,
            }
        )
    print(json.dumps({"revision": head, "layers": rows}, indent=2))
    return 0 if all(replay.exit_code == 0 for replay in replays.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
