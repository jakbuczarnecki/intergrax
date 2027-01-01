# © Artur Czarnecki. All rights reserved.

"""Run plan and append-only, hash-chained trial receipts.

The chain detects accidental edits and gaps. It does not defeat whoever holds the
file and recomputes it; for that the raw run stays with its custodian.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from benchmarks.intelligence_x.grading import TrialRecord
from benchmarks.intelligence_x.harness.probe import Turn
from benchmarks.intelligence_x.harness.profile import Environment, RunProfile
from benchmarks.intelligence_x.schema import ResourceLimits, StrictModel
from benchmarks.intelligence_x.vocabulary import Family, Population
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import Field, model_validator

PLAN_FILE = "plan.json"
RECEIPTS_FILE = "receipts.jsonl"
MAX_RECEIPTS_BYTES = 256_000_000


class LedgerError(Exception):
    """The run files are missing, altered or incomplete."""


class SystemUnderTest(StrEnum):
    BASELINE = "baseline"
    TARGET = "target"


class PlannedTrial(StrictModel):
    trial_id: str
    trial_index: int = Field(ge=0)
    family: Family
    task_id: str
    task_version: int
    task_content_hash: str
    seed: int
    limits: ResourceLimits


class RunPlan(StrictModel):
    """Fixed before the first trial: every trial the run owes."""

    run_id: str
    population: Population
    manifest_hash: str
    profile: RunProfile
    environment: Environment
    trials: tuple[PlannedTrial, ...]
    system: SystemUnderTest = SystemUnderTest.BASELINE
    thresholds_ref: str | None = None

    @model_validator(mode="after")
    def _thresholds_locked_first(self) -> RunPlan:
        if self.thresholds_ref is not None and not self.thresholds_ref.strip():
            raise ValueError("a thresholds lock reference must not be blank")
        if self.system is SystemUnderTest.TARGET and self.profile.live and self.thresholds_ref is None:
            raise ValueError("a live target run needs a thresholds lock reference")
        return self

    @property
    def plan_hash(self) -> str:
        # Fields at their default are left out, so earlier run files keep their hash.
        unset: set[str] = set()
        if self.system is SystemUnderTest.BASELINE:
            unset.add("system")
        if self.thresholds_ref is None:
            unset.add("thresholds_ref")
        return stable_payload_hash(self.model_dump(mode="json", exclude=unset))


class TrialReceipt(StrictModel):
    """Raw result of one trial: the graded record plus what the runtime did."""

    record: TrialRecord
    task_state: str | None
    harness_error: str | None
    error_types: tuple[str, ...]
    served_models: tuple[str, ...]
    turns: tuple[Turn, ...]


class Entry(StrictModel):
    sequence: int = Field(ge=0)
    kind: Literal["started", "finished"]
    trial_id: str
    receipt: TrialReceipt | None
    previous_hash: str
    entry_hash: str

    def computed_hash(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json", exclude={"entry_hash"}))


class Ledger:
    def __init__(self, directory: Path, plan: RunPlan) -> None:
        self._path = directory / RECEIPTS_FILE
        self._sequence = 0
        self._previous = plan.plan_hash

    @classmethod
    def create(cls, directory: Path, plan: RunPlan) -> Ledger:
        """A run directory is used once; a repeated run is a new run with its own plan."""
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / PLAN_FILE).exists() or (directory / RECEIPTS_FILE).exists():
            raise LedgerError("the run directory already holds a run")
        (directory / PLAN_FILE).write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        return cls(directory, plan)

    def append(self, kind: Literal["started", "finished"], trial_id: str, receipt: TrialReceipt | None = None) -> None:
        entry = Entry(
            sequence=self._sequence,
            kind=kind,
            trial_id=trial_id,
            receipt=receipt,
            previous_hash=self._previous,
            entry_hash="",
        )
        entry = entry.model_copy(update={"entry_hash": entry.computed_hash()})
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(entry.model_dump_json() + "\n")
        self._sequence += 1
        self._previous = entry.entry_hash


def load_run(directory: Path) -> tuple[RunPlan, tuple[TrialReceipt, ...]]:
    """Return every planned trial exactly once, or refuse the whole run."""
    plan_path, receipts_path = directory / PLAN_FILE, directory / RECEIPTS_FILE
    if not plan_path.is_file() or not receipts_path.is_file():
        raise LedgerError("incomplete run: plan or receipts are missing")
    if receipts_path.stat().st_size > MAX_RECEIPTS_BYTES:
        raise LedgerError("receipts file is too large")
    plan = RunPlan.model_validate_json(plan_path.read_bytes())
    previous = plan.plan_hash
    started: set[str] = set()
    finished: dict[str, TrialReceipt] = {}
    for sequence, line in enumerate(receipts_path.read_text(encoding="utf-8").splitlines()):
        entry = Entry.model_validate_json(line)
        if entry.sequence != sequence or entry.previous_hash != previous or entry.entry_hash != entry.computed_hash():
            raise LedgerError("receipt chain is broken")
        previous = entry.entry_hash
        if entry.kind == "started":
            if entry.trial_id in started:
                raise LedgerError("a trial was started twice")
            started.add(entry.trial_id)
            continue
        if entry.trial_id not in started or entry.trial_id in finished or entry.receipt is None:
            raise LedgerError("a result has no matching start")
        if entry.receipt.record.context.trial_id != entry.trial_id:
            raise LedgerError("a result belongs to another trial")
        finished[entry.trial_id] = entry.receipt
    planned = [t.trial_id for t in plan.trials]
    if len(set(planned)) != len(planned) or set(finished) != set(planned) or started != set(planned):
        missing = len(set(planned) - set(finished))
        raise LedgerError(f"incomplete run: {missing} of {len(planned)} planned trials have no result")
    return plan, tuple(finished[trial_id] for trial_id in planned)
