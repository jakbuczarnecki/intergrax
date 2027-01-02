# © Artur Czarnecki. All rights reserved.

"""Precision and recall of the rule pack on a labelled set its author did not label (SFP-S8-03).

A predicted loss is right when its kind and its set of records are those of a label. The amount is
compared separately. A rate with nothing under the line is not measured, never zero or one.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, get_args

from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.canonical import canonical_digest

from .case import load_case, read_bytes, read_json
from .errors import refused
from .outcome import LossKind, Outcome
from .pack import RULE_PACK_AUTHORS, RULE_PACK_ID, RULE_PACK_VERSION, evaluate, rule_pack_digest

NOT_MEASURED: Final = "not measured"
AMOUNT_TOLERANCE: Final = Decimal("0.01")
LOSS_KINDS: Final[tuple[str, ...]] = get_args(LossKind)
_CASE_NAME: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")

LossKey = tuple[str, str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class Score:
    labelled: int
    predicted: int
    right: int
    #: Right losses whose amount also agrees.
    amount_right: int

    @property
    def precision(self) -> Decimal | str:
        return _rate(self.right, self.predicted)

    @property
    def recall(self) -> Decimal | str:
        return _rate(self.right, self.labelled)


def _rate(part: int, whole: int) -> Decimal | str:
    return (Decimal(part) / Decimal(whole)).quantize(Decimal("0.0001")) if whole else NOT_MEASURED


@dataclass(frozen=True, slots=True)
class PackMeasurement:
    rule_pack_id: str
    rule_pack_version: str
    rule_pack_digest: str
    set_digest: str
    authored_by: str
    labelled_by: str
    cases: int
    by_kind: tuple[tuple[str, Score], ...]
    overall: Score
    #: Labelled undecided entries, and how many of them the pack also left undecided.
    undecided_labelled: int
    undecided_found: int
    #: Labelled undecided records that the pack counted as a loss; each is an error.
    undecided_counted_as_loss: int
    #: Records the pack left undecided that no label calls undecided: caution beyond the labels.
    undecided_unlabelled: int

    def score(self, kind: str) -> Score:
        return dict(self.by_kind)[kind]


def _names(value: object, place: str) -> frozenset[str]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise refused("bad_label", f"{place}: records is a list of record references")
    return frozenset(str(item) for item in value)


def _entries(value: object, place: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise refused("bad_label", f"{place}: a list of objects is expected")
    return [{str(k): v for k, v in item.items()} for item in value if isinstance(item, dict)]


def _amount(value: object, place: str) -> Decimal:
    try:
        found = Decimal(value) if isinstance(value, str) else None
    except InvalidOperation:
        found = None
    if found is None or not found.is_finite() or found <= 0:
        raise refused("bad_label", f"{place}: amount is a positive decimal written as text")
    return found


def _stated(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise refused("bad_set", f"set.json: {name} names who did it; without it independence is unknown")
    return value.strip()


def _refuse_own_labels(labelled_by: str, authors: Collection[str]) -> None:
    if labelled_by.casefold() in {author.casefold() for author in authors}:
        raise refused("own_labels", "the set was labelled by an author of the rule pack; have another label it")


def measure(directory: Path, *, authors: Collection[str] = RULE_PACK_AUTHORS) -> PackMeasurement:
    """Run the rule pack on every case of the set; ``authors`` may only add to the authors of the pack."""
    stated = read_json(directory / "set.json")
    if stated.get("format") != 1:
        raise refused("bad_set", "set.json: this reads format 1")
    authored_by = _stated(stated.get("authored_by"), "authored_by")
    labelled_by = _stated(stated.get("labelled_by"), "labelled_by")
    _refuse_own_labels(labelled_by, {*RULE_PACK_AUTHORS, *authors})
    names = stated.get("cases")
    if not isinstance(names, list) or not names:
        raise refused("bad_set", "set.json: cases lists at least one case directory")
    cases = [name for name in names if isinstance(name, str) and _CASE_NAME.fullmatch(name)]
    if len(cases) != len(names) or len(set(cases)) != len(cases):
        raise refused("bad_set", "set.json: every case is a plain directory name, each once")
    labelled: dict[LossKey, Decimal] = {}
    predicted: dict[LossKey, Decimal] = {}
    open_labels: list[tuple[str, frozenset[str]]] = []
    outcomes: dict[str, Outcome] = {}
    digests = [compute_sha256_content_digest(read_bytes(directory / "set.json"))]
    for name in cases:
        folder = directory / name
        if folder.is_symlink():
            raise refused("bad_set", f"{name}: a case directory is not a link")
        case = load_case(folder)
        labels = read_json(folder / "labels.json")
        digests.extend(case.digests[item] for item in sorted(case.digests))
        digests.append(compute_sha256_content_digest(read_bytes(folder / "labels.json")))
        place = f"{name}/labels.json"
        for entry in _entries(labels.get("losses"), place):
            kind = entry.get("kind")
            if not isinstance(kind, str) or kind not in LOSS_KINDS:
                raise refused("bad_label", f"{place}: kind is one of {', '.join(LOSS_KINDS)}")
            key = (name, kind, _names(entry.get("records"), place))
            if key in labelled:
                raise refused("bad_label", f"{place}: one loss is labelled twice")
            labelled[key] = _amount(entry.get("amount"), place)
        open_labels.extend((name, _names(e.get("records"), place)) for e in _entries(labels.get("undecided"), place))
        outcome = outcomes[name] = evaluate(case)
        for loss in outcome.losses:
            predicted[(name, loss.kind, frozenset(ref.text() for ref in loss.records))] = loss.amount
    return PackMeasurement(
        rule_pack_id=RULE_PACK_ID,
        rule_pack_version=RULE_PACK_VERSION,
        rule_pack_digest=rule_pack_digest(),
        set_digest=canonical_digest(digests),
        authored_by=authored_by,
        labelled_by=labelled_by,
        cases=len(cases),
        by_kind=tuple((kind, _score(kind, labelled, predicted)) for kind in LOSS_KINDS),
        overall=_score(None, labelled, predicted),
        undecided_labelled=len(open_labels),
        undecided_found=sum(
            any(records & {ref.text() for ref in item.records} for item in outcomes[name].undecided)
            for name, records in open_labels
        ),
        undecided_counted_as_loss=sum(
            any(key[0] == name and key[2] & records for key in predicted) for name, records in open_labels
        ),
        undecided_unlabelled=sum(
            len(
                {ref.text() for item in outcome.undecided for ref in item.records}
                - {record for case_name, records in open_labels if case_name == name for record in records}
            )
            for name, outcome in outcomes.items()
        ),
    )


def _score(kind: str | None, labelled: dict[LossKey, Decimal], predicted: dict[LossKey, Decimal]) -> Score:
    wanted = {key for key in labelled if kind in (None, key[1])}
    found = {key for key in predicted if kind in (None, key[1])}
    right = wanted & found
    agreed = sum(abs(labelled[key] - predicted[key]) <= AMOUNT_TOLERANCE for key in right)
    return Score(len(wanted), len(found), len(right), agreed)
