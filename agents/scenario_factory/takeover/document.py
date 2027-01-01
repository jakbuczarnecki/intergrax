# © Artur Czarnecki. All rights reserved.

"""Reads a markdown or plain text description into statements with their place in the text.

Only sections whose heading names a part of a business description are taken. Everything else is
reported as not taken with its line range, so nothing disappears silently: unrecognised sections,
fenced blocks, unfilled placeholders, and expected results (PASS, FAIL, guarantees, claims), which
must not reach a run that generates the scenario (HP-8).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

from .errors import TakeoverRefusalCode, TakeoverRefused

MAX_STATEMENT: Final = 2000
UNCLASSIFIED: Final = "unclassified"

_HEADINGS: Final[dict[str, str]] = {
    "real problem": "problem",
    "abstract": "problem",
    "the problem": "problem",
    "the risk": "problem",
    "the naive failure / trap": "problem",
    "problem": "problem",
    "business problem": "problem",
    "why it matters": "problem",
    "why it is difficult": "problem",
    "failure consequences": "problem",
    "naive / simple failure mode": "problem",
    "step-by-step story": "story",
    "adversarial conditions": "conditions",
    "adversarial challenge": "conditions",
    "objective": "objective",
    "goal": "objective",
    "goals": "objective",
    "who has the problem": "actors",
    "actors": "actors",
    "users": "actors",
    "roles": "actors",
    "inputs": "inputs",
    "scenario inputs": "inputs",
    "outputs": "outputs",
    "domain output": "outputs",
    "business rules": "business_rules",
    "rules": "business_rules",
    "desired behavior": "business_rules",
    "desired behaviour": "business_rules",
    "decision points": "decision_points",
    "approvals": "decision_points",
    "integrations": "integrations_required",
    "external systems": "integrations_required",
    "non functional": "non_functional",
    "non-functional requirements": "non_functional",
    "acceptance criteria": "acceptance_criteria",
}
_WITHHELD: Final = frozenset(
    {
        "pass",
        "fail",
        "pass / fail",
        "outcomes",
        "guarantees",
        "claim",
        "claims",
        "what the proof claims",
        "excluded claims",
        "expected results",
        "expected result",
    }
)
#: Sections about the platform and the build; their subsections are not taken either.
_BLOCKED: Final = frozenset({"intergrax fit", "gap decision", "proof build", "architecture"})
#: A sentence that says how a run is judged, wherever it stands.
_VERDICT: Final = re.compile(r"\b(?:PASS|FAIL)\b|(?i:falsifiable claim|\bexpected (?:results?|outcomes?)\b)")
_HEADING: Final = re.compile(r"(#{1,6})\s+(.*)")
_PREFIX: Final = re.compile(r"(?:[A-Z]|\d{1,3})[.)]\s+")
_BULLET: Final = re.compile(r"(?:[-*+]|\d{1,4}[.)])\s+")
_RULE: Final = re.compile(r"[-*_]{3,}$")
_SEPARATOR: Final = re.compile(r"[|:\s-]+$")
_PLACEHOLDERS: Final = ("to be qualified", "to be defined", "tbd", "not yet performed", "not started", "not performed")


@dataclass(frozen=True, slots=True)
class Block:
    group: str
    section: str
    text: str
    line_start: int
    line_end: int


@dataclass(frozen=True, slots=True)
class Skipped:
    reason: str
    line_start: int
    line_end: int


@dataclass(slots=True)
class Document:
    blocks: list[Block] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)

    def skip(self, reason: str, line: int) -> None:
        last = self.skipped[-1] if self.skipped else None
        if last is not None and last.reason == reason and line <= last.line_end + 2:
            self.skipped[-1] = Skipped(reason, last.line_start, line)
        else:
            self.skipped.append(Skipped(reason, line, line))


def _title(raw: str) -> str:
    text = _PREFIX.sub("", raw.strip(), count=1) if _PREFIX.match(raw.strip()) else raw.strip()
    return text.split("_(")[0].split(" (")[0].strip(" *_#:.").lower()


@dataclass(slots=True)
class _Reader:
    headed: bool
    document: Document = field(default_factory=Document)
    group: str | None = None
    section: str = ""
    reason: str = "UNRECOGNIZED_SECTION"
    closed_level: int = 7
    closed_reason: str = ""
    pending: list[tuple[int, str]] = field(default_factory=list)

    def heading(self, level: int, raw: str, number: int) -> None:
        self.flush()
        title = _title(raw)
        if level > self.closed_level:
            self.group, self.reason = None, self.closed_reason
            return
        self.closed_level = 7
        self.group, self.section, self.reason = _HEADINGS.get(title), title[:200], "UNRECOGNIZED_SECTION"
        if title in _WITHHELD or title in _BLOCKED or title.startswith("platform "):
            self.closed_reason = "EXPECTED_RESULT_WITHHELD" if title in _WITHHELD else "UNRECOGNIZED_SECTION"
            self.closed_level, self.group, self.reason = level, None, self.closed_reason

    def line(self, number: int, text: str) -> None:
        group = self.group if self.headed else UNCLASSIFIED
        if group is None:
            self.document.skip(self.reason, number)
            return
        if _BULLET.match(text) or text.startswith("|"):
            self.flush()
        self.pending.append((number, text))

    def flush(self) -> None:
        if not self.pending:
            return
        chunk: list[tuple[int, str]] = []
        size = 0
        for number, text in self.pending:
            cleaned = _BULLET.sub("", text, count=1) if _BULLET.match(text) else text
            cleaned = " | ".join(c.strip() for c in cleaned.strip("|").split("|")) if text.startswith("|") else cleaned
            if len(cleaned) > MAX_STATEMENT:
                raise TakeoverRefused(
                    TakeoverRefusalCode.TOO_LARGE,
                    f"line {number} is longer than {MAX_STATEMENT} characters; split it into shorter sentences",
                )
            if size + len(cleaned) + 1 > MAX_STATEMENT:
                self._emit(chunk)
                chunk, size = [], 0
            chunk.append((number, cleaned))
            size += len(cleaned) + 1
        self._emit(chunk)
        self.pending = []

    def _emit(self, chunk: list[tuple[int, str]]) -> None:
        text = " ".join(part for _, part in chunk if part).strip()
        if not text:
            return
        start, end = chunk[0][0], chunk[-1][0]
        if _is_unfilled(text):
            self.document.skip("PLACEHOLDER", start)
            return
        if _VERDICT.search(text):
            self.document.skip("EXPECTED_RESULT_WITHHELD", start)
            return
        group = self.group if self.headed and self.group is not None else UNCLASSIFIED
        self.document.blocks.append(Block(group, self.section, text, start, end))


def _is_unfilled(text: str) -> bool:
    """A placeholder, or template guidance: a block wholly in italics."""
    italic = text.startswith("_") and text.rstrip(".").endswith("_")
    return italic or text.strip(" _*.").lower().startswith(_PLACEHOLDERS)


def read_document(text: str) -> Document:
    lines = text.splitlines()
    reader = _Reader(headed=any(_HEADING.match(line) for line in lines))
    fence = ""
    in_comment = False
    front_matter = bool(lines) and lines[0].strip() == "---"
    for number, raw in enumerate(lines, 1):
        line = raw.strip().lstrip(">").strip()
        if front_matter:
            front_matter = number == 1 or line != "---"
        elif fence:
            reader.document.skip("FENCED_BLOCK", number)
            fence = "" if line.startswith(fence) else fence
        elif line.startswith(("```", "~~~")):
            reader.flush()
            fence = line[:3]
            reader.document.skip("FENCED_BLOCK", number)
        elif in_comment or line.startswith("<!--"):
            reader.flush()
            in_comment = "-->" not in line
        elif heading := _HEADING.match(line):
            reader.heading(len(heading.group(1)), heading.group(2), number)
        elif not line or _RULE.match(line) or (line.startswith("|") and _SEPARATOR.match(line)):
            reader.flush()
        elif line.startswith("|") and number < len(lines) and _is_separator(lines[number]):
            reader.flush()  # the header row of a table names columns and states nothing
        else:
            reader.line(number, line)
    reader.flush()
    return reader.document


def _is_separator(line: str) -> bool:
    text = line.strip()
    return text.startswith("|") and "-" in text and _SEPARATOR.match(text) is not None
