# © Artur Czarnecki. All rights reserved.

"""Refusals before a GEN run: reveal record, custody record, current seal, then the digest.

Records are JSON files written by people at the reveal; this module writes none of them.
The seal digest is SHA-256 of the bytes of the set file, as the seal record states it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SEAL_RECORD = "docs/project/maintainers/qualification/scenario_factory_x/SFX_GEN_SET_SEAL.md"
MIN_DOMAINS = 5


class GenRefused(RuntimeError):
    """The run does not start, and nothing after the failed check is read."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    seal_record_id: str = Field(min_length=1)
    digest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RevealRecord(_Record):
    schema_version: Literal["sfx.gen_reveal_record.v1"]
    factory_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    revealed_by: str = Field(min_length=1)
    revealed_at: str = Field(min_length=1)
    evaluator: str = Field(min_length=1)
    evaluator_did_not_implement: Literal[True]


class CustodyRecord(_Record):
    schema_version: Literal["sfx.gen_custody_record.v1"]
    custodian: str = Field(min_length=1)
    recorded_at: str = Field(min_length=1)


@dataclass(frozen=True)
class Seal:
    record_id: str
    digest_sha256: str


def load_record[R: _Record](path: Path, record_type: type[R], name: str) -> R:
    try:
        return record_type.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise GenRefused(f"no valid {name} record: {type(error).__name__}") from error


def current_seal(text: str) -> Seal:
    """Only the section of the current seal counts; a retired digest is never accepted."""
    _, marker, section = text.partition("\n## Current seal ")
    record = re.search(r"^\| Record ID \| `([^`]+)` \|", section, re.MULTILINE)
    digest = re.search(r"^\| Digest of `[^`]+` \| `([0-9a-f]{64})` \|", section, re.MULTILINE)
    if not marker or record is None or digest is None:
        raise GenRefused("the seal record states no current seal")
    return Seal(record.group(1), digest.group(1))


def require_same_seal(seal: Seal, *records: _Record) -> None:
    for record in records:
        if (record.seal_record_id, record.digest_sha256) != (seal.record_id, seal.digest_sha256):
            raise GenRefused("a reveal or custody record does not name the current seal")


@dataclass(frozen=True)
class Problem:
    problem_id: str
    domain: str
    body: bytes


def open_set(path: Path, seal: Seal) -> tuple[Problem, ...]:
    """Check the digest of the bytes before anything is parsed."""
    try:
        content = path.read_bytes()
    except OSError as error:
        raise GenRefused("the set cannot be read") from error
    if hashlib.sha256(content).hexdigest() != seal.digest_sha256:
        raise GenRefused("digest mismatch: the set is invalid and no result may be taken from it")
    try:
        items = json.loads(content)
        problems = tuple(
            Problem(
                str(item["id"]),
                str(item["domain"]),
                json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            )
            for item in items
            if item["problem_statement"]
        )
    except (ValueError, KeyError, TypeError) as error:
        raise GenRefused("the sealed bytes are not a list of problem objects") from error
    if len(problems) != len(items) or len({p.problem_id for p in problems}) != len(problems):
        raise GenRefused("a problem lacks a statement or an id is repeated")
    if len({p.domain for p in problems}) < MIN_DOMAINS:
        raise GenRefused(f"GEN-1 needs problems of at least {MIN_DOMAINS} different domains")
    return problems
