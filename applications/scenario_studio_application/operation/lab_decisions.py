# © Artur Czarnecki. All rights reserved.

"""TEST admission decisions of a LAB host, read from a file or directory the operator wrote.

The factory only reads: it issues, widens and renews no decision (HP-4). The path is read again at every
call, so a revocation takes effect at the next start. Whatever cannot be read completely refuses every
decision, because a part of the source could be the revocation. ``AdmissionGate`` judges what is read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from agents.scenario_factory.deployment import AdmissionDecisionView, DeploymentRefused
from pydantic import ValidationError

#: What every log line and the readiness answer say about these decisions.
TEST_NOTE = (
    "admission decisions of this host are TEST decisions read from the operator's file; LAB only, "
    "not a production admission"
)
MAX_DECISION_BYTES = 256 * 1024
MAX_DECISION_FILES = 100


def _refused(code: str, message: str) -> DeploymentRefused:
    return DeploymentRefused(f"sfx.deployment.{code}", message)


def _invalid(name: str, cause: str) -> DeploymentRefused:
    return _refused("decision_source_invalid", f"the TEST decision file {name} {cause}; correct it")


@dataclass(frozen=True, slots=True)
class FileTestDecisions:
    """``AdmissionDecisionSource`` over one JSON file, or the ``*.json`` files of one directory.

    A file holds one decision or a list of decisions.
    """

    path: Path

    def current(self, decision_id: str) -> AdmissionDecisionView | None:
        found: dict[str, AdmissionDecisionView] = {}
        for file in self._files():
            for decision in _read(file):
                if decision.decision_id in found:
                    raise _invalid(file.name, f"states decision {decision.decision_id} a second time")
                found[decision.decision_id] = decision
        return found.get(decision_id)

    def _files(self) -> tuple[Path, ...]:
        if self.path.is_dir():
            files = tuple(sorted(self.path.glob("*.json")))
            if len(files) > MAX_DECISION_FILES:
                raise _invalid(self.path.name, f"holds more than {MAX_DECISION_FILES} files")
            return files
        if self.path.is_file():
            return (self.path,)
        raise _refused(
            "decision_source_missing",
            "the TEST decision file or directory named by SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS is not there",
        )


def _read(file: Path) -> tuple[AdmissionDecisionView, ...]:
    try:
        with file.open("rb") as stream:
            content = stream.read(MAX_DECISION_BYTES + 1)
    except OSError:
        raise _invalid(file.name, "cannot be read") from None
    if len(content) > MAX_DECISION_BYTES:
        raise _invalid(file.name, f"is larger than {MAX_DECISION_BYTES} bytes")
    try:
        document = json.loads(content.decode("utf-8"))
        items = document if isinstance(document, list) else [document]
        return tuple(AdmissionDecisionView.model_validate_json(json.dumps(item)) for item in items)
    except ValidationError as error:
        first = error.errors()[0]
        where = "/".join(str(part) for part in first["loc"]) or "the document"
        raise _invalid(file.name, f"is not a decision at {where}: {first['type']}") from None
    except (ValueError, RecursionError):
        raise _invalid(file.name, "is not UTF-8 JSON") from None
