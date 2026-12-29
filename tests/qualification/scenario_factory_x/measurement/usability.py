# © Artur Czarnecki. All rights reserved.

"""M-9 from recorded questionnaires of participants. This module holds no data.

Input: one JSON document per round in the shape of ``UsabilityRound``. A facilitator who held the
sessions fills it in. No names or employer data: a participant is a code. A round played by independent
sessions (OD-SFX-26) says ``SIMULATED``, and every value taken from it carries that label.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .values import Metric, composite, measured, missing

PARTICIPANTS_PER_ROUND = 5


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class TaskObservation(_Strict):
    task_id: str = Field(min_length=1)
    completed: bool
    facilitator_help: bool


class Participant(_Strict):
    participant_code: str = Field(pattern=r"^P[0-9]{2,3}$")
    profile: Literal["RP-BU", "RP-ENG", "RP-APR"]
    consent_record_ref: str | None = Field(default=None, min_length=1)
    sus_answers: list[int] = Field(min_length=10, max_length=10)
    tasks: list[TaskObservation] = Field(min_length=1)

    @model_validator(mode="after")
    def _scale(self) -> Participant:
        if any(not 1 <= answer <= 5 for answer in self.sus_answers):
            raise ValueError("a SUS answer is between 1 and 5")
        return self


class UsabilityRound(_Strict):
    schema_version: Literal["sfx.usability_round.v1"]
    round: Literal[1, 2, 3]
    measurement_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    facilitator_ref: str = Field(min_length=1)
    participant_kind: Literal["REAL_PEOPLE", "SIMULATED"]
    participants: list[Participant]

    @model_validator(mode="after")
    def _unique(self) -> UsabilityRound:
        codes = [p.participant_code for p in self.participants]
        if len(set(codes)) != len(codes):
            raise ValueError("a participant appears once in a round")
        if self.participant_kind == "REAL_PEOPLE" and any(p.consent_record_ref is None for p in self.participants):
            raise ValueError("a person takes part only with a consent record")
        return self


def sus_score(answers: list[int]) -> float:
    """Standard SUS: odd items score answer-1, even items 5-answer, the sum times 2.5."""
    return sum(a - 1 if index % 2 == 0 else 5 - a for index, a in enumerate(answers)) * 2.5


def measure_usability(rounds: list[UsabilityRound]) -> tuple[Metric, ...]:
    if not rounds:
        reason = "no recorded questionnaire of a participant"
        return (missing("M-9.sus", "sus_points", reason), missing("M-9.task_success", "basis_points", reason))
    if len({r.round for r in rounds}) != len(rounds):
        raise ValueError("a round is recorded once")
    values: list[Metric] = []
    for current in sorted(rounds, key=lambda r: r.round):
        sus_id, task_id = f"M-9.sus.round{current.round}", f"M-9.task_success.round{current.round}"
        if len(current.participants) != PARTICIPANTS_PER_ROUND:
            reason = f"a round has {PARTICIPANTS_PER_ROUND} participants"
            values += [missing(sus_id, "sus_points", reason), missing(task_id, "basis_points", reason)]
            continue
        scores = [sus_score(p.sus_answers) for p in current.participants]
        tasks = [task for p in current.participants for task in p.tasks]
        label = f"participants:{current.participant_kind}"
        unaided = sum(task.completed and not task.facilitator_help for task in tasks)
        # MS-4: rounds are taken at their own SHA and are never pooled.
        values.append(
            composite(
                sus_id,
                "sus_points",
                {"n": len(scores), "mean": sum(scores) / len(scores), "scores": scores, "sha": current.measurement_sha},
                label,
            )
        )
        value = unaided * 10000 // len(tasks)
        values.append(measured(task_id, "basis_points", value, current.measurement_sha, label))
    return tuple(values)
