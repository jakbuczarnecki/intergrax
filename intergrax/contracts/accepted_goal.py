# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Accepted goal of a single execution (IIS-W2-01): contract only.

An :class:`AcceptedGoal` is one immutable accepted revision: objective, typed success
criteria and references to what bounds the work. It grants no permission, holds no budget
and records no status, progress or completion. A durable Autonomous Work goal is a
different concept owned by ``intergrax.contracts.autonomous_work``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from typing import NewType, Protocol
from uuid import uuid4

from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.decision_verification import (
    VerificationStageKind,
    validate_verification_stage_kind,
)
from intergrax.contracts.structured_json_value import (
    StructuredJsonObject,
    StructuredJsonValue,
)

ACCEPTED_GOAL_SCHEMA_VERSION = 1

AcceptedGoalId = NewType("AcceptedGoalId", str)
GoalCriterionId = NewType("GoalCriterionId", str)

_GOAL_ID = re.compile(r"goal_[0-9a-f]{32}")
_CRITERION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@#-]{0,255}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class AcceptedGoalError(ValueError):
    """Base error of the accepted goal contract."""


class InvalidGoalFieldError(AcceptedGoalError):
    """A field has the wrong type or an ill-formed value."""


class MissingGoalFieldError(AcceptedGoalError):
    """A wire mapping lacks a required field."""


class UnknownGoalFieldError(AcceptedGoalError):
    """A wire mapping carries a field this schema does not define."""


class UnknownGoalSchemaVersionError(AcceptedGoalError):
    """The schema version is not supported."""


class GoalDigestMismatchError(AcceptedGoalError):
    """The declared digest does not match the decoded content."""


class DuplicateGoalCriterionError(AcceptedGoalError):
    """The same criterion is declared more than once."""


class ConflictingGoalCriteriaError(AcceptedGoalError):
    """Two criteria contradict each other on one identity or one statement."""


class MissingMandatoryCriterionError(AcceptedGoalError):
    """No success criterion is mandatory."""


class StaleGoalRevisionError(AcceptedGoalError):
    """The change was prepared against another revision."""


class GoalTenantMismatchError(AcceptedGoalError):
    """The change belongs to another tenant."""


class GoalIdentityMismatchError(AcceptedGoalError):
    """The change names another goal."""


class GoalCriteriaAuthorityRequiredError(AcceptedGoalError):
    """Success criteria change without an authority reference."""


class UnchangedGoalRevisionError(AcceptedGoalError):
    """The change does not alter any goal content."""


def mint_accepted_goal_id() -> AcceptedGoalId:
    return AcceptedGoalId(f"goal_{uuid4().hex}")


def validate_accepted_goal_id(value: str) -> AcceptedGoalId:
    return AcceptedGoalId(_require_match(value, _GOAL_ID, "goal_id"))


def validate_goal_criterion_id(value: str) -> GoalCriterionId:
    return GoalCriterionId(_require_match(value, _CRITERION_ID, "criterion_id"))


def _require_text(value: StructuredJsonValue, label: str) -> str:
    if type(value) is not str:
        raise InvalidGoalFieldError(f"{label} must be str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise InvalidGoalFieldError(f"{label} must be non-empty without surrounding whitespace")
    return value


def _require_match(value: StructuredJsonValue, pattern: re.Pattern[str], label: str) -> str:
    text = _require_text(value, label)
    if pattern.fullmatch(text) is None:
        raise InvalidGoalFieldError(f"{label} is not well-formed: {text!r}")
    return text


def _require_reference(value: StructuredJsonValue, label: str) -> str:
    return _require_match(value, _REFERENCE, label)


def _require_revision(value: StructuredJsonValue, label: str) -> int:
    if type(value) is not int or value < 1:
        raise InvalidGoalFieldError(f"{label} must be an int >= 1")
    return value


def _require_schema_version(value: StructuredJsonValue) -> int:
    if type(value) is not int or value != ACCEPTED_GOAL_SCHEMA_VERSION:
        raise UnknownGoalSchemaVersionError(f"unknown schema_version: {value!r}")
    return value


def _require_bool(value: StructuredJsonValue, label: str) -> bool:
    if type(value) is not bool:
        raise InvalidGoalFieldError(f"{label} must be bool")
    return value


def _require_utc(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise InvalidGoalFieldError(f"{label} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def _require_sequence[T](value: Sequence[T], label: str) -> tuple[T, ...]:
    if type(value) not in (tuple, list):
        raise InvalidGoalFieldError(f"{label} must be a list")
    return tuple(value)


def _require_distinct(items: tuple[str, ...], label: str) -> tuple[str, ...]:
    if len(set(items)) != len(items):
        raise InvalidGoalFieldError(f"{label} must not contain duplicates")
    return tuple(sorted(items))


def _text_set(value: Sequence[str], label: str) -> tuple[str, ...]:
    items = _require_sequence(value, label)
    return _require_distinct(tuple(_require_text(item, label) for item in items), label)


def _reference_set(value: Sequence[str], label: str) -> tuple[str, ...]:
    items = _require_sequence(value, label)
    return _require_distinct(tuple(_require_reference(item, label) for item in items), label)


@dataclass(frozen=True, slots=True)
class GoalSuccessCriterion:
    """One product-owned success criterion and how it is meant to be verified.

    ``verification_stage_kind`` and ``verification_ref`` name what Decision Verification
    may apply later. Nothing here verifies anything.
    """

    criterion_id: GoalCriterionId
    statement: str
    mandatory: bool
    verification_stage_kind: VerificationStageKind
    verification_ref: str
    evidence_expectation: str

    def __post_init__(self) -> None:
        validate_goal_criterion_id(self.criterion_id)
        _require_text(self.statement, "statement")
        _require_bool(self.mandatory, "mandatory")
        _require_text(self.verification_stage_kind, "verification_stage_kind")
        validate_verification_stage_kind(self.verification_stage_kind)
        _require_reference(self.verification_ref, "verification_ref")
        _require_text(self.evidence_expectation, "evidence_expectation")


def _statement_key(statement: str) -> str:
    return " ".join(statement.split()).casefold()


def _canonical_criteria(
    value: Sequence[GoalSuccessCriterion],
) -> tuple[GoalSuccessCriterion, ...]:
    """Sort criteria by id and reject duplicates and contradictions.

    Only structural contradiction is detected: one id with two contents, or one
    statement (ignoring case and spacing) under different terms. Contradiction of
    meaning between differently worded statements is not decidable here.
    """

    by_id: dict[str, GoalSuccessCriterion] = {}
    by_statement: dict[str, GoalSuccessCriterion] = {}
    for item in _require_sequence(value, "success_criteria"):
        if type(item) is not GoalSuccessCriterion:
            raise InvalidGoalFieldError("success_criteria must contain GoalSuccessCriterion")
        same_id = by_id.get(item.criterion_id)
        if same_id is not None:
            if same_id == item:
                raise DuplicateGoalCriterionError(f"criterion {item.criterion_id} is repeated")
            raise ConflictingGoalCriteriaError(f"criterion id {item.criterion_id} has two different contents")
        key = _statement_key(item.statement)
        same_statement = by_statement.get(key)
        if same_statement is not None:
            if _terms(same_statement) == _terms(item):
                raise DuplicateGoalCriterionError(
                    f"criteria {same_statement.criterion_id} and {item.criterion_id} are the same criterion"
                )
            raise ConflictingGoalCriteriaError(
                f"criteria {same_statement.criterion_id} and {item.criterion_id} "
                "state the same thing on different terms"
            )
        by_id[item.criterion_id] = item
        by_statement[key] = item
    if not any(item.mandatory for item in by_id.values()):
        raise MissingMandatoryCriterionError("at least one success criterion must be mandatory")
    return tuple(by_id[criterion_id] for criterion_id in sorted(by_id))


def _terms(criterion: GoalSuccessCriterion) -> tuple[bool, str, str, str]:
    return (
        criterion.mandatory,
        criterion.verification_stage_kind,
        criterion.verification_ref,
        criterion.evidence_expectation,
    )


@dataclass(frozen=True, slots=True)
class GoalRevisionRef:
    """Exact identity of one accepted revision."""

    goal_id: AcceptedGoalId
    revision: int
    digest: str

    def __post_init__(self) -> None:
        validate_accepted_goal_id(self.goal_id)
        _require_revision(self.revision, "revision")
        _require_match(self.digest, _DIGEST, "digest")


@dataclass(frozen=True, slots=True)
class AcceptedGoal:
    """One immutable accepted revision of a single-execution goal.

    Collections have no order meaning and are stored sorted. ``budget_ref`` and
    ``policy_refs`` point at records owned by Budget and Governance. ``tenant_id``
    and the accepting actor are recorded from canonical admission, not asserted here.
    Construction and decoding check one revision only; the transition rules between
    revisions are enforced by :func:`revise_accepted_goal`.
    """

    goal_id: AcceptedGoalId
    tenant_id: str
    revision: int
    parent: GoalRevisionRef | None
    objective: str
    success_criteria: tuple[GoalSuccessCriterion, ...]
    constraints: tuple[str, ...]
    scope_refs: tuple[str, ...]
    input_refs: tuple[str, ...]
    budget_ref: str
    policy_refs: tuple[str, ...]
    accepted_by_kind: ActorKind
    accepted_by_actor_id: str
    accepted_at: datetime
    change_authority_ref: str | None = None
    schema_version: int = ACCEPTED_GOAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        validate_accepted_goal_id(self.goal_id)
        _require_text(self.tenant_id, "tenant_id")
        _require_revision(self.revision, "revision")
        self._check_parent()
        _require_text(self.objective, "objective")
        object.__setattr__(self, "success_criteria", _canonical_criteria(self.success_criteria))
        object.__setattr__(self, "constraints", _text_set(self.constraints, "constraints"))
        object.__setattr__(self, "scope_refs", _reference_set(self.scope_refs, "scope_refs"))
        object.__setattr__(self, "input_refs", _reference_set(self.input_refs, "input_refs"))
        object.__setattr__(self, "policy_refs", _reference_set(self.policy_refs, "policy_refs"))
        _require_reference(self.budget_ref, "budget_ref")
        if type(self.accepted_by_kind) is not ActorKind:
            raise InvalidGoalFieldError("accepted_by_kind must be ActorKind")
        _require_text(self.accepted_by_actor_id, "accepted_by_actor_id")
        object.__setattr__(self, "accepted_at", _require_utc(self.accepted_at, "accepted_at"))

    def _check_parent(self) -> None:
        if self.change_authority_ref is not None:
            _require_reference(self.change_authority_ref, "change_authority_ref")
        if self.revision == 1:
            if self.parent is not None or self.change_authority_ref is not None:
                raise InvalidGoalFieldError("revision 1 has no parent and no change authority")
            return
        if type(self.parent) is not GoalRevisionRef:
            raise InvalidGoalFieldError("revision > 1 requires a parent reference")
        if self.parent.goal_id != self.goal_id:
            raise InvalidGoalFieldError("parent must reference the same goal_id")
        if self.parent.revision != self.revision - 1:
            raise InvalidGoalFieldError("parent must be the previous revision")

    @property
    def digest(self) -> str:
        """Digest over every field of this revision."""

        return stable_payload_hash(_content_to_wire(self))

    @property
    def revision_ref(self) -> GoalRevisionRef:
        return GoalRevisionRef(goal_id=self.goal_id, revision=self.revision, digest=self.digest)

    def to_wire(self) -> StructuredJsonObject:
        return {**_content_to_wire(self), "digest": self.digest}


@dataclass(frozen=True, slots=True)
class GoalChange:
    """Requested next revision. ``None`` content fields stay as they are."""

    goal_id: AcceptedGoalId
    tenant_id: str
    expected_revision: int
    accepted_by_kind: ActorKind
    accepted_by_actor_id: str
    accepted_at: datetime
    objective: str | None = None
    success_criteria: tuple[GoalSuccessCriterion, ...] | None = None
    constraints: tuple[str, ...] | None = None
    scope_refs: tuple[str, ...] | None = None
    input_refs: tuple[str, ...] | None = None
    budget_ref: str | None = None
    policy_refs: tuple[str, ...] | None = None
    authority_ref: str | None = None


def revise_accepted_goal(current: AcceptedGoal, change: GoalChange) -> AcceptedGoal:
    """Return the next revision of ``current``; ``current`` is not modified.

    A change of success criteria needs ``authority_ref``. Only its presence and form
    are checked here. Whether that authority is valid for this tenant, goal and change
    is Governance's decision and must be taken before the result is used.
    """

    if change.goal_id != current.goal_id:
        raise GoalIdentityMismatchError("a revision cannot change goal_id")
    if change.tenant_id != current.tenant_id:
        raise GoalTenantMismatchError("change tenant differs from goal tenant")
    expected = _require_revision(change.expected_revision, "expected_revision")
    if expected != current.revision:
        raise StaleGoalRevisionError(f"expected revision {expected}, current revision {current.revision}")

    revised = AcceptedGoal(
        goal_id=current.goal_id,
        tenant_id=current.tenant_id,
        revision=current.revision + 1,
        parent=current.revision_ref,
        objective=_pick(change.objective, current.objective),
        success_criteria=_pick(change.success_criteria, current.success_criteria),
        constraints=_pick(change.constraints, current.constraints),
        scope_refs=_pick(change.scope_refs, current.scope_refs),
        input_refs=_pick(change.input_refs, current.input_refs),
        budget_ref=_pick(change.budget_ref, current.budget_ref),
        policy_refs=_pick(change.policy_refs, current.policy_refs),
        accepted_by_kind=change.accepted_by_kind,
        accepted_by_actor_id=change.accepted_by_actor_id,
        accepted_at=change.accepted_at,
        change_authority_ref=change.authority_ref,
    )
    criteria_changed = revised.success_criteria != current.success_criteria
    if criteria_changed and change.authority_ref is None:
        raise GoalCriteriaAuthorityRequiredError("success criteria change requires authority_ref")
    if not criteria_changed and _bounds(revised) == _bounds(current):
        raise UnchangedGoalRevisionError("change does not alter the goal")
    return revised


def _pick[T](new: T | None, old: T) -> T:
    return old if new is None else new


def _bounds(goal: AcceptedGoal) -> tuple[str | tuple[str, ...], ...]:
    """Goal content other than the success criteria."""

    return (
        goal.objective,
        goal.constraints,
        goal.scope_refs,
        goal.input_refs,
        goal.budget_ref,
        goal.policy_refs,
    )


_CRITERION_FIELDS = tuple(field.name for field in fields(GoalSuccessCriterion))
_PARENT_FIELDS = tuple(field.name for field in fields(GoalRevisionRef))
_GOAL_FIELDS = (
    "schema_version",
    "goal_id",
    "tenant_id",
    "revision",
    "parent",
    "objective",
    "success_criteria",
    "constraints",
    "scope_refs",
    "input_refs",
    "budget_ref",
    "policy_refs",
    "accepted_by_kind",
    "accepted_by_actor_id",
    "accepted_at",
    "change_authority_ref",
)


def _content_to_wire(goal: AcceptedGoal) -> StructuredJsonObject:
    return {
        "schema_version": goal.schema_version,
        "goal_id": goal.goal_id,
        "tenant_id": goal.tenant_id,
        "revision": goal.revision,
        "parent": None if goal.parent is None else asdict(goal.parent),
        "objective": goal.objective,
        "success_criteria": [asdict(item) for item in goal.success_criteria],
        "constraints": list(goal.constraints),
        "scope_refs": list(goal.scope_refs),
        "input_refs": list(goal.input_refs),
        "budget_ref": goal.budget_ref,
        "policy_refs": list(goal.policy_refs),
        "accepted_by_kind": goal.accepted_by_kind.value,
        "accepted_by_actor_id": goal.accepted_by_actor_id,
        "accepted_at": goal.accepted_at.isoformat(),
        "change_authority_ref": goal.change_authority_ref,
    }


def _require_fields(value: StructuredJsonValue, names: tuple[str, ...], label: str) -> StructuredJsonObject:
    if not isinstance(value, Mapping):
        raise InvalidGoalFieldError(f"{label} must be a mapping")
    unknown = [key for key in value if key not in names]
    if unknown:
        raise UnknownGoalFieldError(f"{label} has unknown fields: {unknown!r}")
    missing = [name for name in names if name not in value]
    if missing:
        raise MissingGoalFieldError(f"{label} lacks fields: {missing!r}")
    return dict(value)


def _actor_kind_from_wire(value: StructuredJsonValue) -> ActorKind:
    text = _require_text(value, "accepted_by_kind")
    try:
        return ActorKind(text)
    except ValueError as exc:
        raise InvalidGoalFieldError(f"unknown accepted_by_kind: {text!r}") from exc


def _datetime_from_wire(value: StructuredJsonValue) -> datetime:
    text = _require_text(value, "accepted_at")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidGoalFieldError(f"accepted_at is not ISO 8601: {text!r}") from exc
    return _require_utc(parsed, "accepted_at")


def accepted_goal_from_wire(wire: Mapping[str, StructuredJsonValue]) -> AcceptedGoal:
    """Decode a wire mapping strictly and verify its digest."""

    if not isinstance(wire, Mapping):
        raise InvalidGoalFieldError("goal must be a mapping")
    # Version first: another schema may legitimately have another field set.
    if "schema_version" not in wire:
        raise MissingGoalFieldError("goal lacks fields: ['schema_version']")
    schema_version = _require_schema_version(wire.get("schema_version"))
    fields_read = _WireObject.read(dict(wire), (*_GOAL_FIELDS, "digest"), "goal")
    declared = fields_read.match("digest", _DIGEST)

    parent_wire = fields_read.value("parent")
    parent = None if parent_wire is None else _parent_from_wire(parent_wire)
    criteria = tuple(_criterion_from_wire(item) for item in fields_read.items("success_criteria"))
    accepted_by_kind = _actor_kind_from_wire(fields_read.value("accepted_by_kind"))
    accepted_at = _datetime_from_wire(fields_read.value("accepted_at"))
    goal = AcceptedGoal(
        goal_id=validate_accepted_goal_id(fields_read.text("goal_id")),
        tenant_id=fields_read.text("tenant_id"),
        revision=fields_read.revision("revision"),
        parent=parent,
        objective=fields_read.text("objective"),
        success_criteria=criteria,
        constraints=fields_read.texts("constraints"),
        scope_refs=fields_read.texts("scope_refs"),
        input_refs=fields_read.texts("input_refs"),
        budget_ref=fields_read.reference("budget_ref"),
        policy_refs=fields_read.texts("policy_refs"),
        accepted_by_kind=accepted_by_kind,
        accepted_by_actor_id=fields_read.text("accepted_by_actor_id"),
        accepted_at=accepted_at,
        change_authority_ref=fields_read.optional_reference("change_authority_ref"),
        schema_version=schema_version,
    )
    if goal.digest != declared:
        raise GoalDigestMismatchError(f"declared digest {declared} does not match content {goal.digest}")
    return goal


@dataclass(frozen=True, slots=True)
class _WireObject:
    """A wire mapping with exactly the expected fields, read by their expected type."""

    values: StructuredJsonObject

    @classmethod
    def read(cls, wire: StructuredJsonValue, names: tuple[str, ...], label: str) -> _WireObject:
        return cls(_require_fields(wire, names, label))

    def value(self, name: str) -> StructuredJsonValue:
        return self.values[name]

    def text(self, name: str) -> str:
        return _require_text(self.value(name), name)

    def match(self, name: str, pattern: re.Pattern[str]) -> str:
        return _require_match(self.value(name), pattern, name)

    def reference(self, name: str) -> str:
        return _require_reference(self.value(name), name)

    def optional_reference(self, name: str) -> str | None:
        return None if self.value(name) is None else self.reference(name)

    def revision(self, name: str) -> int:
        return _require_revision(self.value(name), name)

    def boolean(self, name: str) -> bool:
        return _require_bool(self.value(name), name)

    def items(self, name: str) -> tuple[StructuredJsonValue, ...]:
        value = self.value(name)
        if not isinstance(value, (list, tuple)):
            raise InvalidGoalFieldError(f"{name} must be a list")
        return _require_sequence(value, name)

    def texts(self, name: str) -> tuple[str, ...]:
        return tuple(_require_text(item, name) for item in self.items(name))


def _parent_from_wire(wire: StructuredJsonValue) -> GoalRevisionRef:
    fields_read = _WireObject.read(wire, _PARENT_FIELDS, "parent")
    return GoalRevisionRef(
        goal_id=validate_accepted_goal_id(fields_read.text("goal_id")),
        revision=fields_read.revision("revision"),
        digest=fields_read.match("digest", _DIGEST),
    )


def _criterion_from_wire(wire: StructuredJsonValue) -> GoalSuccessCriterion:
    fields_read = _WireObject.read(wire, _CRITERION_FIELDS, "success criterion")
    return GoalSuccessCriterion(
        criterion_id=validate_goal_criterion_id(fields_read.text("criterion_id")),
        statement=fields_read.text("statement"),
        mandatory=fields_read.boolean("mandatory"),
        verification_stage_kind=validate_verification_stage_kind(fields_read.text("verification_stage_kind")),
        verification_ref=fields_read.reference("verification_ref"),
        evidence_expectation=fields_read.text("evidence_expectation"),
    )


class AcceptedGoalRecorder(Protocol):
    """Records an admitted submission as an accepted revision with its durable owner."""

    def accept(
        self,
        goal: AcceptedGoal,
        *,
        actor: ActorIdentity,
        human_submission_ref: str | None,
    ) -> GoalRevisionRef: ...
