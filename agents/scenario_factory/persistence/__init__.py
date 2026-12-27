# © Artur Czarnecki. All rights reserved.

"""SFX persistence adapters over the platform stores (ADR-SFX-002); no store of their own."""

from .approval_subject import ApprovalSubject, approval_proposal
from .artifacts import SfxArtifactStore, media_type_for, version_id
from .checkpoints import ScenarioCheckpointStore, sfx_task_id
from .contracts import CandidateIteration, MissionRecord
from .errors import (
    SfxConflict,
    SfxIntegrityError,
    SfxNotFound,
    SfxPersistenceError,
    SfxScopeViolation,
    SfxTransitionRejected,
)
from .lifecycle import DecisionApprovalReader, LifecycleStore
from .missions import MissionStore
from .scope import SfxScope, sfx_artifact_id
from .sessions import ResumedSession, ScenarioSessionStore
from .views import ComparisonRow, EvaluationEntry, IterationView, MissionView, MissionViews

__all__ = [
    "ApprovalSubject",
    "CandidateIteration",
    "ComparisonRow",
    "DecisionApprovalReader",
    "EvaluationEntry",
    "IterationView",
    "LifecycleStore",
    "MissionRecord",
    "MissionStore",
    "MissionView",
    "MissionViews",
    "ResumedSession",
    "ScenarioCheckpointStore",
    "ScenarioSessionStore",
    "SfxArtifactStore",
    "SfxConflict",
    "SfxIntegrityError",
    "SfxNotFound",
    "SfxPersistenceError",
    "SfxScope",
    "SfxScopeViolation",
    "SfxTransitionRejected",
    "media_type_for",
    "sfx_artifact_id",
    "sfx_task_id",
    "version_id",
    "approval_proposal",
]
