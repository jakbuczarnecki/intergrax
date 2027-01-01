# © Artur Czarnecki. All rights reserved.

"""Reasoning failure taxonomy (COG-6.1)."""

from __future__ import annotations

from enum import Enum


class ReasoningFailureKind(str, Enum):  # noqa: UP042 - str() of a member stays unchanged
    """Planning/classification failure kinds for trace payloads."""

    PLANNER_PARSE_FAILED = "planner_parse_failed"
    PLANNER_FALLBACK = "planner_fallback"
    PLANNER_VALIDATION_FAILED = "planner_validation_failed"
    PLANNER_POLICY_BLOCKED = "planner_policy_blocked"
    CLASSIFIER_FALLBACK = "classifier_fallback"
    CLASSIFIER_UNSUPPORTED = "classifier_unsupported"
    PLANNER_STALE_REVISION = "planner_stale_revision"
    PLANNER_NON_PROGRESS = "planner_non_progress"
    PLANNER_PROVIDER_UNAVAILABLE = "planner_provider_unavailable"
