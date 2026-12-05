# © Artur Czarnecki. All rights reserved.

"""W1 configuration-only static candidate gate."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasJsonValue,
    AgentCandidateDraft,
    AgentDesignObjective,
    AgentDesignSearchRun,
    BaselineConfigurationRef,
    adas_json_to_plain,
    freeze_adas_json_object,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_version_store import ProfileVersionStore


def merge_strategy_configuration_digest(strategy: MergeStrategy) -> str:
    payload = {"admitted_field": "merge_strategy", "value": strategy.value}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class StaticGateDecision:
    passed: bool
    reason: str
    rule_ids: tuple[str, ...]
    rejection_evidence: Mapping[str, AdasJsonValue] | None

    def as_record_payload(self) -> dict[str, AdasJsonValue]:
        payload: dict[str, AdasJsonValue] = {
            "passed": self.passed,
            "reason": self.reason,
            "rule_ids": list(self.rule_ids),
        }
        if self.rejection_evidence is not None:
            payload["rejection"] = dict(adas_json_to_plain(self.rejection_evidence))
        return payload


class AgentStaticGate:
    """Validate configuration-only W1 candidates before experimental execution."""

    def __init__(self, profile_store: ProfileVersionStore) -> None:
        self._profile_store = profile_store

    def validate_baseline_binding(
        self,
        baseline: BaselineConfigurationRef,
        *,
        objective: AgentDesignObjective,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
        task_class: str,
        dispatched_merge_strategy: MergeStrategy | None = None,
    ) -> StaticGateDecision:
        record = self._profile_store.get(baseline.baseline_version_id)
        if record is None:
            return StaticGateDecision(
                passed=False,
                reason="baseline profile version not found",
                rule_ids=("baseline_missing",),
                rejection_evidence=freeze_adas_json_object({"baseline_version_id": baseline.baseline_version_id}),
            )
        if record.tenant_id != authoritative_tenant_id:
            return StaticGateDecision(
                passed=False,
                reason="foreign tenant baseline",
                rule_ids=("foreign_tenant",),
                rejection_evidence=freeze_adas_json_object({"tenant_id": record.tenant_id}),
            )
        if record.task_class and record.task_class != task_class:
            return StaticGateDecision(
                passed=False,
                reason="baseline task_class mismatch",
                rule_ids=("task_class_mismatch",),
                rejection_evidence=None,
            )
        if (
            record.artifact_type is not ProfileArtifactType.ORCHESTRATION
            or baseline.artifact_type is not record.artifact_type
        ):
            return StaticGateDecision(
                passed=False,
                reason="baseline artifact type mismatch",
                rule_ids=("artifact_type_mismatch",),
                rejection_evidence=None,
            )
        merge_raw = record.artifact_payload.get("merge_strategy", "concat")
        try:
            merge = MergeStrategy(str(merge_raw))
        except ValueError:
            return StaticGateDecision(
                passed=False,
                reason="invalid baseline merge strategy",
                rule_ids=("invalid_configuration",),
                rejection_evidence=freeze_adas_json_object({"merge_strategy": str(merge_raw)}),
            )
        digest = merge_strategy_configuration_digest(merge)
        if digest != baseline.baseline_configuration_digest:
            return StaticGateDecision(
                passed=False,
                reason="baseline configuration digest mismatch",
                rule_ids=("baseline_digest_mismatch",),
                rejection_evidence=freeze_adas_json_object({"expected": baseline.baseline_configuration_digest}),
            )
        if objective.tenant_id != authoritative_tenant_id or objective.workspace_id != authoritative_workspace_id:
            return StaticGateDecision(
                passed=False,
                reason="objective scope mismatch",
                rule_ids=("scope_mismatch",),
                rejection_evidence=None,
            )
        if (
            dispatched_merge_strategy is not None
            and merge_strategy_configuration_digest(dispatched_merge_strategy) != baseline.baseline_configuration_digest
        ):
            return StaticGateDecision(
                passed=False,
                reason="dispatched baseline strategy differs from the validated baseline",
                rule_ids=("baseline_dispatch_mismatch",),
                rejection_evidence=freeze_adas_json_object(
                    {"dispatched_merge_strategy": dispatched_merge_strategy.value}
                ),
            )
        return StaticGateDecision(passed=True, reason="baseline verified", rule_ids=(), rejection_evidence=None)

    def validate_candidate(
        self,
        draft: AgentCandidateDraft,
        *,
        objective: AgentDesignObjective,
        search_run: AgentDesignSearchRun,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> StaticGateDecision:
        if draft.tenant_id != authoritative_tenant_id:
            return StaticGateDecision(
                passed=False,
                reason="foreign tenant",
                rule_ids=("foreign_tenant",),
                rejection_evidence=None,
            )
        if draft.workspace_id != authoritative_workspace_id:
            return StaticGateDecision(
                passed=False,
                reason="foreign workspace",
                rule_ids=("foreign_workspace",),
                rejection_evidence=None,
            )
        if draft.objective_id != objective.objective_id or draft.search_run_id != search_run.search_run_id:
            return StaticGateDecision(
                passed=False,
                reason="objective or search-run binding mismatch",
                rule_ids=("binding_mismatch",),
                rejection_evidence=None,
            )
        if draft.baseline.baseline_version_id != objective.baseline.baseline_version_id:
            return StaticGateDecision(
                passed=False,
                reason="baseline identity mismatch",
                rule_ids=("baseline_mismatch",),
                rejection_evidence=None,
            )
        delta = draft.configuration_delta
        if delta.replacement_value not in objective.allowed_merge_strategies:
            return StaticGateDecision(
                passed=False,
                reason="configuration outside allowed set",
                rule_ids=("disallowed_configuration",),
                rejection_evidence=None,
            )
        expected_digest = merge_strategy_configuration_digest(delta.replacement_value)
        if draft.candidate_configuration_digest != expected_digest:
            return StaticGateDecision(
                passed=False,
                reason="candidate configuration digest mismatch",
                rule_ids=("invalid_configuration",),
                rejection_evidence=None,
            )
        if len(draft.contract_draft) or len(draft.prompt_assets) or len(draft.tool_policy) or draft.capabilities:
            return StaticGateDecision(
                passed=False,
                reason="executable or permission expansion rejected",
                rule_ids=("permission_expansion",),
                rejection_evidence=None,
            )
        return StaticGateDecision(passed=True, reason="static gate passed", rule_ids=(), rejection_evidence=None)
