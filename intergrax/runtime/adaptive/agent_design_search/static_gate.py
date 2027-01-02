# © Artur Czarnecki. All rights reserved.

"""Configuration-only static candidate gate (W1 and W2 LAB profiles)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2_SURFACE_CHANGE_SCOPE,
    AdasChangeScope,
    AdasJsonValue,
    AgentCandidateDraft,
    AgentDesignObjective,
    AgentDesignSearchRun,
    BaselineConfigurationRef,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
    W2ConfigurationDelta,
    W2DeclaredConfigurationSurface,
    adas_json_to_plain,
    freeze_adas_json_object,
)
from intergrax.runtime.adaptive.agent_design_search.secret_rule import (
    SECRET_RULE_ID,
    find_secret_locations,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_version_store import ProfileVersionStore


def merge_strategy_configuration_digest(strategy: MergeStrategy) -> str:
    payload = {"admitted_field": "merge_strategy", "value": strategy.value}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def w2_configuration_digest(
    merge_strategy: MergeStrategy,
    max_parallel_nodes: int | None,
    declared_surface: W2DeclaredConfigurationSurface | None = None,
) -> str:
    """Digest of the W2 values; a declared surface is bound in, and None leaves the digest unchanged."""
    payload: dict[str, object] = {
        "profile": "w2_ppc",
        "merge_strategy": merge_strategy.value,
        "max_parallel_nodes": max_parallel_nodes,
    }
    if declared_surface is not None:
        payload["declared_surface"] = declared_surface.model_dump(mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def w2_executed_digest(
    delta: W2ConfigurationDelta, baseline_merge: MergeStrategy, baseline_max_parallel_nodes: int | None
) -> str | None:
    """Surface-free digest of the values a delta executes; None when the delta is not executable.

    Block lists and dedup use it, so a declared surface can neither bypass them nor make an identical run distinct.
    """
    replacement = delta.replacement_value
    if delta.admitted_field == "merge_strategy" and type(replacement) is str:
        try:
            return w2_configuration_digest(MergeStrategy(replacement), baseline_max_parallel_nodes)
        except ValueError:
            return None
    if delta.admitted_field == "max_parallel_nodes" and type(replacement) is int:
        return w2_configuration_digest(baseline_merge, replacement)
    return None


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


def _rejected(reason: str, rule_id: str) -> StaticGateDecision:
    return StaticGateDecision(passed=False, reason=reason, rule_ids=(rule_id,), rejection_evidence=None)


_CAPABILITY_ID = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_NETWORK_REFERENCE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|\bwww\.|[a-z0-9_.-]+:\d{1,5}(?![0-9])|\b\d{1,3}(?:\.\d{1,3}){3}\b|\[[0-9a-f:]*:[0-9a-f:]*\])",
    re.IGNORECASE,
)
_FORBIDDEN_REFERENCE_PREFIXES = ("applications.", "applications/", "intergrax.runtime", "intergrax/runtime")
_POLICY_BYPASS_TOKENS = ("policyengine", "policy_engine")
_FORBIDDEN_PATH_MARKERS = ("..", ".env", ".git/", ".git\\")


@dataclass(frozen=True, slots=True)
class W2StaticGatePolicy:
    """Operator-owned allow lists for declared W2 configuration references; empty allows nothing."""

    allowed_capability_ids: frozenset[str] = frozenset()
    allowed_tool_ids: frozenset[str] = frozenset()
    known_scenario_ids: frozenset[str] = frozenset()
    allowed_prompt_asset_refs: frozenset[str] = frozenset()
    allowed_schema_refs: frozenset[str] = frozenset()
    allowed_configuration_refs: frozenset[str] = frozenset()


_URL_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)


def _declares_network(item: str, admitted: frozenset[str]) -> bool:
    """Network forms are rejected; an exact operator-admitted value (for example `prompt.merge:2`) is exempt."""
    if _URL_SCHEME.search(item):
        return True
    return item not in admitted and _NETWORK_REFERENCE.search(item) is not None


def _surface_rejection(reason: str, rule_id: str, offending: Sequence[str]) -> StaticGateDecision:
    return StaticGateDecision(
        passed=False,
        reason=reason,
        rule_ids=(rule_id,),
        rejection_evidence=freeze_adas_json_object({"offending": [*sorted(set(offending))]}),
    )


def _secret_rejection(draft: AgentCandidateDraft | W2AgentCandidateDraft) -> StaticGateDecision | None:
    """Runs before every rule that echoes draft values into its evidence. The whole draft is scanned."""
    locations = sorted(set(find_secret_locations(draft.model_dump(mode="json", warnings=False))))
    if not locations:
        return None
    return StaticGateDecision(
        passed=False,
        reason="candidate carries a secret-like value",
        rule_ids=(SECRET_RULE_ID,),
        rejection_evidence=freeze_adas_json_object(
            {"offending": [{"location": location, "rule_id": SECRET_RULE_ID} for location in locations]}
        ),
    )


def _is_forbidden_reference(reference: str) -> bool:
    lowered = reference.strip().lower().replace("\\", "/")
    if lowered.startswith(_FORBIDDEN_REFERENCE_PREFIXES):
        return True
    if any(token in lowered.replace("-", "_") for token in _POLICY_BYPASS_TOKENS):
        return True
    if lowered.startswith("/") or re.match(r"^[a-z]:/", lowered):
        return True
    return any(marker.replace("\\", "/") in lowered for marker in _FORBIDDEN_PATH_MARKERS)


def validate_w2_declared_surface(
    surface: W2DeclaredConfigurationSurface, policy: W2StaticGatePolicy
) -> StaticGateDecision | None:
    """The first rejection of a declared configuration surface (20.7, 20.8, 20.9, AS checks), else None."""
    capabilities = surface.capability_ids
    bad = [item for item in capabilities if len(item) > 128 or not _CAPABILITY_ID.fullmatch(item)]
    if bad:
        return _surface_rejection("capability id is not syntactically valid", "capability_invalid", bad)
    bad = [item for item in capabilities if item not in policy.allowed_capability_ids]
    if bad:
        return _surface_rejection("capability not allowed for the objective", "capability_not_allowed", bad)

    references = surface.configuration_references
    bad = [item for item in references if not item.strip() or _is_forbidden_reference(item)]
    if bad:
        return _surface_rejection("forbidden configuration reference", "forbidden_reference", bad)
    admitted = (
        policy.allowed_configuration_refs
        | policy.allowed_prompt_asset_refs
        | policy.allowed_schema_refs
        | policy.allowed_tool_ids
        | policy.known_scenario_ids
    )
    bad = [item for item in references if _declares_network(item, admitted)]
    if bad:
        return _surface_rejection("candidate configuration declares network access", "hidden_network_access", bad)
    bad = [item for item in references if item not in policy.allowed_configuration_refs]
    if bad:
        return _surface_rejection("configuration reference is not admitted", "reference_not_allowed", bad)

    tools = surface.tool_policy
    if tools is not None:
        if tools.unmanaged_tool_access:
            return _surface_rejection("unmanaged tool access declared", "tool_policy_unmanaged", ["unmanaged"])
        overlap = set(tools.allowed_tools) & set(tools.forbidden_tools)
        if overlap:
            return _surface_rejection("tool is both allowed and forbidden", "tool_policy_conflict", sorted(overlap))
        bad = [item for item in tools.allowed_tools if item not in policy.allowed_tool_ids]
        if bad:
            return _surface_rejection("tool not allowed for the objective", "tool_not_allowed", bad)

    bad = [item for item in surface.scenario_ids if item not in policy.known_scenario_ids]
    if bad:
        return _surface_rejection("scenario mapping references an unknown scenario", "scenario_unmapped", bad)
    bad = [item for item in surface.prompt_asset_refs if item not in policy.allowed_prompt_asset_refs]
    if bad:
        return _surface_rejection("prompt asset is not an admitted asset", "prompt_asset_not_admitted", bad)
    bad = [item for item in surface.schema_refs if item not in policy.allowed_schema_refs]
    if bad:
        return _surface_rejection("schema is not an admitted schema", "schema_not_admitted", bad)

    declared = (
        *capabilities,
        *references,
        *surface.scenario_ids,
        *surface.prompt_asset_refs,
        *surface.schema_refs,
        *(() if tools is None else (*tools.allowed_tools, *tools.forbidden_tools)),
    )
    bad = [*surface.network_endpoints, *(item for item in declared if _declares_network(item, admitted))]
    if bad:
        return _surface_rejection("candidate configuration declares network access", "hidden_network_access", bad)
    return None


class AgentStaticGate:
    """Validate configuration-only candidates before experimental execution."""

    def __init__(self, profile_store: ProfileVersionStore, *, w2_policy: W2StaticGatePolicy | None = None) -> None:
        self._profile_store = profile_store
        self._w2_policy = w2_policy if w2_policy is not None else W2StaticGatePolicy()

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
        secret = _secret_rejection(draft)
        if secret is not None:
            return secret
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

    def validate_w2_baseline_binding(
        self,
        baseline: BaselineConfigurationRef,
        *,
        objective: W2AgentDesignObjective,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> StaticGateDecision:
        decision, _ = self._resolve_w2_baseline(
            baseline,
            objective=objective,
            authoritative_tenant_id=authoritative_tenant_id,
            authoritative_workspace_id=authoritative_workspace_id,
        )
        return decision

    def resolve_w2_baseline(
        self,
        *,
        objective: W2AgentDesignObjective,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> tuple[StaticGateDecision, tuple[MergeStrategy, int | None] | None]:
        """The verified baseline values, or the rejection that withholds them."""
        return self._resolve_w2_baseline(
            objective.baseline,
            objective=objective,
            authoritative_tenant_id=authoritative_tenant_id,
            authoritative_workspace_id=authoritative_workspace_id,
        )

    def w2_baseline_model_settings_digest(self, objective: W2AgentDesignObjective) -> str | None:
        """Digest of the resolved baseline settings that no W2 delta may change.

        It covers the baseline profile payload without the admitted surfaces, read from the profile
        store now; ``None`` when the baseline cannot be resolved for the objective scope.
        """
        record = self._profile_store.get(objective.baseline.baseline_version_id)
        if record is None or record.tenant_id != objective.tenant_id:
            return None
        settings = {k: v for k, v in record.artifact_payload.items() if k not in W2_SURFACE_CHANGE_SCOPE}
        canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def validate_w2_candidate(
        self,
        draft: W2AgentCandidateDraft,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> StaticGateDecision:
        if draft.tenant_id != authoritative_tenant_id:
            return _rejected("foreign tenant", "foreign_tenant")
        if draft.workspace_id != authoritative_workspace_id:
            return _rejected("foreign workspace", "foreign_workspace")
        secret = _secret_rejection(draft)
        if secret is not None:
            return secret
        if draft.objective_id != objective.objective_id or draft.search_run_id != search_run_id:
            return _rejected("objective or search-run binding mismatch", "binding_mismatch")
        if draft.baseline != objective.baseline:
            return _rejected("baseline identity mismatch", "baseline_mismatch")
        deltas = tuple(d for d in (draft.configuration_delta, draft.additional_delta) if d is not None)
        for delta in deltas:
            surface = delta.admitted_field
            if surface not in objective.admitted_configuration_surface:
                return _rejected("configuration surface not admitted", "excluded_surface")
            if delta.change_scope is not W2_SURFACE_CHANGE_SCOPE[surface]:
                return _rejected("declared change scope contradicts the admitted surface", "scope_misdeclared")
            binding = delta.domain_binding
            if delta.change_scope is AdasChangeScope.INVARIANT:
                if binding is not None:
                    return _rejected("invariant delta must not carry a domain binding", "invariant_domain_binding")
            elif binding is None:
                return _rejected("domain delta requires a domain binding", "domain_binding_missing")
            elif binding.tenant_id != authoritative_tenant_id or binding.workspace_id != authoritative_workspace_id:
                return _rejected("domain binding references a foreign scope", "foreign_domain_reference")
            elif binding.task_class != objective.task_class:
                return _rejected("domain delta bound to another task class", "task_class_mismatch")
        if draft.declared_surface is not None:
            surface_rejection = validate_w2_declared_surface(draft.declared_surface, self._w2_policy)
            if surface_rejection is not None:
                return surface_rejection

        decision, baseline_values = self._resolve_w2_baseline(
            objective.baseline,
            objective=objective,
            authoritative_tenant_id=authoritative_tenant_id,
            authoritative_workspace_id=authoritative_workspace_id,
        )
        if baseline_values is None:
            return decision
        merge, max_parallel_nodes = baseline_values
        new_merge, new_width = merge, max_parallel_nodes
        for delta in deltas:
            replacement = delta.replacement_value
            current: str | int | None
            allowed: tuple[str | int, ...]
            if delta.admitted_field == "merge_strategy":
                if type(replacement) is not str:
                    return _rejected("replacement must be a merge strategy name", "invalid_configuration")
                current = merge.value
                allowed = tuple(item.value for item in objective.allowed_merge_strategies)
            else:
                if type(replacement) is not int:
                    return _rejected("replacement must be a set strict integer", "invalid_configuration")
                current = max_parallel_nodes
                allowed = tuple(objective.allowed_max_parallel_nodes)
            if type(delta.prior_value) is not type(current) or delta.prior_value != current:
                return _rejected("prior value does not match the baseline", "prior_value_mismatch")
            if replacement == current:
                return _rejected("replacement equals the prior value", "noop_replacement")
            if replacement not in allowed:
                return _rejected("configuration outside allowed set", "disallowed_configuration")
            if isinstance(replacement, int):
                new_width = replacement
            else:
                new_merge = MergeStrategy(replacement)
        expected = w2_configuration_digest(new_merge, new_width, draft.declared_surface)
        if draft.candidate_configuration_digest != expected:
            return _rejected("candidate configuration digest mismatch", "invalid_configuration")
        return StaticGateDecision(passed=True, reason="static gate passed", rule_ids=(), rejection_evidence=None)

    def _resolve_w2_baseline(
        self,
        baseline: BaselineConfigurationRef,
        *,
        objective: W2AgentDesignObjective,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> tuple[StaticGateDecision, tuple[MergeStrategy, int | None] | None]:
        if objective.tenant_id != authoritative_tenant_id or objective.workspace_id != authoritative_workspace_id:
            return _rejected("objective scope mismatch", "scope_mismatch"), None
        record = self._profile_store.get(baseline.baseline_version_id)
        if record is None:
            return _rejected("baseline profile version not found", "baseline_missing"), None
        if record.tenant_id != authoritative_tenant_id:
            return _rejected("foreign tenant baseline", "foreign_tenant"), None
        if record.task_class and record.task_class != objective.task_class:
            return _rejected("baseline task_class mismatch", "task_class_mismatch"), None
        if record.artifact_type is not ProfileArtifactType.ORCHESTRATION:
            return _rejected("baseline artifact type mismatch", "artifact_type_mismatch"), None
        try:
            merge = MergeStrategy(str(record.artifact_payload.get("merge_strategy", "concat")))
        except ValueError:
            return _rejected("invalid baseline merge strategy", "invalid_configuration"), None
        width = record.artifact_payload.get("max_parallel_nodes")
        if width is not None and (type(width) is not int or not 1 <= width <= 256):
            return _rejected("invalid baseline max_parallel_nodes", "invalid_configuration"), None
        if w2_configuration_digest(merge, width) != baseline.baseline_configuration_digest:
            return _rejected("baseline configuration digest mismatch", "baseline_digest_mismatch"), None
        passed = StaticGateDecision(passed=True, reason="baseline verified", rule_ids=(), rejection_evidence=None)
        return passed, (merge, width)
