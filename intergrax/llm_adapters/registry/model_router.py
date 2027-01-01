# © Artur Czarnecki. All rights reserved.

"""Policy-driven LLM model routing (FAUDIT-LLM.1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from intergrax.llm_adapters.contracts.llm_profile import LLMProfile
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug


def _availability_label(available: bool | None) -> str:
    if available is None:
        return "unknown"
    return "available" if available else "unavailable"


@dataclass(frozen=True, slots=True)
class ModelRoutingDecision:
    """Resolved model route for a single inference call."""

    profile_id: str
    provider: str
    model: str
    fallback_profile_id: str | None = None
    routing_reason: str = "environment_default"
    task_complexity: str | None = None
    required_quality: float | None = None
    cost_basis: str | None = None
    candidates: tuple[Mapping[str, object], ...] = ()


_ROUTING_HINTS = frozenset({"balanced", "cheapest", "fastest", "quality"})


class ModelRouter:
    """Select LLM profile using explicit policy hints and environment defaults."""

    def __init__(
        self,
        *,
        primary: LLMProfile,
        fallback: LLMProfile | None = None,
        fallbacks: tuple[LLMProfile, ...] = (),
        policy_route_hint: str | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        extra = tuple(fallbacks)
        if fallback is not None and fallback not in extra:
            extra = (fallback, *extra)
        self._fallbacks = extra
        self._policy_route_hint = (policy_route_hint or "").strip().lower()

    def _profile_id(self, profile: LLMProfile) -> str:
        model = profile.model or "default"
        return f"{llm_provider_slug(profile.provider)}:{model}"

    def ordered_profile_ids(self) -> tuple[str, ...]:
        """Stable profile identifiers aligned with ``ordered_profiles()``."""
        return tuple(self._profile_id(profile) for profile in self.ordered_profiles())

    def ordered_profiles(self) -> tuple[LLMProfile, ...]:
        """Return profiles in routing order for adapter creation."""
        hint = self._policy_route_hint
        if hint == "balanced" and self._fallbacks:
            return (self._fallbacks[0], self._primary, *self._fallbacks[1:])
        if hint == "cheapest" and self._fallbacks:
            return (*self._fallbacks, self._primary)
        if hint == "fastest" and self._fallbacks:
            return (self._primary, *self._fallbacks)
        if hint == "quality" and self._fallbacks:
            return (self._primary, *reversed(self._fallbacks))
        if self._fallbacks:
            return (self._primary, *self._fallbacks)
        return (self._primary,)

    def resolve(self) -> ModelRoutingDecision:
        ordered = self.ordered_profiles()
        selected = ordered[0]
        fallback_id = self._profile_id(ordered[1]) if len(ordered) > 1 else None
        reason = "primary_profile"
        if self._policy_route_hint in _ROUTING_HINTS:
            reason = f"policy_hint_{self._policy_route_hint}"
        elif self._fallbacks:
            reason = "primary_with_fallbacks"
        return ModelRoutingDecision(
            profile_id=self._profile_id(selected),
            provider=llm_provider_slug(selected.provider),
            model=selected.model or "",
            fallback_profile_id=fallback_id,
            routing_reason=reason,
        )

    def select_for_task(
        self,
        *,
        permitted_profiles: tuple[LLMProfile, ...],
        declared_quality: Mapping[str, float],
        declared_cost: Mapping[str, float],
        cost_basis: str | None = None,
        availability: Mapping[str, bool] | None = None,
        ineligible: Mapping[str, str] | None = None,
        task_complexity: str | None = None,
        quality_floors: Mapping[str, float] | None = None,
        requires_model: bool = True,
    ) -> tuple[tuple[LLMProfile, ...], ModelRoutingDecision]:
        """
        Order the router profiles that are permitted and qualified for one task.

        Mappings are keyed by profile id (``provider:model``) and hold declared data only; a
        missing entry is an unknown. The returned chain is the selection followed by the only
        permitted fallbacks; it is empty when nothing qualifies, and the caller must then not
        fall back to any other profile. A complexity without a declared floor fails closed.
        The ``quality`` hint ranks by quality first, otherwise the cheapest qualified profile wins.
        """
        if not requires_model:
            return (), ModelRoutingDecision(
                profile_id="",
                provider="",
                model="",
                routing_reason="no_model_required",
                task_complexity=task_complexity,
            )

        availability = availability or {}
        ineligible = ineligible or {}
        permitted = {self._profile_id(profile) for profile in permitted_profiles}
        required = (quality_floors or {}).get(task_complexity) if task_complexity is not None else None
        floor_missing = task_complexity is not None and required is None

        profiles: dict[str, LLMProfile] = {}
        for profile in (self._primary, *self._fallbacks):
            profiles.setdefault(self._profile_id(profile), profile)

        rejections: dict[str, str] = {}
        for profile_id in profiles:
            quality = declared_quality.get(profile_id)
            if profile_id not in permitted:
                rejections[profile_id] = "not_permitted"
            elif profile_id in ineligible:
                rejections[profile_id] = ineligible[profile_id]
            elif availability.get(profile_id) is False:
                rejections[profile_id] = "unavailable"
            elif floor_missing:
                rejections[profile_id] = "no_quality_floor_for_complexity"
            elif required is not None and (quality is None or quality < required):
                rejections[profile_id] = "quality_unknown" if quality is None else "below_required_quality"

        quality_first = self._policy_route_hint == "quality"

        def _order(profile_id: str) -> tuple[tuple[bool, float], tuple[bool, float]]:
            quality = declared_quality.get(profile_id)
            cost = declared_cost.get(profile_id)
            by_quality = (quality is None, -(quality or 0.0))
            by_cost = (cost is None, cost or 0.0)
            return (by_quality, by_cost) if quality_first else (by_cost, by_quality)

        # Stable sort: equal and unknown figures keep the declared profile order.
        ranked = sorted((item for item in profiles if item not in rejections), key=_order)
        candidates = tuple(
            {
                "profile_id": profile_id,
                "eligibility": "rejected" if profile_id in rejections else "eligible",
                "reason": rejections.get(profile_id),
                "rank": ranked.index(profile_id) + 1 if profile_id in ranked else None,
                "declared_quality": declared_quality.get(profile_id, "unknown"),
                "declared_cost": declared_cost.get(profile_id, "unknown"),
                "availability": _availability_label(availability.get(profile_id)),
            }
            for profile_id in profiles
        )
        chain = tuple(profiles[profile_id] for profile_id in ranked)
        selected = chain[0] if chain else None
        if selected is None:
            reason = "no_eligible_profile"
        elif quality_first:
            reason = "highest_declared_quality" if ranked[0] in declared_quality else "declared_order_quality_unknown"
        else:
            reason = "lowest_declared_cost" if ranked[0] in declared_cost else "declared_order_cost_unknown"
        return chain, ModelRoutingDecision(
            profile_id=ranked[0] if ranked else "",
            provider=llm_provider_slug(selected.provider) if selected else "",
            model=(selected.model or "") if selected else "",
            fallback_profile_id=ranked[1] if len(ranked) > 1 else None,
            routing_reason=reason,
            task_complexity=task_complexity,
            required_quality=required,
            cost_basis=cost_basis if cost_basis is not None else "unknown",
            candidates=candidates,
        )

    @classmethod
    def from_profiles(
        cls,
        primary: LLMProfile,
        *,
        fallback: LLMProfile | None = None,
        fallbacks: tuple[LLMProfile, ...] = (),
        policy_route_hint: str | None = None,
    ) -> ModelRouter:
        return cls(
            primary=primary,
            fallback=fallback,
            fallbacks=fallbacks,
            policy_route_hint=policy_route_hint,
        )
