# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import builtins
from collections.abc import Iterator
from contextlib import contextmanager

from intergrax.skills.contracts.registered_skill import RegisteredSkill
from intergrax.skills.contracts.skill_runtime_binding_metadata import (
    SkillRuntimeBindingMetadata,
)
from intergrax.skills.core.contracts import SkillManifest


class StagedSkillReplacement:
    """Pending release of one skill; invisible to readers until ``commit``."""

    def __init__(self, skills: dict[str, RegisteredSkill], skill_id: str) -> None:
        self._skills = skills
        self._skill_id = skill_id
        self.pending: RegisteredSkill | None = None

    def commit(self) -> None:
        if self.pending is None:
            raise ValueError(f"no replacement staged for skill: {self._skill_id}")
        self._skills[self._skill_id] = self.pending


class SkillRegistry:
    """Runtime-owned skill catalog keyed by ``skill_id`` (latest registration wins per id)."""

    def __init__(self) -> None:
        self._skills: dict[str, RegisteredSkill] = {}
        self._staged: dict[str, StagedSkillReplacement] = {}

    @contextmanager
    def staged_replacement(self, skill_id: str) -> Iterator[StagedSkillReplacement]:
        """Route writes for ``skill_id`` to a staging slot while readers keep the current release."""
        if skill_id in self._staged:
            raise ValueError(f"replacement already staged for skill: {skill_id}")
        staged = StagedSkillReplacement(self._skills, skill_id)
        self._staged[skill_id] = staged
        try:
            yield staged
        finally:
            del self._staged[skill_id]

    def register(
        self,
        manifest: SkillManifest,
        *,
        binding: SkillRuntimeBindingMetadata | None = None,
    ) -> None:
        skill_id = manifest.skill_id
        staged = self._staged.get(skill_id)
        if staged is not None:
            if staged.pending is not None:
                raise ValueError(f"Skill already registered: {skill_id}")
            staged.pending = RegisteredSkill(manifest=manifest, binding=binding)
            return
        if skill_id in self._skills:
            existing = self._skills[skill_id].manifest
            if existing.version != manifest.version:
                raise ValueError(
                    f"Skill '{skill_id}' already registered at version {existing.version}; use override flow to replace"
                )
            raise ValueError(f"Skill already registered: {skill_id}")
        self._skills[skill_id] = RegisteredSkill(manifest=manifest, binding=binding)

    def register_or_replace(
        self,
        manifest: SkillManifest,
        *,
        binding: SkillRuntimeBindingMetadata | None = None,
    ) -> None:
        registered = RegisteredSkill(manifest=manifest, binding=binding)
        staged = self._staged.get(manifest.skill_id)
        if staged is not None:
            staged.pending = registered
            return
        self._skills[manifest.skill_id] = registered

    def get(self, skill_id: str) -> RegisteredSkill:
        try:
            return self._skills[skill_id]
        except KeyError as exc:
            raise KeyError(f"Skill not registered: {skill_id}") from exc

    def has(self, skill_id: str) -> bool:
        return skill_id in self._skills

    def binding_metadata(self, skill_id: str) -> SkillRuntimeBindingMetadata | None:
        registered = self._skills.get(skill_id)
        if registered is None:
            return None
        return registered.binding

    def list(self) -> builtins.list[RegisteredSkill]:
        return list(self._skills.values())

    def skill_ids(self) -> builtins.list[str]:
        return sorted(self._skills)

    def unregister(self, skill_id: str) -> None:
        staged = self._staged.get(skill_id)
        if staged is not None:
            staged.pending = None
            return
        self._skills.pop(skill_id, None)
