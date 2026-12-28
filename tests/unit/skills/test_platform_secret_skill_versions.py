# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 SK-4: the reworded platform secret skills and prompts carry a new version."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.providers.platform.manifests import PLATFORM_SECRET_ADMIN, PLATFORM_SECRETS_FLAGS

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("manifest", [PLATFORM_SECRETS_FLAGS, PLATFORM_SECRET_ADMIN], ids=lambda m: m.skill_id)
def test_skill_and_prompt_versions_follow_the_reworded_text(manifest: SkillManifest) -> None:
    usage = _ROOT / "intergrax" / "skills" / "providers" / "platform" / manifest.skill_id / "USAGE.md"
    (prompt_id,) = manifest.prompt_instruction_ids
    prompt_dir = _ROOT / "prompts" / "skills" / prompt_id

    assert manifest.version == "1.0.1"
    assert "**Version:** 1.0.1" in usage.read_text(encoding="utf-8")
    assert yaml.safe_load((prompt_dir / "stable.yaml").read_text(encoding="utf-8")) == {"stable": 2}
    assert yaml.safe_load((prompt_dir / "2.yaml").read_text(encoding="utf-8"))["version"] == 2
