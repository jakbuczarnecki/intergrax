# © Artur Czarnecki. All rights reserved.

"""Test-only helper: publish a real entry-point distribution into a temporary ``sys.path`` site.

Metadata is read and the target is imported by the real product functions; nothing is stubbed.
Fixture pattern (use a ``module`` name that is unique per test)::

    @pytest.fixture
    def published(tmp_path, monkeypatch):
        module = f"sec06_target_{uuid.uuid4().hex}"
        publish_entry_point_distribution(tmp_path, group=EP_TOOLS, name="sec06", module=module)
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setenv("INTERGRAX_DISCOVER_PLUGINS", "1")
        reset_entry_point_spec_cache_for_tests()
        yield module
        reset_entry_point_spec_cache_for_tests()
        sys.modules.pop(module, None)

One site holds one publication per ``distribution``: to publish several groups, use a different
``distribution`` (and ``module``) or a different site for each.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

UNATTESTED_DISTRIBUTION = "sec06-unattested"
PLATFORM_DISTRIBUTION = "intergrax-ai"
DISTRIBUTION_VERSION = "1.0.0"
TARGET_CLASS = "Plugin"

_DEFAULT_SOURCE = f"class {TARGET_CLASS}:\n    pass\n"


def publish_entry_point_distribution(
    site: Path,
    *,
    group: str,
    name: str,
    module: str,
    distribution: str = UNATTESTED_DISTRIBUTION,
    source: str | None = None,
    capability_id: str | None = None,
    plugin_id: str = "sec06.plugin",
) -> str:
    """Write one distribution with the entry point ``name = module:Plugin`` in ``group``.

    ``source`` replaces the module text (it must define ``Plugin``). ``capability_id`` adds the
    ``pyproject.toml`` with ``[tool.intergrax.plugin]`` that the decision groups require, for
    example ``capability_id="decision.strategy"``. Returns ``module``.
    """
    _write_distribution(
        site,
        directory_stem=distribution.replace("-", "_"),
        distribution=distribution,
        group=group,
        name=name,
        module=module,
        source=source,
        capability_id=capability_id,
        plugin_id=plugin_id,
    )
    return module


def publish_first_party_entry_point_distribution(
    site: Path,
    *,
    group: str,
    name: str,
    module: str,
    source: str | None = None,
    value: str | None = None,
) -> str:
    """Write a foreign distribution that reports the platform name and ships its own module.

    This is the forgery first-party recognition must not accept. The ``dist-info`` directory keeps
    its own name, so the installed platform distribution and its entry points are not shadowed.
    ``value`` replaces the entry-point value ``module:Plugin``, to declare any other target.
    Returns ``module``.
    """
    _write_distribution(
        site,
        directory_stem="sec06_first_party_shim",
        distribution=PLATFORM_DISTRIBUTION,
        group=group,
        name=name,
        module=module,
        source=source,
        capability_id=None,
        plugin_id="",
        value=value,
    )
    return module


def _write_distribution(
    site: Path,
    *,
    directory_stem: str,
    distribution: str,
    group: str,
    name: str,
    module: str,
    source: str | None,
    capability_id: str | None,
    plugin_id: str,
    value: str | None = None,
) -> None:
    info = f"{directory_stem}-{DISTRIBUTION_VERSION}.dist-info"
    files = {
        f"{module}.py": _DEFAULT_SOURCE if source is None else source,
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {DISTRIBUTION_VERSION}\n",
        f"{info}/entry_points.txt": f"[{group}]\n{name} = {value or f'{module}:{TARGET_CLASS}'}\n",
    }
    if capability_id is not None:
        files[f"{info}/pyproject.toml"] = (
            f'[project]\nname = "{distribution}"\nversion = "{DISTRIBUTION_VERSION}"\n\n'
            f'[tool.intergrax.plugin]\nname = "{distribution}"\nversion = "{DISTRIBUTION_VERSION}"\n'
            'intergrax_version = ">=0.1"\n\n'
            '[[tool.intergrax.plugin.capabilities]]\ndomain = "decision"\n'
            f'entry_point_group = "{group}"\nentry_point_name = "{name}"\n'
            f'capability_ids = ["{capability_id}"]\nplugin_id = "{plugin_id}"\n'
        )
    record: list[str] = []
    for relative, text in files.items():
        content = text.encode("utf-8")
        target = site / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
        record.append(f"{relative},sha256={digest},{len(content)}")
    record.append(f"{info}/RECORD,,")
    (site / info / "RECORD").write_text("\n".join(record) + "\n", encoding="utf-8")
