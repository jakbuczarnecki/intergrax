# © Artur Czarnecki. All rights reserved.

"""SEC-06: only an exact repeat of a platform declaration, under the platform name, is first-party.

The forged distributions are real and published on ``sys.path``.
"""

from __future__ import annotations

import sys
import tomllib
import uuid
from collections.abc import Iterator
from pathlib import Path

import intergrax
import intergrax.cli.main
import pytest
from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.applications.cli.command_set import APPLICATION_CLI_COMMANDS
from intergrax.cli.command_set import PLATFORM_CLI_COMMANDS_GROUP
from intergrax.core.plugins import first_party
from intergrax.core.plugins.admission import (
    PluginAdmissionReasonCode,
    PluginProvenanceAdmission,
    admit_entry_point_specs,
)
from intergrax.core.plugins.discovery import (
    EP_MEMORY_STORES,
    EP_TOOLS,
    EntryPointSpec,
    iter_entry_point_specs,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.plugins.first_party import is_first_party_entry_point, load_first_party_binding
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.memory.resolver.discovery import discover_classified_memory_store_plugins
from tests.support.entry_point_distribution import (
    PLATFORM_DISTRIBUTION,
    publish_first_party_entry_point_distribution,
)

pytestmark = [pytest.mark.unit]

_PYPROJECT = Path(__file__).resolve().parents[4] / "pyproject.toml"


def _publish_forgery(site: Path, monkeypatch: pytest.MonkeyPatch, *, group: str) -> str:
    module = f"sec06_forged_{uuid.uuid4().hex}"
    publish_first_party_entry_point_distribution(site, group=group, name="sec06", module=module)
    monkeypatch.syspath_prepend(str(site))
    reset_entry_point_spec_cache_for_tests()
    return module


@pytest.fixture
def forged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[EntryPointSpec]:
    """A distribution that reports the platform name and targets its own module."""
    module = _publish_forgery(tmp_path, monkeypatch, group=EP_TOOLS)
    (spec,) = (item for item in iter_entry_point_specs(EP_TOOLS) if item.name == "sec06")
    assert spec.distribution == PLATFORM_DISTRIBUTION
    yield spec
    reset_entry_point_spec_cache_for_tests()
    assert module not in sys.modules


def _platform_named(
    value: str, *, group: str = PLATFORM_CLI_COMMANDS_GROUP, name: str = "applications"
) -> EntryPointSpec:
    """A platform-named spec under a declared group and name, so that the value decides."""
    return EntryPointSpec(name=name, group=group, value=value, distribution=PLATFORM_DISTRIBUTION)


def _declared() -> list[tuple[str, str, str]]:
    tables = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]["entry-points"]
    return [
        (group, name, value)
        for group, entries in tables.items()
        if group.startswith("intergrax.")
        for name, value in entries.items()
    ]


def _rejecting_admission() -> PluginProvenanceAdmission:
    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=StaticPublisherVerificationKeyProvider({})),
        attestations={},
    )


def test_forged_platform_name_is_not_first_party(forged: EntryPointSpec) -> None:
    assert not is_first_party_entry_point(forged)


def test_forged_platform_name_is_refused_when_provenance_is_required(forged: EntryPointSpec) -> None:
    with pytest.raises(SecurityConfigurationError) as refused:
        admit_entry_point_specs((forged,), group=EP_TOOLS, provenance=None, require_provenance=True)
    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING


def test_forged_platform_name_is_rejected_by_supplied_admission(forged: EntryPointSpec) -> None:
    admitted, rejected = admit_entry_point_specs(
        (forged,), group=EP_TOOLS, provenance=_rejecting_admission(), require_provenance=True
    )

    assert admitted == ()
    assert [item.spec for item in rejected] == [forged]
    assert rejected[0].reason_code is PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING


@pytest.mark.parametrize(
    "value",
    [
        "intergrax_evil.context.providers.builtin:Plugin",
        "intergraxx.context:Plugin",
        "intergrax.sec06_no_such_module:Plugin",
        "intergrax.context.sec06_no_such_module:Plugin",
        "intergrax..context:Plugin",
    ],
    ids=["evil_prefix", "longer_root", "missing_child", "missing_grandchild", "empty_part"],
)
def test_target_outside_the_platform_modules_is_not_first_party(value: str) -> None:
    assert not is_first_party_entry_point(_platform_named(value))


_FIRST_PARTY_MODULE = "intergrax.core.plugins.first_party"


@pytest.mark.parametrize("imported", ["Path", "PathFinder", "ast", "intergrax"])
def test_name_a_platform_module_imports_is_not_first_party(imported: str) -> None:
    assert not is_first_party_entry_point(_platform_named(f"{_FIRST_PARTY_MODULE}:{imported}"))


def test_imported_name_is_refused_when_provenance_is_required() -> None:
    spec = _platform_named(f"{_FIRST_PARTY_MODULE}:Path")

    with pytest.raises(SecurityConfigurationError) as refused:
        admit_entry_point_specs((spec,), group=EP_TOOLS, provenance=None, require_provenance=True)

    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING


def test_dotted_attribute_of_a_defined_name_is_not_first_party() -> None:
    value = "intergrax.context.providers.builtin:BuiltinContextPlugin.__init__"

    assert not is_first_party_entry_point(_platform_named(value))


@pytest.mark.parametrize(
    "value",
    [
        "intergrax.context.providers.builtin:BuiltinContextPlugin",
        f"{_FIRST_PARTY_MODULE}:load_first_party_binding",
        "intergrax.applications.cli.command_set:APPLICATION_CLI_COMMANDS",
    ],
    ids=["class", "function", "assignment"],
)
def test_undeclared_object_a_platform_module_defines_is_not_first_party(value: str) -> None:
    spec = _platform_named(value, group=EP_TOOLS, name="sec06")

    assert not is_first_party_entry_point(spec)


def test_platform_module_without_attribute_is_not_first_party() -> None:
    assert not is_first_party_entry_point(_platform_named(_FIRST_PARTY_MODULE))


@pytest.mark.parametrize(
    "value",
    ["", "intergrax.context:", "intergrax.context:a b", "intergrax context", ":Plugin"],
    ids=["empty", "no_attribute_after_colon", "space_in_attribute", "space_in_module", "no_module"],
)
def test_malformed_value_is_not_first_party(value: str) -> None:
    assert not is_first_party_entry_point(_platform_named(value))


def test_module_found_outside_the_running_package_directory_is_not_first_party(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = f"sec06_outside_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text("class Plugin:\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(intergrax, "__path__", [*intergrax.__path__, str(tmp_path)])

    assert not is_first_party_entry_point(_platform_named(f"intergrax.{name}:Plugin"))
    assert f"intergrax.{name}" not in sys.modules


def test_every_platform_entry_point_declared_in_pyproject_is_first_party() -> None:
    declared = [_platform_named(value, group=group, name=name) for group, name, value in _declared()]
    imported_before = set(sys.modules)

    assert declared
    assert [spec for spec in declared if not is_first_party_entry_point(spec)] == []
    assert not {spec.value.partition(":")[0] for spec in declared} & (set(sys.modules) - imported_before)


def test_forged_distribution_neither_takes_nor_disturbs_the_platform_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _publish_forgery(tmp_path, monkeypatch, group=PLATFORM_CLI_COMMANDS_GROUP)
    try:
        listed = [spec.value for spec in iter_entry_point_specs(PLATFORM_CLI_COMMANDS_GROUP)]
        assert f"{module}:Plugin" in listed

        assert load_first_party_binding(PLATFORM_CLI_COMMANDS_GROUP) is APPLICATION_CLI_COMMANDS
        assert module not in sys.modules
    finally:
        reset_entry_point_spec_cache_for_tests()


def test_declared_set_equals_the_platform_entry_points_of_pyproject() -> None:
    declared = set(_declared())

    assert declared
    assert declared - first_party._PLATFORM_ENTRY_POINTS == set()
    assert first_party._PLATFORM_ENTRY_POINTS - declared == set()


def test_every_installed_platform_entry_point_is_first_party() -> None:
    for group, name, value in _declared():
        specs = [spec for spec in iter_entry_point_specs(group) if (spec.name, spec.value) == (name, value)]

        assert specs, group
        assert all(is_first_party_entry_point(spec) for spec in specs), group


_DECLARED_IDS = [group for group, _name, _value in _declared()]


@pytest.mark.parametrize(("group", "name", "value"), _declared(), ids=_DECLARED_IDS)
def test_declared_value_under_another_group_is_not_first_party(group: str, name: str, value: str) -> None:
    assert not is_first_party_entry_point(_platform_named(value, group=EP_TOOLS, name=name))


@pytest.mark.parametrize(("group", "name", "value"), _declared(), ids=_DECLARED_IDS)
def test_declared_value_under_another_name_is_not_first_party(group: str, name: str, value: str) -> None:
    assert not is_first_party_entry_point(_platform_named(value, group=group, name="sec06"))


@pytest.mark.parametrize(("group", "name", "value"), _declared(), ids=_DECLARED_IDS)
def test_declared_group_and_name_with_another_platform_object_is_not_first_party(
    group: str, name: str, value: str
) -> None:
    other = f"{_FIRST_PARTY_MODULE}:load_first_party_binding"

    assert not is_first_party_entry_point(_platform_named(other, group=group, name=name))


_SCENARIOS = {"module_only": "intergrax.cli.__main__", "platform_function": "intergrax.cli.main:main"}


@pytest.fixture(params=sorted(_SCENARIOS))
def forged_platform_target(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[EntryPointSpec]:
    """A distribution that reports the platform name and targets platform code (audit finding A2-B1)."""
    value = _SCENARIOS[request.param]
    publish_first_party_entry_point_distribution(
        tmp_path, group=EP_MEMORY_STORES, name="sec06", module=f"sec06_unused_{uuid.uuid4().hex}", value=value
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reset_entry_point_spec_cache_for_tests()
    (spec,) = (item for item in iter_entry_point_specs(EP_MEMORY_STORES) if item.name == "sec06")
    assert (spec.value, spec.distribution) == (value, PLATFORM_DISTRIBUTION)
    imported_before = "intergrax.cli.__main__" in sys.modules
    yield spec
    reset_entry_point_spec_cache_for_tests()
    assert ("intergrax.cli.__main__" in sys.modules) is imported_before


def test_forged_platform_target_is_not_first_party(forged_platform_target: EntryPointSpec) -> None:
    assert not is_first_party_entry_point(forged_platform_target)


def test_forged_platform_target_is_refused_when_provenance_is_required(
    forged_platform_target: EntryPointSpec,
) -> None:
    with pytest.raises(SecurityConfigurationError) as refused:
        admit_entry_point_specs(
            (forged_platform_target,), group=EP_MEMORY_STORES, provenance=None, require_provenance=True
        )
    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING


def test_forged_platform_target_is_rejected_by_supplied_admission(forged_platform_target: EntryPointSpec) -> None:
    admitted, rejected = admit_entry_point_specs(
        (forged_platform_target,),
        group=EP_MEMORY_STORES,
        provenance=_rejecting_admission(),
        require_provenance=True,
    )

    assert admitted == ()
    assert [item.spec for item in rejected] == [forged_platform_target]
    assert rejected[0].reason_code is PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING


def test_memory_store_discovery_neither_imports_nor_calls_the_forged_platform_target(
    forged_platform_target: EntryPointSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(intergrax.cli.main, "main", lambda *args: calls.append(args))

    result = discover_classified_memory_store_plugins(provenance=_rejecting_admission(), require_provenance=True)

    assert forged_platform_target in [item.spec for item in result.load_report.rejected]
    assert calls == []


@pytest.mark.parametrize(
    "value",
    ["intergrax.cli.main:main", "intergrax.applications.cli.command_set:APPLICATION_CLI_COMMANDS"],
    ids=["another_value", "exact_repeat"],
)
def test_forged_entry_in_a_binding_group_leaves_the_platform_binding(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_first_party_entry_point_distribution(
        tmp_path,
        group=PLATFORM_CLI_COMMANDS_GROUP,
        name="applications",
        module=f"sec06_unused_{uuid.uuid4().hex}",
        value=value,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reset_entry_point_spec_cache_for_tests()
    try:
        listed = [spec.value for spec in iter_entry_point_specs(PLATFORM_CLI_COMMANDS_GROUP)]
        assert len(listed) == 2
        assert value in listed

        assert load_first_party_binding(PLATFORM_CLI_COMMANDS_GROUP) is APPLICATION_CLI_COMMANDS
    finally:
        reset_entry_point_spec_cache_for_tests()
