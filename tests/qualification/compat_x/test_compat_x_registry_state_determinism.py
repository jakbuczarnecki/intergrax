# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-GATE-R1 (F1): the inventory is measured in a defined registry state, fail closed."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator

import pytest
from tests.qualification.compat_x import _compat_x_clean_registry_state as state
from tests.qualification.compat_x import _compat_x_closed_world as closed_world

_POLLUTER_ID = "security.audit_entry.v1"


@pytest.fixture
def fresh_state_cache() -> Iterator[None]:
    state.clean_registry_state.cache_clear()
    yield
    state.clean_registry_state.cache_clear()


def test_mechanism_is_in_force_for_every_registry_reader() -> None:
    assert state.uninstalled_targets() == []


def test_polluted_process_registry_gives_the_clean_event_candidates() -> None:
    clean_ids = set(state.clean_list_registered_payload_schema_ids())
    assert _POLLUTER_ID not in clean_ids

    import intergrax.runtime.security.security_audit_trail  # noqa: F401  registers an extension schema
    from intergrax.runtime.events.payload_registry import list_registered_payload_schema_ids

    assert _POLLUTER_ID in list_registered_payload_schema_ids()  # the live registry is polluted
    candidates = closed_world._registry_event_candidates()
    assert {c.candidate_id for c in candidates} == {f"event.payload.{i}" for i in clean_ids}
    assert len(candidates) == len(clean_ids)


def test_clean_state_is_a_fresh_process_answer_with_canonical_and_extension_split() -> None:
    canonical, extension = state.clean_registry_state()
    assert canonical and not set(canonical) & set(extension)
    assert state.clean_list_registered_payload_schema_ids(include_extensions=False) == list(canonical)
    assert state.clean_list_registered_payload_schema_ids() == [*canonical, *extension]


def test_failing_child_fails_closed_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, fresh_state_cache: None
) -> None:
    def failing_run(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=3, stdout="", stderr="boom")

    monkeypatch.setattr(state.subprocess, "run", failing_run)
    with pytest.raises(state.CleanRegistryStateError, match="not established: exit 3"):
        state.clean_list_registered_payload_schema_ids()


def test_missing_sentinel_and_empty_state_fail_closed(monkeypatch: pytest.MonkeyPatch, fresh_state_cache: None) -> None:
    def silent_run(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="nothing", stderr="")

    monkeypatch.setattr(state.subprocess, "run", silent_run)
    with pytest.raises(state.CleanRegistryStateError, match="0 sentinel lines"):
        state.clean_registry_state()
    state.clean_registry_state.cache_clear()

    def empty_run(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        out = state._SENTINEL + '{"canonical": [], "extension": []}'
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(state.subprocess, "run", empty_run)
    with pytest.raises(state.CleanRegistryStateError, match="empty"):
        state.clean_registry_state()


def test_timeout_fails_closed(monkeypatch: pytest.MonkeyPatch, fresh_state_cache: None) -> None:
    def timing_out(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(state.subprocess, "run", timing_out)
    with pytest.raises(state.CleanRegistryStateError, match="not established"):
        state.clean_registry_state()


def test_install_fails_closed_when_a_reader_disappears(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(closed_world, "list_registered_payload_schema_ids")
    with pytest.raises(state.CleanRegistryStateError, match="no longer reads the registry"):
        state.install()


def test_unpatched_reader_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.runtime.events.payload_registry import list_registered_payload_schema_ids

    monkeypatch.setattr(closed_world, "list_registered_payload_schema_ids", list_registered_payload_schema_ids)
    assert state.uninstalled_targets() == [
        "tests.qualification.compat_x._compat_x_closed_world.list_registered_payload_schema_ids"
    ]


_WITNESS_SENTINEL = "IGX_UNPROTECTED_WITNESS="
_WITNESS_CODE = (
    "import json\n"
    "import tests.qualification.compat_x._compat_x_closed_world as cw\n"
    "from tests.qualification.compat_x import _compat_x_clean_registry_state as state\n"
    "import intergrax.runtime.security.security_audit_trail  # noqa: F401  the polluting module\n"
    "without_conftest = [c.candidate_id for c in cw._registry_event_candidates()]\n"
    "state.install()\n"
    "protected = [c.candidate_id for c in cw._registry_event_candidates()]\n"
    "from intergrax.runtime.events.payload_registry import list_registered_payload_schema_ids\n"
    "cw.list_registered_payload_schema_ids = list_registered_payload_schema_ids  # the reader the repair removed\n"
    "unprotected = [c.candidate_id for c in cw._registry_event_candidates()]\n"
    "seen = {'unprotected': unprotected, 'protected': protected, 'without_conftest': without_conftest}\n"
    f"print({_WITNESS_SENTINEL!r} + json.dumps(seen))"
)


def test_unprotected_run_with_the_polluter_differs_from_the_protected_one() -> None:
    """ECS-S2-01 F6: in a child process (no state leaks into this one) a live reader counts more than the classifier."""
    done = subprocess.run(
        [sys.executable, "-c", _WITNESS_CODE],
        cwd=state._REPO_ROOT,
        env=state._child_env(),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith(_WITNESS_SENTINEL)]
    assert len(lines) == 1, done.stdout
    seen = json.loads(lines[0][len(_WITNESS_SENTINEL) :])
    polluter_candidate = f"event.payload.{_POLLUTER_ID}"
    assert polluter_candidate in seen["unprotected"]
    assert polluter_candidate not in seen["protected"]
    assert len(seen["unprotected"]) > len(seen["protected"])
    assert set(seen["unprotected"]) - set(seen["protected"]) == {polluter_candidate}
    assert seen["without_conftest"] == seen["protected"]
