# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-GATE-R1: exact pin of the extension payload schemas, static and order-independent."""

from __future__ import annotations

import json
from pathlib import Path

from tests.qualification.compat_x import _compat_x_extension_schema_gate as gate

_SYNTH_ROUTE = ("intergrax/sdk.py", "register_via_sdk", "synthetic route")

_CLASS_A = """
class A:
    schema_id = "synth.a.v1"
    schema_version = 1
"""
_CLASS_B = """
class B:
    schema_id = "synth.b.v1"
    schema_version = 2
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _tree(root: Path) -> None:
    _write(root, "intergrax/a.py", _CLASS_A + "\ndef reg():\n    register_payload_schema(A, extension=True)\n")
    _write(root, "agents/b.py", _CLASS_B + "\ndef reg():\n    register_payload_schema(B, extension=True)\n")
    _write(
        root,
        "intergrax/sdk.py",
        "def register_via_sdk(schema_cls):\n    return register_payload_schema(schema_cls, extension=True)\n",
    )


def _report(root: Path) -> dict:
    return gate.discover(root, routes=(_SYNTH_ROUTE,))


def _pin(root: Path) -> list[dict]:
    report = _report(root)
    assert report["problems"] == []
    return list(report["registrations"])


def test_real_tree_matches_exact_pin() -> None:
    report = gate.discover()
    verdict = gate.compare(report, gate.EXTENSION_SCHEMA_PIN)
    assert verdict["ok"], json.dumps(verdict, indent=2)


def test_real_tree_pin_covers_both_registries_and_named_routes() -> None:
    registries = {e["registry"] for e in gate.EXTENSION_SCHEMA_PIN}
    routes = {e["route"] for e in gate.EXTENSION_SCHEMA_PIN}
    assert registries == {"extension", "canonical"}
    assert routes == {"direct", "extension_sdk"}
    named = {(p, s) for p, s, _ in gate.DYNAMIC_ROUTES}
    assert ("intergrax/runtime/observability/extension_sdk.py", "register_extension_runtime_payload") in named
    assert len({e["schema_id"] for e in gate.EXTENSION_SCHEMA_PIN}) == len(gate.EXTENSION_SCHEMA_PIN)


def test_report_is_machine_readable_and_deterministic() -> None:
    first = gate.render_json()
    second = gate.render_json()
    assert first == second
    data = json.loads(first)
    assert set(data) == {"report", "verdict"}
    assert data["verdict"]["ok"] is True
    assert {"gate", "roots", "dynamic_routes", "registrations", "problems"} <= set(data["report"])
    for entry in data["report"]["registrations"]:
        assert {"schema_id", "version", "site_path", "site_scope", "registry", "route"} <= set(entry)


def test_discovery_does_not_depend_on_import_state() -> None:
    import intergrax.runtime.security.security_audit_trail  # noqa: F401  pollutes the live registry

    assert gate.compare(gate.discover(), gate.EXTENSION_SCHEMA_PIN)["ok"]


def test_synthetic_clean_tree_is_green(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    assert [e["schema_id"] for e in pin] == ["synth.a.v1", "synth.b.v1"]
    assert gate.compare(_report(tmp_path), pin)["ok"]


def test_negative_added_schema_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path,
        "intergrax/c.py",
        '\nclass C:\n    schema_id = "synth.c.v1"\n    schema_version = 1\n\n'
        "def reg():\n    register_payload_schema(C, extension=True)\n",
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert [k[0] for k in verdict["added"]] == ["synth.c.v1"]


def test_negative_removed_schema_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    (tmp_path / "agents/b.py").unlink()
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert [k[0] for k in verdict["removed"]] == ["synth.b.v1"]


def test_negative_substituted_schema_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path,
        "intergrax/a.py",
        _CLASS_A.replace("synth.a.v1", "synth.z.v1") + "\ndef reg():\n    register_payload_schema(A, extension=True)\n",
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert [k[0] for k in verdict["added"]] == ["synth.z.v1"]
    assert [k[0] for k in verdict["removed"]] == ["synth.a.v1"]


def test_negative_changed_version_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path,
        "agents/b.py",
        _CLASS_B.replace("schema_version = 2", "schema_version = 3")
        + "\ndef reg():\n    register_payload_schema(B, extension=True)\n",
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert [k[0] for k in verdict["changed"]] == ["synth.b.v1"]


def test_negative_moved_registration_site_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path, "intergrax/a.py", _CLASS_A + "\ndef other_scope():\n    register_payload_schema(A, extension=True)\n"
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert verdict["added"] and verdict["removed"]


def test_negative_unresolvable_site_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(tmp_path, "intergrax/d.py", "def reg(make):\n    register_payload_schema(make(), extension=True)\n")
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert verdict["problems"] and "not a plain class name" in verdict["problems"][0]


def test_negative_unnamed_dynamic_route_is_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path, "intergrax/e.py", "def sneaky(schema_cls):\n    register_payload_schema(schema_cls, extension=True)\n"
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert "not named in DYNAMIC_ROUTES" in verdict["problems"][0]


def test_negative_unresolvable_schema_id_and_flag_are_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(
        tmp_path,
        "intergrax/f.py",
        "class F:\n    schema_id = make_id()\n    schema_version = 1\n\n"
        "def reg():\n    register_payload_schema(F, extension=True)\n",
    )
    _write(
        tmp_path,
        "intergrax/g.py",
        _CLASS_A.replace("A", "G").replace("synth.a", "synth.g")
        + "\ndef reg(flag):\n    register_payload_schema(G, extension=flag)\n",
    )
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert len(verdict["problems"]) == 2


def test_negative_registry_dict_touch_and_missing_route_are_red(tmp_path: Path) -> None:
    _tree(tmp_path)
    pin = _pin(tmp_path)
    _write(tmp_path, "intergrax/h.py", "def poke(cls):\n    _EXTENSION_REGISTRY[cls.schema_id] = cls\n")
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert "touches the payload registry dicts" in verdict["problems"][0]
    (tmp_path / "intergrax/sdk.py").write_text("def renamed(x):\n    return x\n", encoding="utf-8")
    verdict = gate.compare(_report(tmp_path), pin)
    assert not verdict["ok"]
    assert any("route moved or changed" in p for p in verdict["problems"])


def test_dynamic_route_callers_are_resolved_to_their_class(tmp_path: Path) -> None:
    _tree(tmp_path)
    _write(tmp_path, "intergrax/a.py", _CLASS_A + "\ndef reg():\n    register_payload_schema(A, extension=True)\n")
    _write(
        tmp_path,
        "agents/caller.py",
        _CLASS_B.replace("B", "K").replace("synth.b", "synth.k")
        + "\ndef reg():\n    PayloadSchemaRegistry.register_runtime_extension(K, event_kind='x')\n",
    )
    entries = {e["schema_id"]: e for e in _report(tmp_path)["registrations"]}
    assert entries["synth.k.v1"]["route"] == "extension_sdk"
    assert entries["synth.k.v1"]["registry"] == "extension"
