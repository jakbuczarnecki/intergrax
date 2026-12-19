"""PT-G02 / AFS-W3-20: every FRZ-OWN, FRZ-CTR and FRZ-PLG row has a regression gate or a stated residual.

The family inventory (``governance/qualification/frz_evidence_surface_inventory.v1.json``) lists gate modules per
family. This map binds each row to one collected seeded red case. It is evidence routing only: no row is promoted.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_INVENTORY = _REPO_ROOT / "governance" / "qualification" / "frz_evidence_surface_inventory.v1.json"

_REQUIRED_ROWS = tuple(
    [f"FRZ-OWN-{n:02d}" for n in range(1, 6)]
    + [f"FRZ-CTR-{n:02d}" for n in range(1, 7)]
    + [f"FRZ-PLG-{n:02d}" for n in range(1, 9)]
)

_ARCH = "tests/unit/architecture"
_CONSTRUCTION = f"{_ARCH}/test_rw_gates_construction_ownership.py"
_PLUGIN_CONTRACTS = f"{_ARCH}/test_rw_gates_plugin_contracts.py"
_PROVIDER_SWITCH = f"{_ARCH}/test_rw_bnd05_provider_switch_gate.py"
_VENDOR_SDK = "tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py"


@dataclass(frozen=True)
class _Gate:
    path: str
    seeded_red_case: str
    scope: str


@dataclass(frozen=True)
class _Residual:
    reason: str


_ROWS: dict[str, tuple[_Gate, ...] | _Residual] = {
    "FRZ-OWN-01": _Residual(
        "No collected gate maps every major concern to one semantic owner; the ownership manifest is a draft "
        "until its final form is accepted."
    ),
    "FRZ-OWN-02": (
        _Gate(
            f"{_ARCH}/test_rw_gates_contract_census.py",
            "test_nt_own_02_1_census_detects_seeded_second_contract",
            "unratified duplicate contract",
        ),
    ),
    "FRZ-OWN-03": (
        _Gate(_CONSTRUCTION, "test_seeded_rogue_runtime_context_is_reported", "runtime context and loop construction"),
    ),
    "FRZ-OWN-04": (
        _Gate(_CONSTRUCTION, "test_seeded_rogue_nexus_loop_is_reported", "shadow construction of runtime owners only"),
        _Gate(
            "tests/qualification/pdc_x/d1/test_d1_adversarial_lifecycle.py",
            "test_r004_seeded_shadow_registry_in_the_distribution_plane_is_reported",
            "single agent registry authority (PDC-D1-R004)",
        ),
    ),
    "FRZ-OWN-05": (
        _Gate(
            f"{_ARCH}/test_rw_own05_duplicate_mechanisms.py",
            "test_non_mirror_module_with_adapter_factory_would_fail_gate",
            "host LLM resolver only",
        ),
    ),
    "FRZ-CTR-01": (
        _Gate(
            _PROVIDER_SWITCH,
            "test_non_mirror_modules_with_provider_imports_remain_in_scan_scope",
            "provider package imports stay in ratified composition roots",
        ),
    ),
    "FRZ-CTR-02": (_Gate(_VENDOR_SDK, "test_the_scan_reports_a_seeded_violation", "vendor LLM SDK imports"),),
    "FRZ-CTR-03": (
        _Gate(
            f"{_ARCH}/test_rw_typ_ratchet_new_any_fails.py",
            "test_rw_typ_ratchet_new_any_fails",
            "ratchet on new Any in frozen contracts",
        ),
        _Gate(
            f"{_ARCH}/test_rw_ctr03_pseudo_contract_dicts.py",
            "test_seeded_pseudo_contract_dict_is_reported",
            "new untyped string-keyed mappings on the frozen contract surface; pinned sites remain",
        ),
    ),
    "FRZ-CTR-04": (
        _Gate(
            "tests/qualification/pdc_x/d4/test_d4_public_api_manifest.py",
            "test_r014_gate_fails_on_an_undeclared_public_symbol",
            "D4 declared public surface only",
        ),
    ),
    "FRZ-CTR-05": _Residual(
        "No accepted, testable cohesion criterion exists; stating one would change the requirement."
    ),
    "FRZ-CTR-06": (_Gate(_VENDOR_SDK, "test_the_scan_reports_a_seeded_violation", "vendor LLM SDK imports"),),
    "FRZ-PLG-01": (
        _Gate(
            "tests/qualification/pdc_x/d5/test_d5_evaluators.py",
            "test_r005_duplicate_and_non_contract_registration_rejected",
            "evaluator contract registration (NT-PLG-01-1)",
        ),
        _Gate(
            "tests/unit/applications/test_nt_plg_red_first_probes.py",
            "test_nt_plg_01_probe_reports_a_seeded_untenanted_wiring",
            "evaluation wiring registry only",
        ),
    ),
    "FRZ-PLG-02": (
        _Gate(
            "tests/unit/rag/test_rag_plugin_discovery.py",
            "test_external_chunker_entry_point_uses_normal_splitter_and_profile",
            "external chunker without core patch (NT-PLG-02-1); positive witness, mutation-proven in AFS W3-07",
        ),
        _Gate(_PLUGIN_CONTRACTS, "test_nt_plg_02_2_gate_detects_seeded_bypass", "LLM adapter registration path"),
    ),
    "FRZ-PLG-03": (
        _Gate(
            f"{_ARCH}/test_rw_plg03_provider_discovery_owner.py",
            "test_the_scan_reports_a_seeded_second_discovery_site",
            "installed entry point discovery",
        ),
    ),
    "FRZ-PLG-04": (
        _Gate(
            _PROVIDER_SWITCH,
            "test_non_mirror_modules_with_provider_imports_remain_in_scan_scope",
            "provider selection stays in ratified composition roots",
        ),
    ),
    "FRZ-PLG-05": (
        _Gate(
            "tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py",
            "test_rw_plg05_strict_host_wiring_refuses_altered_installed_plugin_file",
            "strict admission of installed plugin files",
        ),
    ),
    "FRZ-PLG-06": (_Gate(_PLUGIN_CONTRACTS, "test_nt_plg_06_1_gate_detects_unlisted_package", "package inventory"),),
    "FRZ-PLG-07": (
        _Gate(_PLUGIN_CONTRACTS, "test_nt_plg_07_1_capability_beyond_manifest_is_refused", "manifest capability bound"),
        _Gate(
            f"{_ARCH}/test_rw_plg07_skill_mcp_integration_self_expansion.py",
            "test_nt_plg_07_2_skill_beyond_manifest_is_refused",
            "skill manifest capability bound",
        ),
    ),
    "FRZ-PLG-08": (
        _Gate(
            f"{_ARCH}/test_rw_plg08_dynamic_registration_scope.py",
            "test_nt_plg_08_1_successful_pass_through_fails",
            "dynamic registration scope",
        ),
    ),
}

# Adding a residual weakens the surface, so the set is pinned here.
_ACCEPTED_RESIDUALS = frozenset({"FRZ-OWN-01", "FRZ-CTR-05"})


def _test_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    }


def _map_violations(rows: dict[str, tuple[_Gate, ...] | _Residual]) -> list[str]:
    violations = [f"{row}: missing" for row in _REQUIRED_ROWS if row not in rows]
    violations += [f"{row}: unknown row" for row in rows if row not in _REQUIRED_ROWS]
    for row, entry in rows.items():
        if isinstance(entry, _Residual):
            if row not in _ACCEPTED_RESIDUALS or not entry.reason.strip():
                violations.append(f"{row}: residual not accepted or without a reason")
            continue
        if not entry:
            violations.append(f"{row}: no gate")
        for gate in entry:
            path = _REPO_ROOT / gate.path
            if not path.is_file() or not path.name.startswith("test_"):
                violations.append(f"{row}: gate module not found: {gate.path}")
            elif gate.seeded_red_case not in _test_names(path):
                violations.append(f"{row}: seeded red case not found: {gate.seeded_red_case}")
    return violations


def test_every_required_row_has_a_gate_or_an_accepted_residual() -> None:
    assert _map_violations(_ROWS) == []


def test_inventory_rows_of_these_families_are_all_mapped() -> None:
    inventory = json.loads(_INVENTORY.read_text(encoding="utf-8"))
    listed = {
        row
        for family in inventory["families"]
        for row in family["frz_rows"]
        if row.startswith(("FRZ-OWN-", "FRZ-CTR-", "FRZ-PLG-"))
    }
    assert listed <= set(_ROWS)


@pytest.mark.parametrize(
    ("row", "entry", "expected"),
    [
        ("FRZ-PLG-03", None, "FRZ-PLG-03: missing"),
        ("FRZ-PLG-03", (), "FRZ-PLG-03: no gate"),
        ("FRZ-PLG-03", _Residual("deferred"), "FRZ-PLG-03: residual not accepted or without a reason"),
        ("FRZ-OWN-01", _Residual(" "), "FRZ-OWN-01: residual not accepted or without a reason"),
        (
            "FRZ-OWN-02",
            (_Gate(f"{_ARCH}/test_absent_gate.py", "test_x", "x"),),
            f"FRZ-OWN-02: gate module not found: {_ARCH}/test_absent_gate.py",
        ),
        (
            "FRZ-OWN-03",
            (_Gate(_CONSTRUCTION, "test_absent_case", "x"),),
            "FRZ-OWN-03: seeded red case not found: test_absent_case",
        ),
    ],
)
def test_seeded_map_defect_is_reported(row: str, entry: tuple[_Gate, ...] | _Residual | None, expected: str) -> None:
    seeded = dict(_ROWS)
    if entry is None:
        del seeded[row]
    else:
        seeded[row] = entry
    assert _map_violations(seeded) == [expected]
