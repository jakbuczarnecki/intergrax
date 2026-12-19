# © Artur Czarnecki. All rights reserved.

"""FRZ-REG-04 — allowlist inventory with justification and minimality check (F11 gate families).

Consumer only: the owning gates keep their SSOT. Each allowlist declares a justification; the
minimality check requires every entry to be hit by a real usage/violation at the current tree
(an entry that is no longer hit is stale and fails).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Reg04Allowlist:
    allowlist_id: str
    owner_gate: str
    frz_criteria: tuple[str, ...]
    justification: str
    entries: frozenset[str]
    hit_entries: Callable[[], frozenset[str]]
    entry_justifications: Mapping[str, str] = field(default_factory=dict)


def evaluate_allowlist(spec: Reg04Allowlist) -> list[str]:
    violations: list[str] = []
    hits = spec.hit_entries()
    for entry in sorted(spec.entries):
        if not (spec.justification.strip() or spec.entry_justifications.get(entry, "").strip()):
            violations.append(f"{spec.allowlist_id}: unjustified entry {entry!r}")
        if entry not in hits:
            violations.append(f"{spec.allowlist_id}: never-hit (stale) entry {entry!r}")
    return violations


def _nexus_importers() -> Reg04Allowlist:
    from tests.qualification.harness_01.nexus_import_inventory import (
        HARNESS_01_HIGHER_LAYER_NEXUS_IMPORTER_ROWS,
        HARNESS_01_HIGHER_LAYER_NEXUS_IMPORTERS,
    )
    from tests.qualification.harness_01.test_harness_01_gates import _collect_higher_layer_nexus_import_files

    per_entry = {
        row.path: f"{row.owner_layer}: {row.reason} | evidence: {row.evidence}"
        for row in HARNESS_01_HIGHER_LAYER_NEXUS_IMPORTER_ROWS
        if row.reason.strip() and row.owner_layer.strip() and row.evidence.strip()
    }
    return Reg04Allowlist(
        allowlist_id="HARNESS-QINF-NEXUS-IMPORTERS",
        owner_gate="tests/qualification/harness_01/test_harness_01_gates.py",
        frz_criteria=("FRZ-REG-04", "FRZ-REG-05"),
        justification=(
            "Closed-world classification of higher-layer Nexus importers; each row has owner layer, reason, evidence."
        ),
        entries=frozenset(HARNESS_01_HIGHER_LAYER_NEXUS_IMPORTERS),
        hit_entries=lambda: frozenset(_collect_higher_layer_nexus_import_files()),
        entry_justifications=per_entry,
    )


def _invoker_callsites() -> Reg04Allowlist:
    from tests.qualification.harness_01.catalog import HARNESS_01_AUTHORIZED_RUNTIME_TOOL_INVOKER_CALLSITE_FILES
    from tests.qualification.harness_01.test_harness_01_gates import _collect_production_governed_invoker_callsites

    return Reg04Allowlist(
        allowlist_id="HARNESS-QINF-AUTHORIZED-INVOKER-CALLSITES",
        owner_gate="tests/qualification/harness_01/test_harness_01_gates.py",
        frz_criteria=("FRZ-REG-04", "FRZ-REG-05"),
        justification=(
            "Authorized production call sites of the governed "
            "runtime tool invoker (HARNESS-01 qualification inventory)."
        ),
        entries=frozenset(HARNESS_01_AUTHORIZED_RUNTIME_TOOL_INVOKER_CALLSITE_FILES),
        hit_entries=lambda: frozenset(_collect_production_governed_invoker_callsites().keys()),
    )


def _invoker_references() -> Reg04Allowlist:
    from tests.qualification.harness_01.catalog import HARNESS_01_RUNTIME_TOOL_INVOKER_REFERENCE_ALLOWLIST
    from tests.qualification.harness_01.test_harness_01_gates import _collect_runtime_tool_invoker_reference_files

    return Reg04Allowlist(
        allowlist_id="HARNESS-QINF-INVOKER-REFERENCE-FILES",
        owner_gate="tests/qualification/harness_01/test_harness_01_gates.py",
        frz_criteria=("FRZ-REG-04", "FRZ-REG-05"),
        justification=(
            "Classified non-call references to the runtime tool invoker (HARNESS-01 qualification inventory)."
        ),
        entries=frozenset(HARNESS_01_RUNTIME_TOOL_INVOKER_REFERENCE_ALLOWLIST),
        hit_entries=lambda: frozenset(_collect_runtime_tool_invoker_reference_files()),
    )


def _contracts_runtime_imports() -> Reg04Allowlist:
    from testing_support.architecture.contracts_runtime_layer_boundary import (
        reconcile_contracts_runtime_import_allowlist,
    )
    from testing_support.architecture.contracts_runtime_layer_boundary.allowlist import (
        CONTRACTS_RUNTIME_IMPORT_ALLOWLIST,
    )

    entries = frozenset(CONTRACTS_RUNTIME_IMPORT_ALLOWLIST)

    def _hit() -> frozenset[str]:
        stale = set(reconcile_contracts_runtime_import_allowlist(_REPO_ROOT).stale_allowlist_entries)
        return frozenset(entries - stale)

    return Reg04Allowlist(
        allowlist_id="HARDENING-3-CONTRACTS-RUNTIME-IMPORTS",
        owner_gate="tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py",
        frz_criteria=("FRZ-REG-04", "FRZ-REG-05", "FRZ-BND-02"),
        justification=(
            "Documented deferred contract->runtime import couplings "
            "(LAYER_BOUNDARY_HARDENING.md); empty means no exemption."
        ),
        entries=entries,
        hit_entries=_hit,
    )


def _ebh_public_contract_debt() -> Reg04Allowlist:
    from testing_support.architecture.public_contract_boundary import evaluate_public_contract_dependency_boundary
    from testing_support.architecture.public_contract_boundary.debt_registry import PUBLIC_CONTRACT_DEPENDENCY_DEBT

    per_entry = {
        entry.finding_id: (
            f"{entry.rule_id.value}: {entry.source_module} -> {entry.forbidden_import_module}; "
            f"removal stage {entry.removal_stage.value}"
        )
        for entry in PUBLIC_CONTRACT_DEPENDENCY_DEBT
    }

    def _hit() -> frozenset[str]:
        stale = {e.finding_id for e in evaluate_public_contract_dependency_boundary(_REPO_ROOT).stale_debt_entries}
        return frozenset(per_entry) - stale

    return Reg04Allowlist(
        allowlist_id="EBH-2I-PUBLIC-CONTRACT-DEPENDENCY-DEBT",
        owner_gate="tests/unit/architecture/test_ebh_2i_final_rescan_gate.py",
        frz_criteria=("FRZ-REG-04", "FRZ-REG-02", "FRZ-BND-01"),
        justification="Registered public-contract dependency debt; each entry names rule, modules and removal stage.",
        entries=frozenset(per_entry),
        hit_entries=_hit,
        entry_justifications=per_entry,
    )


def reg04_allowlist_inventory() -> tuple[Reg04Allowlist, ...]:
    return (
        _nexus_importers(),
        _invoker_callsites(),
        _invoker_references(),
        _contracts_runtime_imports(),
        _ebh_public_contract_debt(),
    )
