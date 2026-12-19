# © Artur Czarnecki. All rights reserved.

"""Caller-level proof for EQOA-A4-039 (ECS-S5-27-DW1): the two ``ProofReceipt`` names are never confused.

Two models share the name ``ProofReceipt`` (execution evidence ``execution_evidence.proof_receipt.v1`` and
DocumentStore proofs ``intergrax.proof_receipt.v1``) and two definitions share ``ProofReceiptStore``
(the proofs store class and the governed-contractor host ``Protocol``). This guard scans every Python
file that mentions the name and fails when a module mixes the two families:

* no module imports ``ProofReceipt`` from both homes;
* a consumer of the proofs ``ProofReceiptStore`` takes ``ProofReceipt`` only from the proofs home;
* a consumer of the host ``ProofReceiptStore`` takes no proofs ``ProofReceipt`` (it types receipts through
  the execution-evidence alias ``ExecutionEvidenceProofReceipt``).

It decides nothing about renaming; it pins that the collision stays a name collision at caller level.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ROOTS = ("intergrax", "agents", "applications", "tests", "testing_support", "scripts")

EVIDENCE_RECEIPT = "intergrax.contracts.execution_evidence.receipt"
PROOFS_CONTRACTS = "intergrax.proofs.receipts.contracts"
PROOFS_STORE = "intergrax.proofs.receipts.store"
HOST_STORES = "governed_contractor_application.host.stores"
_THIS_FILE = Path(__file__).resolve()


def _scan(roots: tuple[str, ...], repo_root: Path) -> tuple[dict[str, set[tuple[str, str]]], list[str]]:
    imports: dict[str, set[tuple[str, str]]] = {}
    defs: list[str] = []
    for root in roots:
        base = repo_root / root
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if path.resolve() == _THIS_FILE:
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if "ProofReceipt" not in source:
                continue
            relative = path.relative_to(repo_root).as_posix()
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    for alias in node.names:
                        if alias.name in {"ProofReceipt", "ProofReceiptStore"}:
                            imports.setdefault(relative, set()).add((alias.name, node.module))
                elif isinstance(node, ast.ClassDef) and node.name in {"ProofReceipt", "ProofReceiptStore"}:
                    defs.append(f"{node.name}@{relative}")
    return imports, defs


def _violations(imports: dict[str, set[tuple[str, str]]]) -> list[str]:
    found: list[str] = []
    for file, pairs in sorted(imports.items()):
        receipt_homes = {module for name, module in pairs if name == "ProofReceipt"}
        store_homes = {module for name, module in pairs if name == "ProofReceiptStore"}
        if {EVIDENCE_RECEIPT, PROOFS_CONTRACTS} <= receipt_homes:
            found.append(f"{file}: ProofReceipt imported from both homes")
        if PROOFS_STORE in store_homes and EVIDENCE_RECEIPT in receipt_homes:
            found.append(f"{file}: proofs ProofReceiptStore with the execution-evidence ProofReceipt")
        if HOST_STORES in store_homes and PROOFS_CONTRACTS in receipt_homes:
            found.append(f"{file}: host ProofReceiptStore with the proofs ProofReceipt")
    return found


def test_the_four_definitions_exist_and_are_the_only_ones() -> None:
    _imports, defs = _scan(_ROOTS, _REPO_ROOT)
    assert sorted(defs) == [
        "ProofReceipt@intergrax/contracts/execution_evidence/receipt.py",
        "ProofReceipt@intergrax/proofs/receipts/contracts.py",
        "ProofReceiptStore@applications/governed_contractor_application/host/stores.py",
        "ProofReceiptStore@intergrax/proofs/receipts/store.py",
    ]


def test_the_two_receipt_models_have_distinct_schemas() -> None:
    from intergrax.contracts.execution_evidence.receipt import ProofReceipt as EvidenceReceipt
    from intergrax.proofs.receipts.contracts import ProofReceipt as ProofsReceipt

    assert EvidenceReceipt is not ProofsReceipt
    evidence_schema = EvidenceReceipt.model_fields["schema_id"].default
    proofs_schema = ProofsReceipt.model_fields["schema_version"].default
    assert (evidence_schema, proofs_schema) == ("execution_evidence.proof_receipt.v1", "intergrax.proof_receipt.v1")
    assert "schema_version" not in EvidenceReceipt.model_fields
    assert "schema_id" not in ProofsReceipt.model_fields


def test_no_caller_mixes_the_two_receipt_families() -> None:
    imports, _defs = _scan(_ROOTS, _REPO_ROOT)
    importers = {module for pairs in imports.values() for _name, module in pairs}
    assert {EVIDENCE_RECEIPT, PROOFS_CONTRACTS, PROOFS_STORE, HOST_STORES} <= importers
    assert _violations(imports) == []


def test_negative_control_seeded_mixed_caller_is_reported() -> None:
    seeded = {
        "seed/both_homes.py": {("ProofReceipt", EVIDENCE_RECEIPT), ("ProofReceipt", PROOFS_CONTRACTS)},
        "seed/proofs_store_evidence_receipt.py": {
            ("ProofReceiptStore", PROOFS_STORE),
            ("ProofReceipt", EVIDENCE_RECEIPT),
        },
        "seed/host_store_proofs_receipt.py": {("ProofReceiptStore", HOST_STORES), ("ProofReceipt", PROOFS_CONTRACTS)},
        "seed/clean.py": {("ProofReceiptStore", PROOFS_STORE), ("ProofReceipt", PROOFS_CONTRACTS)},
    }
    assert len(_violations(seeded)) == 3
    assert not any(line.startswith("seed/clean.py") for line in _violations(seeded))
