# © Artur Czarnecki. All rights reserved.

"""The rule pack of the Reconciliation family: one version, one digest, one entry point for both cases."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import localcontext
from pathlib import Path
from types import MappingProxyType
from typing import Final

from intergrax.contracts.validation import compute_sha256_content_digest

from .case import Case, CaseKind
from .invoice_to_order import evaluate_invoices
from .outcome import EXACT, Outcome
from .time_to_contract import evaluate_time

RULE_PACK_ID: Final = "sfx_reconciliation"
RULE_PACK_VERSION: Final = "1.0.1"
#: Who wrote the rules; none of them may have labelled the set the pack is measured on.
RULE_PACK_AUTHORS: Final = ("sfx-w6a",)
#: The modules whose content is the rule pack.
RULE_MODULES: Final = (
    "case.py",
    "outcome.py",
    "netting.py",
    "invoice_to_order.py",
    "time_to_contract.py",
    "cover.py",
    "pack.py",
)

_RULES: Final[Mapping[CaseKind, Callable[[Case], Outcome]]] = MappingProxyType(
    {"INVOICE_TO_ORDER": evaluate_invoices, "TIME_TO_CONTRACT": evaluate_time}
)


def module_text(name: str) -> str:
    """The source of one module of the package, with one spelling of line ends."""
    return (Path(__file__).parent / name).read_text(encoding="utf-8").replace("\r\n", "\n")


def rule_pack_content() -> bytes:
    return "".join(f"== {name}\n{module_text(name)}" for name in RULE_MODULES).encode("utf-8")


def rule_pack_digest() -> str:
    return compute_sha256_content_digest(rule_pack_content())


def evaluate(case: Case) -> Outcome:
    """The same case gives the same outcome: no clock, no random choice, no model."""
    with localcontext(EXACT):
        return _RULES[case.kind](case)
