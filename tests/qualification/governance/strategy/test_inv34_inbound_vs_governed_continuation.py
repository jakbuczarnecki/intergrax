# © Artur Czarnecki. All rights reserved.

"""INV-34: inbound interaction and governed continuation are distinct contracts."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.contracts.governed_continuation import (
    GovernedContinuationRequest,
    compose_continuation_interrupt,
)
from intergrax.integrations.contracts.inbound_interaction import InboundInteraction
from pydantic import ValidationError

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[4]
INBOUND_MODULE = "intergrax/integrations/contracts/inbound_interaction.py"
CONTINUATION_MODULE = "intergrax/contracts/governed_continuation.py"


def _imported_modules(rel: str) -> set[str]:
    tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _sample_inbound() -> InboundInteraction:
    return InboundInteraction(channel="chat", tenant_id="t1", user_id="u1", message="approve it")


def test_contract_types_are_distinct_and_unrelated() -> None:
    assert InboundInteraction is not GovernedContinuationRequest
    assert not issubclass(InboundInteraction, GovernedContinuationRequest)
    assert not issubclass(GovernedContinuationRequest, InboundInteraction)


def test_contract_modules_do_not_import_each_other() -> None:
    assert not any("governed_continuation" in m for m in _imported_modules(INBOUND_MODULE))
    assert not any("inbound_interaction" in m for m in _imported_modules(CONTINUATION_MODULE))


def test_inbound_interaction_is_not_accepted_as_governed_continuation() -> None:
    inbound = _sample_inbound()
    assert not isinstance(inbound, GovernedContinuationRequest)
    with pytest.raises(ValidationError):
        GovernedContinuationRequest.model_validate(inbound)
    with pytest.raises(ValidationError):
        GovernedContinuationRequest.model_validate(inbound.model_dump())


def test_continuation_composition_rejects_inbound_interaction() -> None:
    # The composer reads continuation fields (reason, ...) that an inbound
    # envelope does not carry; it must fail, not coerce.
    with pytest.raises(AttributeError):
        compose_continuation_interrupt(_sample_inbound())  # type: ignore[arg-type]
