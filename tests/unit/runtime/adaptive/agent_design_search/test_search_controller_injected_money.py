# © Artur Czarnecki. All rights reserved.

"""m-1: injected accounting on the canonical path would record the token proxy as money."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AgentDesignSearchController,
)


def test_injected_accounting_with_canonical_execution_is_refused() -> None:
    unused: Any = object()

    with pytest.raises(ValueError, match="injected accounting"):
        AgentDesignSearchController(
            archive=unused,
            static_gate=unused,
            strategy=unused,
            production_execution=unused,
            evaluator=unused,
            policy=unused,
            task_input="task",
            baseline_merge_strategy=unused,
            admission_context=unused,
            accounting=unused,
        )
