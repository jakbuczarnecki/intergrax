# © Artur Czarnecki. All rights reserved.

"""SFP-S15-02: source code of a hand-built version is never an input, however it arrives."""

from __future__ import annotations

import pytest

from agents.scenario_factory.takeover.errors import TakeoverRefusalCode, TakeoverRefused
from agents.scenario_factory.tests.takeover.support import description, take

pytestmark = pytest.mark.unit

_PYTHON = "def refund(order):\n    return order.total\n"


@pytest.mark.parametrize("origin", ["app/refund.py", "app/refund.PY", "web/page.tsx", "run.ipynb", "deploy.sh"])
def test_a_code_file_is_refused_by_its_name(origin: str) -> None:
    with pytest.raises(TakeoverRefused) as refused:
        take(description("Just words.\n", origin=origin))
    assert refused.value.code is TakeoverRefusalCode.SOURCE_CODE


@pytest.mark.parametrize(
    "text",
    [
        _PYTHON,
        "### Real problem\n\nPay late.\n\n" + _PYTHON,
        "```python\nx = 1\n```\n",
        "> class RefundService:\n>     pass\n",
        "- from app.domain import Order\n",
        "1. import app.domain.orders\n",
        "    async def handle(self):\n",
        "public class Refund {\n",
        "SELECT id FROM orders\n",
        "#!/usr/bin/env python\n",
        "const total = 1\nif (total > 0) {\nsend(total);\n",
        "x = load(path)\ny = check(x)\nreturn y\n",
    ],
    ids=lambda value: value.strip().splitlines()[-1][:30],
)
def test_code_renamed_or_pasted_into_a_document_is_refused(text: str) -> None:
    with pytest.raises(TakeoverRefused) as refused:
        take(description(text, origin="docs/description.md"))
    assert refused.value.code is TakeoverRefusalCode.SOURCE_CODE
    assert "line " in str(refused.value)


def test_prose_that_sounds_like_code_is_accepted() -> None:
    record = take(
        description(
            "### Real problem\n\n"
            "- Orders come from upstream import data every day.\n"
            "- compatibility requirements (same voltage, form factor);\n"
            "- Return the goods to the warehouse.\n"
            "- If the amount is high, ask a manager.\n"
            "- Class of service: premium.\n"
        )
    )

    assert len(record.statements) == 5


def test_an_unsupported_format_is_refused_with_its_code() -> None:
    with pytest.raises(TakeoverRefused) as refused:
        take(description(origin="offer.docx"))
    assert refused.value.code is TakeoverRefusalCode.UNSUPPORTED_FORMAT
