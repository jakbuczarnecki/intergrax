# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest

from .matrix import NOT_QUALIFIED, matrix


def test_nothing_is_qualified_or_compared_without_records() -> None:
    result = matrix()
    assert {row["qualification"] for row in result["backends"]} == {NOT_QUALIFIED}
    assert {pair["comparison"] for pair in result["pairs"]} == {"NOT COMPARED"}
    assert not result["parity_claimed"]


def test_unknown_backend_is_refused() -> None:
    with pytest.raises(ValueError):
        matrix({"other": []})
