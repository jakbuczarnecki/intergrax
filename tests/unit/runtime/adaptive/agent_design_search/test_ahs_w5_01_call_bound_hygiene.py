# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: safety properties of the call bound that stay true without reflection or lazy imports."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.execution.budget.call_bound import (
    CallAdmission,
    GuardedStream,
    admit_model_call,
    estimate_input_tokens_upper_bound,
    peek_call_token_bound,
)
from intergrax.runtime.execution.budget.call_charge_context import activate_admission, deactivate_admission
from intergrax.runtime.execution.budget.consumption import consume_llm_token_usage
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w5_01_call_bound import _MSG, _N, _arm, _FakeAdapter

pytestmark = [pytest.mark.unit]

_OVERHEAD = estimate_input_tokens_upper_bound((), {})


class _Slotted:
    """No ``__dict__``, no model dump, no schema: only ``repr`` reaches its content."""

    __slots__ = ("secret",)

    def __init__(self, secret: str) -> None:
        self.secret = secret

    def __repr__(self) -> str:
        return "x" * 40


@dataclass
class _Holder:
    text: str
    nested: list[str] = field(default_factory=list)


class _Dumpable:
    def model_dump(self) -> dict[str, str]:
        return {"k": "v" * 30}


class _BrokenDump:
    def model_dump(self) -> dict[str, str]:
        raise RuntimeError("dump failed")


class _SchemaType:
    @classmethod
    def model_json_schema(cls) -> dict[str, str]:
        return {"title": "S" * 50}


def _bytes_of(value: object) -> int:
    return estimate_input_tokens_upper_bound((value,), {}) - _OVERHEAD


def test_an_unrecognised_value_is_never_counted_as_zero_bytes() -> None:
    assert _bytes_of(_Slotted("s")) >= 40  # falls back to repr, never 0
    assert _bytes_of(_BrokenDump()) > 0  # a failing dump is charged a large fixed amount
    assert _bytes_of(object()) > 0


def test_dataclass_model_dump_and_schema_content_is_counted() -> None:
    assert _bytes_of(_Holder("a" * 100, ["b" * 50])) >= 150
    assert _bytes_of(_Dumpable()) >= 30
    assert _bytes_of(_SchemaType) >= 50


def test_a_cycle_is_charged_a_large_fixed_amount_and_not_zero() -> None:
    loop: list[object] = []
    loop.append(loop)
    assert _bytes_of(loop) >= 100_000


def _gen() -> Iterator[str]:
    yield "a"
    yield "b"


def test_stream_started_state_follows_the_generator_state() -> None:
    adapter = _FakeAdapter()
    with _arm(50_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        for make, advance, expected_started in (
            (_gen, False, False),  # created, not advanced: nothing dispatched
            (_gen, True, True),  # suspended at a yield
        ):
            admission = _admit(adapter)
            generator = make()
            if advance:
                next(generator)
            stream = GuardedStream(generator, admission)
            assert stream._started is expected_started
            stream.close()
        # closed generator and a plain iterable count as started
        closed = _gen()
        closed.close()
        assert GuardedStream(closed, _admit(adapter))._started is True
        assert GuardedStream(iter(["x"]), _admit(adapter))._started is True
        assert GuardedStream(["x"], _admit(adapter))._started is True
        assert bound._book.reserved >= 0


def _admit(adapter: _FakeAdapter) -> CallAdmission:
    admission = admit_model_call(100, input_tokens=_N)
    assert admission is not None
    return admission


def test_closing_an_unstarted_stream_charges_nothing_and_a_started_one_its_worst_case() -> None:
    adapter = _FakeAdapter()
    with _arm(50_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        GuardedStream(_gen(), _admit(adapter)).close()
        assert bound.consumed_tokens() == 0
        started = _gen()
        next(started)
        GuardedStream(started, _admit(adapter)).close()
        assert bound.consumed_tokens() == _N + 100
        assert bound._book.reserved == 0


def test_a_stream_closes_its_inner_iterator_and_stops_iteration_settles() -> None:
    adapter = _FakeAdapter()
    with _arm(50_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        inner = _gen()
        stream = GuardedStream(inner, _admit(adapter))
        assert list(stream) == ["a", "b"]
        assert bound._book.reserved == 0
        assert bound.consumed_tokens() == _N + 100  # no usage was reported: worst case


def test_provider_usage_charged_through_consumption_credits_the_call_in_progress() -> None:
    adapter = _FakeAdapter()
    with _arm(50_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        admission = _admit(adapter)
        token = activate_admission(admission)
        try:
            consume_llm_token_usage(input_tokens=10, output_tokens=5, total_tokens=15)
        finally:
            deactivate_admission(token)
        assert admission.charged == 15
        # Outside a call nothing is credited and nothing fails.
        consume_llm_token_usage(input_tokens=1, output_tokens=1, total_tokens=2)
        assert admission.charged == 15
        admission.release()


class _Override(_FakeAdapter):
    """Overrides a bounded method and delegates to the parent one."""

    def generate_messages(self, messages: Any, **kwargs: Any) -> LLMAdapterResponse:
        return super().generate_messages(messages, **kwargs)


class _OverrideOnly(_FakeAdapter):
    """Overrides a bounded method without calling the parent."""

    def generate_messages(self, messages: Any, **kwargs: Any) -> LLMAdapterResponse:
        del messages
        self.dispatched.append(kwargs.get("max_tokens"))
        return LLMAdapterResponse(content="ok")


class _Inherits(_FakeAdapter):
    """Overrides nothing: reuses the parent's wrapped methods."""


class _Alias(_FakeAdapter):
    generate_messages = _FakeAdapter.generate_messages  # an already wrapped function


def test_every_subclass_gets_the_bound_including_one_that_overrides_a_method() -> None:
    with _arm(50_000, 1_000):
        for cls in (_Override, _OverrideOnly, _Inherits, _Alias):
            adapter = cls()
            adapter.generate_messages(_MSG, max_tokens=5_000)
            assert adapter.dispatched == [1_000 - _N], cls.__name__  # capped to the ceiling less the input


def test_a_subclass_that_calls_its_parent_is_admitted_once_and_one_alias_is_not_wrapped_twice() -> None:
    with _arm(50_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        _Override().generate_messages(_MSG, max_tokens=500)
        _Alias().generate_messages(_MSG, max_tokens=500)
        assert bound.calls_admitted() == 2
        assert bound.consumed_tokens() == 2 * (_N + 500)
        assert _Alias.generate_messages is _FakeAdapter.generate_messages


def test_a_subclass_override_is_refused_before_dispatch_when_nothing_is_left() -> None:
    adapter = _OverrideOnly()
    with _arm(_N, None):
        with pytest.raises(BudgetExceededError):
            adapter.generate_messages(_MSG, max_tokens=10)
    assert adapter.dispatched == []
