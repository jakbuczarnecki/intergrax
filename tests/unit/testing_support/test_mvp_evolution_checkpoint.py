# © Artur Czarnecki. All rights reserved.

"""``mvp simulate`` marks only its pytest child as a checkpoint launcher and refuses an empty ``-k``."""

from __future__ import annotations

import argparse
import subprocess

import pytest
from intergrax.cli import mvp_evolution
from testing_support import checkpoint


def test_inline_checkpoint_literal_equals_the_helper_constant_and_value() -> None:
    assert mvp_evolution.CHECKPOINT_ENV == checkpoint.CHECKPOINT_ENV
    assert checkpoint.child_env({}, base={})[checkpoint.CHECKPOINT_ENV] == "launcher"


def test_simulate_marks_only_the_child_and_runs_the_expression(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_call(cmd: list[str], env: dict[str, str]) -> int:
        seen["cmd"], seen["env"] = cmd, env
        return 0

    monkeypatch.delenv(checkpoint.CHECKPOINT_ENV, raising=False)
    monkeypatch.setattr(subprocess, "call", fake_call)
    assert mvp_evolution.run_mvp_simulate(argparse.Namespace(pytest_expression="sim")) == 0
    assert seen["cmd"][-3:] == ["-k", "sim", "-q"] or "sim" in seen["cmd"]  # type: ignore[index]
    assert seen["env"][checkpoint.CHECKPOINT_ENV] == "launcher"  # type: ignore[index]
    import os

    assert checkpoint.CHECKPOINT_ENV not in os.environ


@pytest.mark.parametrize("expression", ["", "   "])
def test_simulate_refuses_an_empty_expression(monkeypatch: pytest.MonkeyPatch, expression: str) -> None:
    def boom(*_a: object, **_k: object) -> int:
        raise AssertionError("pytest must not start")

    monkeypatch.setattr(subprocess, "call", boom)
    assert mvp_evolution.run_mvp_simulate(argparse.Namespace(pytest_expression=expression)) == 1
