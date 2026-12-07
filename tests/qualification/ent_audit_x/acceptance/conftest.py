# © Artur Czarnecki. All rights reserved.

"""ENT-AUDIT-X acceptance hooks (PT-E03).

With ``ENT_AUDIT_X_CERTIFYING=1`` a skipped item or module under this directory is a failure: a certifying run
must not report a semantic wrapper as green-by-skip. Without it, and for ``xfail``, outcomes are unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest

CERTIFYING_ENV = "ENT_AUDIT_X_CERTIFYING"


def _fail_skip(report: pytest.TestReport | pytest.CollectReport) -> None:
    if os.environ.get(CERTIFYING_ENV) != "1" or not report.skipped or hasattr(report, "wasxfail"):
        return
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
    report.outcome = "failed"
    report.longrepr = f"{CERTIFYING_ENV}=1 forbids skipping {report.nodeid}: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Generator[None, object, None]:
    outcome = yield
    _fail_skip(outcome.get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Generator[None, object, None]:
    outcome = yield
    _fail_skip(outcome.get_result())
