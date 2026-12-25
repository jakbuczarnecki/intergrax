# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The neutral issue tracker port does not encode a vendor query language (FRZ-CTR-06)."""

from __future__ import annotations

import inspect

import pytest
from intergrax.integrations.contracts.issue_tracker import IssueTracker

pytestmark = pytest.mark.unit


def test_search_issues_query_parameter_is_vendor_neutral() -> None:
    parameters = inspect.signature(IssueTracker.search_issues).parameters

    assert list(parameters) == ["self", "query", "limit"]
