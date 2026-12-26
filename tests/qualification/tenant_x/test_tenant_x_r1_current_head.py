# © Artur Czarnecki. All rights reserved.

"""TENANT-X-R1 current-HEAD gate — run once after R1 evidence is stable."""

from __future__ import annotations

import ast

import pytest
from tests.qualification.tenant_x._evidence import collect_function_authority_evidence
from tests.qualification.tenant_x._inventory import get_tenant_x_inventory
from tests.qualification.tenant_x._r1_authority_resolutions import (
    R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS,
    R1_P0_AUTHORITY_MECHANISM_COUNT,
    R1_RETIRED_P0_AUTHORITY_MECHANISM_IDS,
    build_r1_authority_resolutions,
)
from tests.qualification.tenant_x._r1_certification import build_r1_qualification_report, summarize_r1_metrics

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_tx_r1_head_q01_inventory_reconciles_twenty_two_mechanisms() -> None:
    inventory = get_tenant_x_inventory()
    resolutions = build_r1_authority_resolutions(inventory)
    assert tuple(r.mechanism_id for r in resolutions) == R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS
    assert R1_P0_AUTHORITY_MECHANISM_COUNT == len(R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS)
    assert all(mid not in R1_RETIRED_P0_AUTHORITY_MECHANISM_IDS for mid in R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS)
    report = build_r1_qualification_report(inventory)
    assert report.authority_mechanisms_total == R1_P0_AUTHORITY_MECHANISM_COUNT
    metrics = summarize_r1_metrics(report)
    assert metrics["authority_mechanisms_total"] == R1_P0_AUTHORITY_MECHANISM_COUNT
    assert report.proven_current_head_edges + report.historical_replay_edges + report.missing_edges == 7
    assert report.critical_authority_participants == 0
    assert report.unknown_authority_participation == 0
    assert report.duplicate_confirmed == 0
    assert report.duplicate_unresolved == 0
    assert report.r1_ready_for_audit


_HOST_BINDS_SANDBOX = "host-normalized tenant binds hosted sandbox session"
_HOST_PARAM = "_normalize_host_tenant_id(sandbox_session_tenant_id)"


def _binds_host_tenant(body: str) -> bool:
    source = (
        "def wire(request, *, tenant_id=None, sandbox_session_tenant_id=None):\n"
        "    normalized_tenant_id = _normalize_host_tenant_id(tenant_id)\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
        + "    resolve_hosted_sandbox_session(integration, tenant_id=session_tenant_id)\n"
    )
    func = ast.parse(source).body[0]
    assert isinstance(func, ast.FunctionDef)
    return any(_HOST_BINDS_SANDBOX in e.detail for e in collect_function_authority_evidence(func, source))


@pytest.mark.parametrize(
    "value",
    [f"normalized_tenant_id or {_HOST_PARAM}", _HOST_PARAM, "normalized_tenant_id"],
)
def test_tx_r1_head_q02_host_normalized_provenance_is_positive(value: str) -> None:
    assert _binds_host_tenant(f"session_tenant_id = {value}")


@pytest.mark.parametrize(
    "body",
    [
        f'session_tenant_id = normalized_tenant_id or {_HOST_PARAM} or "default"',
        'session_tenant_id = "harness"',
        f"session_tenant_id = {_HOST_PARAM}\nsession_tenant_id = request.tenant_id",
        "session_tenant_id = normalized_tenant_id\nif request:\n    session_tenant_id += request.suffix",
        f"sandbox_session_tenant_id = request.tenant_id\nsession_tenant_id = {_HOST_PARAM}",
        "normalized_tenant_id = request.tenant_id\nsession_tenant_id = normalized_tenant_id",
        "session_tenant_id = normalized_tenant_id or request.tenant_id",
        "session_tenant_id = normalized_tenant_id or resolve_tenant(sandbox_session_tenant_id)",
        "session_tenant_id = normalized_tenant_id or _normalize_host_tenant_id(request.tenant_id)",
        "session_tenant_id = normalized_tenant_id or _normalize_host_tenant_id(unknown_name)",
        "session_tenant_id = normalized_tenant_id or unknown_name",
        f"session_tenant_id = normalized_tenant_id and {_HOST_PARAM}",
        "pass",
    ],
)
def test_tx_r1_head_q03_other_provenance_is_not_positive(body: str) -> None:
    assert not _binds_host_tenant(body)


_CALLER_REWRITE = "substitution candidate"


def _flags_caller_substitution(source: str) -> bool:
    func = ast.parse(source).body[0]
    assert isinstance(func, ast.FunctionDef)
    return any(_CALLER_REWRITE in e.detail for e in collect_function_authority_evidence(func, source))


def test_tx_r1_head_q04_caller_identity_validator_is_not_a_tenant_rewrite() -> None:
    assert not _flags_caller_substitution(
        "def require_caller(caller_id):\n"
        "    if not caller_id.strip():\n"
        "        raise ValueError(caller_id)\n"
        "    return caller_id\n"
    )


@pytest.mark.parametrize(
    "source",
    [
        "def pick(tenant_id, caller_id):\n    return caller_id\n",
        "def pick(caller_id, *, tenant_id):\n    return caller_id\n",
        "def pick(caller_tenant_id):\n    return caller_tenant_id\n",
        "def pick(caller_id):\n    caller_id = lookup()\n    return caller_id\n",
    ],
)
def test_tx_r1_head_q05_other_caller_returns_stay_flagged(source: str) -> None:
    assert _flags_caller_substitution(source)
