# © Artur Czarnecki. All rights reserved.

"""AFS-PRD05 IG-F01: HTTP-level re-entry of the same canonical provider invocation.

A strict HTTP request is served through the real strict ASGI harness; inside
the (patched) inner execution the sanctioned external-work adapter is entered
twice with the same canonical invocation. The second entry must be denied by
the provider-invocation dispatch gate; the fake provider sees one create.
No live provider, no duplicate-POST idempotency (not in scope).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    _QUAL_TENANT,
    assert_no_leaked_owned_strict_http_invocation_sessions,
    build_sanctioned_external_work_runtime,
    build_strict_http_invocation_qual_fixture,
    close_registered_owned_strict_http_invocation_sessions,
    external_work_adapter_metadata,
    fixed_provider_invocation,
    run_request_json,
    strict_http_qualification_asgi_lifespan,
)
from tests.qualification.prod_q.test_prod_q_r1_r7_q_p2_c_http_execution_admission import (
    _INNER_DELEGATE,
    _completed_task_result,
)
from tests.unit.runtime.governance.gr3_test_support import (
    bound_gr3_active_execution,
    default_gr3_identity_bundle,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_INV_ID = "inv-afs-prd05-http-reentry"


@pytest.fixture(autouse=True)
def _owned_session_lifecycle() -> None:
    assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    close_registered_owned_strict_http_invocation_sessions()


def test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    fixture = build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-afs-prd05-ig-f01",
    )
    identity = default_gr3_identity_bundle()
    production_runtime, pis, identity = build_sanctioned_external_work_runtime(
        fixture,
        identity=identity,
    )
    adapter = production_runtime.adapter
    task_id, run_id, attempt_id, execution_id = identity
    invocation = fixed_provider_invocation(str(task_id), str(run_id), _INV_ID)
    request = adapter.build_create_request(
        task_id=str(task_id),
        run_id=str(run_id),
        metadata=external_work_adapter_metadata(
            tenant_id=fixture.tenant_id,
            idempotency_key="idem-afs-prd05-reentry",
        ),
    )
    results: list = []

    async def _inner_entering_twice(*_args, **_kwargs):
        with bound_gr3_active_execution(
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            task_id=task_id,
            governance_tenant_id=fixture.tenant_id,
            governance_workspace_id="http-inv-qual-ws",
            governance_principal_id="http-inv-qual-principal",
        ):
            for _ in range(2):
                results.append(
                    adapter.create_and_map(
                        request,
                        principal_id="http-inv-qual-principal",
                        tenant_id=fixture.tenant_id,
                        provider_invocation=invocation,
                    )
                )
        return _completed_task_result()

    with patch(_INNER_DELEGATE, new_callable=AsyncMock, side_effect=_inner_entering_twice):
        with strict_http_qualification_asgi_lifespan(fixture) as client:
            response = client.post(
                fixture.run_url,
                json=run_request_json(fixture.tenant_id),
                headers=strict_http_auth_headers(),
            )
            outcome_during_serving = pis.get_outcome(_INV_ID, tenant_id=_QUAL_TENANT)
    assert response.status_code == 200
    assert len(results) == 2
    first, second = results
    assert first.used is True
    assert second.used is False
    assert second.error_message and "dispatch_not_admitted" in second.error_message
    assert fixture.external_work_fake.create_calls == 1
    assert outcome_during_serving is None
