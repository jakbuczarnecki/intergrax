# © Artur Czarnecki. All rights reserved.

"""Strict post-run governance refuses accept and cancel follow-ons before any provider call."""

from __future__ import annotations

import pytest
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkMutationOperation,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    build_strict_http_invocation_qual_fixture,
    follow_up_strict_http_run_request_json,
    list_intent_invocation_ids,
    post_strict_http_create_prerequisite,
    strict_http_qualification_asgi_lifespan,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]


@pytest.mark.parametrize("operation_name", ["ACCEPT_QUOTE", "CANCEL"])
def test_strict_http_follow_on_is_refused_before_any_provider_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    operation_name: str,
) -> None:
    fixture = build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id=f"rev-follow-on-refused-{operation_name.lower().replace('_', '-')}",
        default_agent_id="external_contractor_adapter",
    )
    provider = fixture.external_work_fake
    with strict_http_qualification_asgi_lifespan(fixture) as client:
        prerequisite = post_strict_http_create_prerequisite(
            client,
            fixture,
            idempotency_key="idem-follow-on-setup-create",
        )
        calls_before = (provider.create_calls, provider.accept_calls, provider.cancel_calls)
        intents_before = list_intent_invocation_ids(fixture.provider_invocation_db)

        response = client.post(
            fixture.run_url,
            json=follow_up_strict_http_run_request_json(
                fixture,
                prerequisite,
                operation=SanctionedExternalWorkMutationOperation[operation_name],
                idempotency_key="idem-follow-on-refused",
            ),
            headers=strict_http_auth_headers(),
        )

        assert response.status_code == 200, response.text
        assert "follow-on refused before execution: run_already_recorded" in response.text
        assert (provider.create_calls, provider.accept_calls, provider.cancel_calls) == calls_before
        assert list_intent_invocation_ids(fixture.provider_invocation_db) == intents_before
