# © Artur Czarnecki. All rights reserved.

"""Strict post-run governance refuses an accept follow-on before any provider call."""

from __future__ import annotations

import pytest
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkMutationOperation,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    assert_no_leaked_owned_strict_http_invocation_sessions,
    build_strict_http_invocation_qual_fixture,
    close_registered_owned_strict_http_invocation_sessions,
    follow_up_strict_http_run_request_json,
    list_intent_invocation_ids,
    post_strict_http_create_prerequisite,
    strict_http_qualification_asgi_lifespan,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]


@pytest.fixture(autouse=True)
def _owned_strict_http_invocation_session_lifecycle() -> None:
    assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    close_registered_owned_strict_http_invocation_sessions()


def test_strict_http_repeated_accept_follow_on_is_refused_before_any_provider_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """T-IGX-281-A refusal guarantee, aligned to OD-AF-32 B2.

    The first accept follow-on has its own linked run id and completes; a repeated accept
    derives the same run id and is still refused as already recorded before any provider call.
    """
    fixture = build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-follow-on-refused-accept",
        default_agent_id="external_contractor_adapter",
    )
    provider = fixture.external_work_fake
    with strict_http_qualification_asgi_lifespan(fixture) as client:
        prerequisite = post_strict_http_create_prerequisite(
            client,
            fixture,
            idempotency_key="idem-follow-on-setup-create",
        )
        accept_before = provider.accept_calls

        first = client.post(
            fixture.run_url,
            json=follow_up_strict_http_run_request_json(
                fixture,
                prerequisite,
                operation=SanctionedExternalWorkMutationOperation.ACCEPT_QUOTE,
                idempotency_key="idem-follow-on-first-accept",
            ),
            headers=strict_http_auth_headers(),
        )
        assert first.status_code == 200, first.text
        assert "follow-on refused before execution" not in first.text
        assert "completed" in first.text, first.text
        assert provider.accept_calls == accept_before + 1

        calls_before = (provider.create_calls, provider.accept_calls, provider.cancel_calls)
        intents_before = list_intent_invocation_ids(fixture.provider_invocation_db)

        response = client.post(
            fixture.run_url,
            json=follow_up_strict_http_run_request_json(
                fixture,
                prerequisite,
                operation=SanctionedExternalWorkMutationOperation.ACCEPT_QUOTE,
                idempotency_key="idem-follow-on-repeated-accept",
            ),
            headers=strict_http_auth_headers(),
        )

        assert response.status_code == 200, response.text
        assert "follow-on refused before execution: run_already_recorded" in response.text
        assert (provider.create_calls, provider.accept_calls, provider.cancel_calls) == calls_before
        assert list_intent_invocation_ids(fixture.provider_invocation_db) == intents_before
