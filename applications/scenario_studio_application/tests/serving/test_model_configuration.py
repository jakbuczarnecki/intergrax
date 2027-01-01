# © Artur Czarnecki. All rights reserved.

"""Language model configuration through the API door (SFP-S13-09).

The adapter factory is a test double in place of the platform registry; no provider is called.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from agents.scenario_factory.tests.adversarial.synthetic import credential
from agents.scenario_factory.tests.discovery.conftest import ScriptedLLM
from intergrax.llm_adapters.contracts.provider_error import (
    LLMProviderConnectionError,
    LLMProviderModelNotFoundError,
)

from scenario_studio_application.tests.serving import lifecycle_support as support
from scenario_studio_application.tests.serving.model_configuration_support import (
    ADMIN,
    KEY,
    ONE_ASSUMPTION,
    ConfigurationStudio,
    SecretStoreDouble,
)
from scenario_studio_application.tests.support import bearer

pytestmark = pytest.mark.unit


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[ConfigurationStudio]:
    yield ConfigurationStudio(tmp_path)


def test_a_provider_is_added_tested_assigned_and_used_in_the_next_run(studio: ConfigurationStudio) -> None:
    assert (studio.read()["version"], studio.read()["effective"][0]["source"]) == (0, "NONE")
    studio.add()
    tested = studio.studio.ok("sfx.model_test", ADMIN, connection_id="local", model="llama3.1:8b")
    assert (tested["passed"], tested["cause"]) == (True, None)

    studio.assign(("local", "llama3.1:8b"))
    use = studio.last_use()

    assert use == {"provider": "ollama", "model": "llama3.1:8b", "outcome": "PROPOSED", "configuration_version": 2}
    view = studio.read()
    assert view["can_change"] is True
    assert view["effective"][0]["source"] == "CONFIGURATION"
    assert view["effective"][0]["models"][0]["local"] is True
    assert [(item["version"], item["change"], item["changed_by"]["principal_id"]) for item in view["history"]] == [
        (2, "PURPOSE_ASSIGNED", ADMIN),
        (1, "CONNECTION_SET", ADMIN),
    ]
    interview = studio.studio.on("sfx.read_interview")
    assert interview["model_assistance"] == {
        "configured": True,
        "provider": "ollama",
        "model": "llama3.1:8b",
        "configuration_version": 2,
    }


def test_limits_of_the_connection_reach_the_platform_profile(studio: ConfigurationStudio) -> None:
    studio.add(timeout_seconds=7, max_retries=1, endpoint="http://127.0.0.1:11434")
    studio.assign(("local", "llama3.1:8b"))
    studio.last_use()

    assert studio.factory.built[-1][0].options == {
        "timeout_sec": 7.0,
        "max_retries": 1,
        "base_url": "http://127.0.0.1:11434",
    }


@pytest.mark.parametrize(
    ("failure", "cause"),
    [(LLMProviderModelNotFoundError, "MODEL_NOT_FOUND"), (LLMProviderConnectionError, "CONNECTION")],
)
def test_a_wrong_or_unreachable_model_is_refused_with_its_cause_and_not_stored(
    studio: ConfigurationStudio, failure: type[Exception], cause: str
) -> None:
    studio.add()
    studio.factory.failing["broken"] = failure

    tested = studio.studio.ok("sfx.model_test", ADMIN, connection_id="local", model="broken")
    error = studio.refusal("ASSIGN", purpose="DISCOVERY", choices=[{"connection_id": "local", "model": "broken"}])

    assert (tested["passed"], tested["cause"]) == (False, cause)
    assert error["code"] == "sfx.model.test_failed" and cause in error["message"]
    assert (studio.read()["version"], studio.read()["assignments"]) == (1, [])


def test_a_model_that_fails_in_a_run_is_recorded_and_nothing_else_is_asked(tmp_path: Any) -> None:
    host = ScriptedLLM(ONE_ASSUMPTION)
    studio = ConfigurationStudio(tmp_path, discovery_model=host)
    studio.add()
    studio.assign(("local", "llama3.1:8b"))
    studio.factory.failing["llama3.1:8b"] = LLMProviderConnectionError

    use = studio.last_use()

    assert (use["outcome"], use["failure"], use["model"]) == ("FAILED", "CONNECTION", "llama3.1:8b")
    assert host.calls == []


def test_the_stated_replacement_answers_and_the_record_names_it(studio: ConfigurationStudio) -> None:
    studio.add()
    studio.add("second")
    studio.assign(("local", "first-model"), ("second", "second-model"))
    studio.factory.failing["first-model"] = LLMProviderConnectionError

    use = studio.last_use()

    assert (use["model"], use["outcome"], use["configuration_version"]) == ("second-model", "PROPOSED", 3)


@pytest.mark.parametrize("user", [support.OPERATOR, "user-observer"])
def test_only_the_admin_role_changes_or_tests(studio: ConfigurationStudio, user: str) -> None:
    studio.add()
    connection = {"connection_id": "other", "provider": "ollama", "data_classes": ["PUBLIC"]}

    refused = studio.refusal("SET_CONNECTION", user, connection=connection)
    tested = studio.studio.refused("sfx.model_test", user, connection_id="local", model="llama3.1:8b")

    assert refused["code"] in ("sfx.policy.role_required", "sfx.policy.read_only_member")
    assert tested in ("sfx.policy.role_required", "sfx.policy.read_only_member")
    assert studio.read(user)["can_change"] is False
    assert studio.read()["version"] == 1
    assert studio.factory.built == []


def test_an_api_key_does_not_change_the_configuration(studio: ConfigurationStudio) -> None:
    response = studio.studio.client.post(
        "/v1/sfx/model_configure",
        json={"workspace_id": support.WORKSPACE, "action": "UNASSIGN", "expected_version": 0, "purpose": "DISCOVERY"},
        params={"workspace": support.WORKSPACE},
        headers={"X-API-Key": "test-only-api-key"},
    )

    assert response.status_code != 200


def test_another_tenant_sees_and_changes_nothing(studio: ConfigurationStudio) -> None:
    studio.add()
    body = {"workspace_id": support.WORKSPACE}

    response = studio.studio.client.post(
        "/v1/sfx/model_configuration",
        json=body,
        params={"workspace": support.WORKSPACE},
        headers=bearer("tenant-b", ADMIN),
    )

    assert response.status_code != 200
    assert "local" not in response.text and "ollama" not in response.text


def test_a_key_value_is_refused_and_appears_nowhere(
    studio: ConfigurationStudio, caplog: pytest.LogCaptureFixture
) -> None:
    for value in (credential(), KEY, "INTERGRAX_API_KEY", "DATABASE_PASSWORD", "secret:../../etc/passwd"):
        connection = {"connection_id": "x", "provider": "openai", "data_classes": ["PUBLIC"], "key_reference": value}
        status, result = studio.post("SET_CONNECTION", connection=connection)

        assert status != 200
        assert result["sfx.error"]["code"] in ("sfx.model.key_not_a_reference", "sfx.policy.secret_value")
        assert value not in json.dumps(result)
    assert studio.read()["version"] == 0


def test_the_key_behind_a_reference_reaches_the_platform_only(
    studio: ConfigurationStudio, caplog: pytest.LogCaptureFixture
) -> None:
    studio.add("cloud", "openai", key_reference="OPENAI_API_KEY")
    studio.factory.failing["echoes"] = ValueError

    with caplog.at_level(logging.DEBUG):
        tested = studio.studio.ok("sfx.model_test", ADMIN, connection_id="cloud", model="echoes")
        studio.assign(("cloud", "gpt-model"))
        status, result = studio.answer()

    assert studio.factory.built[-1][1] == {"api_key": KEY}
    assert (tested["cause"], status) == ("UNKNOWN", 200)
    stored = b"".join(studio.studio._content.objects[key].body for key in studio.studio.stored())
    assert KEY not in json.dumps(result) + json.dumps(studio.read()) + caplog.text
    assert KEY.encode() not in stored


def test_a_missing_key_and_an_unbound_secret_store_are_named(studio: ConfigurationStudio) -> None:
    studio.add("cloud", "openai", key_reference="OTHER_API_KEY")
    studio.add("vault", "openai", key_reference="secret:llm/openai/api_key")
    choose = lambda name: studio.refusal(  # noqa: E731
        "ASSIGN", purpose="DISCOVERY", choices=[{"connection_id": name, "model": "gpt-model"}]
    )

    assert "KEY_MISSING" in choose("cloud")["message"]
    assert "KEY_MISSING" in choose("vault")["message"]
    assert studio.factory.built == []


def test_a_secret_of_the_hosts_store_is_used(tmp_path: Any) -> None:
    studio = ConfigurationStudio(tmp_path, secrets_store=SecretStoreDouble())
    studio.add("vault", "openai", key_reference="secret:llm/openai/api_key")

    studio.assign(("vault", "gpt-model"))

    assert studio.factory.built[-1][1] == {"api_key": KEY}


@pytest.mark.parametrize("data_class", ["CONFIDENTIAL", "RESTRICTED"])
def test_an_external_provider_cannot_be_opened_to_data_that_stays_inside(
    studio: ConfigurationStudio, data_class: str
) -> None:
    connection = {"connection_id": "cloud", "provider": "openai", "data_classes": [data_class]}

    assert studio.refusal("SET_CONNECTION", connection=connection)["code"] == "sfx.model.data_class_not_allowed"
    studio.add(data_classes=[data_class])


def test_a_class_not_allowed_to_the_provider_is_refused_before_any_text_is_sent(studio: ConfigurationStudio) -> None:
    studio.add(data_classes=["PUBLIC"])
    studio.add("second", data_classes=["PUBLIC", "INTERNAL"])
    studio.assign(("second", "first-model"), ("local", "replacement"))
    built = len(studio.factory.built)

    status, result = studio.answer()

    assert status != 200
    assert result["sfx.error"]["code"] == "sfx.model.data_class_not_allowed"
    assert len(studio.factory.built) == built
    assert studio.studio.on("sfx.read_interview")["completeness_bp"] == 0


@pytest.mark.parametrize(
    ("members", "code"),
    [
        ({"provider": "nobody"}, "sfx.model.provider_unknown"),
        ({"provider": "openai", "endpoint": "http://127.0.0.1:1"}, "sfx.model.endpoint_not_supported"),
        ({"endpoint": "file:///etc/passwd"}, "sfx.model.endpoint_invalid"),
        ({"endpoint": "http://user:pass@127.0.0.1"}, "sfx.policy.secret_value"),
        ({"endpoint": "http://127.0.0.1:99999"}, "sfx.model.endpoint_invalid"),
        ({"endpoint": "http://127.0.0.1", "key_reference": "OLLAMA_API_KEY"}, "sfx.model.key_with_endpoint"),
        ({"data_classes": []}, "sfx.validation.failed"),
        ({"connection_id": "Not A Name"}, "sfx.validation.failed"),
        ({"timeout_seconds": 0}, "sfx.validation.failed"),
    ],
)
def test_a_malformed_connection_is_refused(studio: ConfigurationStudio, members: dict[str, Any], code: str) -> None:
    connection = {"connection_id": "local", "provider": "ollama", "data_classes": ["PUBLIC"]} | members

    assert studio.refusal("SET_CONNECTION", connection=connection)["code"] == code
    assert studio.read()["version"] == 0


def test_a_stale_change_a_used_provider_and_a_missing_member_are_refused(studio: ConfigurationStudio) -> None:
    studio.add()
    studio.assign(("local", "llama3.1:8b"))

    assert studio.refusal("UNASSIGN", purpose="DISCOVERY", expected_version=1)["code"] == "sfx.model.version_conflict"
    assert studio.refusal("REMOVE_CONNECTION", connection_id="local")["code"] == "sfx.model.connection_in_use"
    assert studio.refusal("REMOVE_CONNECTION", connection_id="none")["code"] == "sfx.model.connection_unknown"
    assert studio.refusal("ASSIGN", purpose="DISCOVERY")["code"] == "sfx.validation.failed"
    studio.change("UNASSIGN", purpose="DISCOVERY")
    assert studio.change("REMOVE_CONNECTION", connection_id="local")["connections"] == []


def test_the_configuration_work_item_is_reserved(studio: ConfigurationStudio) -> None:
    studio.add()

    code = studio.studio.refused(
        "sfx.open_scenario",
        scenario_id="other",
        work_item_id="sfx-model-configuration",
        problem_text_untrusted="p",
        language="en",
        domain="d",
        business_objective="o",
        data_classification="INTERNAL",
    )

    assert code == "sfx.persistence.scope_violation"
