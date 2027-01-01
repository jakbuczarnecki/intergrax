# © Artur Czarnecki. All rights reserved.

"""Development check (SFS-W1-05, OD-SFX-31): one discovery on a live model through the composed host.

Not collected by pytest. The operator selects the model with ``INTERGRAX_LLM_PROVIDER`` and
``INTERGRAX_LLM_MODEL``; a scripted or stub adapter is refused. The host serves a temporary data
directory and a synthetic scenario, and the record written holds no text of it.

    python -m tests.qualification.scenario_factory_x.live_discovery <record.json>

with the repository root, ``applications`` and ``agents`` on ``PYTHONPATH``; the selected provider's
extra must be installed (Ollama: ``llm-ollama``).
"""

# The host imports itself by its application name, which only the run's path resolves.
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from agents.scenario_factory.canonical import canonical_digest
from fastapi.testclient import TestClient
from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from intergrax.integrations.providers.relational_store.postgresql.config import ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider, llm_provider_slug

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.language_model import resolve_discovery_model
from scenario_studio_application.host.resources import collaborative_work_db
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import FakeIdentityProvider, bearer

_TENANT = "tenant-a"
_WORKSPACE = "workspace-a"
_SCENARIO = "live-discovery"
_ADAPTER_PACKAGE = "intergrax.llm_adapters."
_ANSWERS = (
    "Accountants compare every supplier invoice with its purchase order by hand in a spreadsheet.",
    "Invoices arrive by e-mail, mostly as scanned PDF files, around four hundred every month.",
    "A mismatch above twenty euro goes to the purchasing manager before payment.",
    "Payment has to happen within thirty days and the audit needs a trace of each decision.",
)


def require_live_model(llm: LLMAdapter | None) -> LLMAdapter:
    """Only a platform adapter of a real provider counts as a model."""
    if llm is None:
        raise SystemExit("no language model is selected: set INTERGRAX_LLM_PROVIDER and INTERGRAX_LLM_MODEL")
    real = llm_provider_slug(llm.provider) in {provider.value for provider in LLMProvider}
    if not real or not type(llm).__module__.startswith(_ADAPTER_PACKAGE):
        raise SystemExit("a scripted or stub adapter is not a live model")
    return llm


def _call(client: TestClient, operation_id: str, **body: Any) -> dict[str, Any]:
    response = client.post(
        route_path(operation_id),
        json={"workspace_id": _WORKSPACE, "scenario_id": _SCENARIO, **body},
        params={"workspace": _WORKSPACE},
        headers=bearer(_TENANT, "user-1"),
    )
    if response.status_code != 200:
        raise SystemExit(f"{operation_id} refused with status {response.status_code}")
    return response.json()["record"]


def _add_member(data_dir: str) -> None:
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(data_dir)))
    try:
        repositories.core.membership.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                membership_id="membership-live",
                principal_id="user-1",
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
    finally:
        repositories.close()


def _discover(client: TestClient) -> dict[str, Any]:
    _call(
        client,
        "sfx.open_scenario",
        work_item_id="wi-live-discovery",
        problem_text_untrusted="Invoices are checked against purchase orders by hand.",
        language="en",
        domain="finance",
        business_objective="Validate invoices before payment",
        success_criteria=[{"criterion_id": "G1", "statement": "Every invoice is checked"}],
        data_classification="INTERNAL",
    )
    view = _call(client, "sfx.discovery_turn", action="START")
    for index in range(30):
        if not view["next_question_id"]:
            return view
        view = _call(
            client,
            "sfx.discovery_turn",
            action="ANSWER",
            question_id=view["next_question_id"],
            answer=_ANSWERS[index % len(_ANSWERS)],
        )
    raise SystemExit("the discovery did not finish in 30 turns")


def run(data_dir: str) -> dict[str, Any]:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    require_live_model(resolve_discovery_model(environment, tenant_id=_TENANT))
    settings = ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id=_TENANT, data_dir=data_dir)
    app = create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider())
    with TestClient(app) as client:
        _add_member(data_dir)
        view = _discover(client)
        interview = _call(client, "sfx.read_interview")
    discovery = view["discovery"]
    inferred = [fact for fact in discovery["inferred_facts"] if fact["source"] == "INFERRED"]
    uses = [turn["model_use"] for turn in discovery["turns"] if "model_use" in turn]
    return {
        "schema": "sfx.live_discovery_check.v1",
        "provider": interview["model_assistance"]["provider"],
        "model": interview["model_assistance"]["model"],
        "models_named_in_turns": sorted({f"{use['provider']}/{use['model']}" for use in uses}),
        "answered_turns": len(discovery["turns"]),
        "model_turns": len(uses),
        "outcomes": dict(sorted(Counter(use["outcome"] for use in uses).items())),
        "inferred_assumptions": len(inferred),
        "unanswered_questions": len(discovery["open_questions"]),
        "open_assumptions": len(interview["open_assumptions"]),
        "discovery_digest": canonical_digest(discovery),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="where the JSON record is written")
    record_path: Path = parser.parse_args().record
    # This check needs no job store; it never connects to a configured PostgreSQL server.
    for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST):
        os.environ.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="sfx-live-", ignore_cleanup_errors=True) as data_dir:
        record = run(data_dir)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0 if record["outcomes"].get("PROPOSED") else 1


if __name__ == "__main__":
    sys.exit(main())
