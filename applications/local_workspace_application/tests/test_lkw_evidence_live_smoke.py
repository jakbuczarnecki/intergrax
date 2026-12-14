# © Artur Czarnecki. All rights reserved.

"""Live/API smoke: typed LKW evidence visibility through POST /v1/local_workspace/run.

LKW.2 closeout regression coverage:
- ``test_lkw_evidence_live_smoke_index`` — ``local.workspace.index``
- ``test_lkw_evidence_live_smoke_search`` — ``local.workspace.search``
- ``test_lkw_evidence_live_smoke_synthesize`` — ``local.workspace.synthesize``
- ``test_lkw_evidence_live_smoke_pipeline`` — ``local.workspace.pipeline``
  (index → search → synthesize → shadow artifact)

The host runs STRICT (autonomy capped at ASK) and the shadow write is a MEDIUM-risk side effect, so
the write is never executed on the first call. The run pauses on the canonical HITL gate
(``waiting_for_human``, no write); a human approval through ``POST /v1/tasks/{id}/resume``
(control-plane authorization intact) resumes it and performs exactly one write (AFS-W3-22-P23).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace

from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_collaborative_governance_seed import (
    LKW_PROOF_INGEST_OPERATION,
    LKW_PROOF_WRITE_OPERATION,
    use_lkw_ingest_governance_seed,
    use_offline_embedding,
)
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,  # noqa: F401
    use_lkw_strict_composition,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]

_PREFIX = "/v1/local_workspace"
_APP_SUMMARY_KEY = "application_run_summary.v1"
_EVIDENCE_KEY = "lkw_evidence.v1"
_RUNTIME_EVENT_SUMMARY_KEY = "runtime_event_summary.v1"
_ARTIFACT_BUNDLE_KEY = "run_artifact_bundle.v1"
_PROOF_SUMMARY_KEY = "lkw_proof_summary.v1"
_PIPELINE_AGENTS = ("local_indexer", "local_search", "local_synthesizer")

# The identity the host derives for POST /run: the harness workspace of the host tenant and the
# default local principal.
_RUN_WORKSPACE_ID = f"harness-workspace:{LKW_TEST_HOST_TENANT_ID}"
_RUN_PRINCIPAL_ID = "default-user"

_FIXTURE_TEXT = "Intergrax LKW evidence smoke fixture — searchable paragraph."
_QUERY = "Intergrax LKW evidence smoke"
_COLLECTION_ID = "lkw-evidence-smoke-ws"

_UNSAFE_DIAGNOSTIC_KEYS = frozenset(
    {
        "query_text",
        "text",
        "content",
        "raw_chunks",
        "chunks",
        "document",
        "documents",
        "full_trace",
        "agent_run_trace",
    }
)


@pytest.fixture
def lkw_smoke_workspace(tmp_path: Path) -> tuple[Path, str]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fixture_doc = workspace / "fixture.txt"
    fixture_doc.write_text(_FIXTURE_TEXT, encoding="utf-8")
    return fixture_doc, str(fixture_doc.resolve())


_HARNESS_API_KEY = "lkw-smoke-operator-key"


@pytest.fixture
def lkw_checkpoint_stores(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The host checkpoint store (the durable pause record), captured when the host mounts task control."""
    from local_workspace_application.host import factory

    captured: list[Any] = []
    original = factory.wire_harness_task_control

    def capture(app: Any, **kwargs: Any) -> Any:
        captured.append(kwargs["checkpoint_store"])
        return original(app, **kwargs)

    monkeypatch.setattr(factory, "wire_harness_task_control", capture)
    return captured


@pytest.fixture
def lkw_run_services(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The host's run service, captured at mount: it builds the /run response metadata (evidence etc.)."""
    from local_workspace_application.host import factory

    captured: list[Any] = []
    original = factory.mount_local_workspace_routes

    def capture(*args: Any, **kwargs: Any) -> Any:
        service = original(*args, **kwargs)
        captured.append(service)
        return service

    monkeypatch.setattr(factory, "mount_local_workspace_routes", capture)
    return captured


@pytest.fixture
def lkw_resumed_results(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Task results of host executions that resume a checkpoint (what the resume route runs)."""
    from local_workspace_application.host.source_scope_authority import _SourceScopeGuardedHostExecution

    results: list[Any] = []
    original = _SourceScopeGuardedHostExecution.execute

    async def spy(self: Any, task: Any, **kwargs: Any) -> Any:
        result = await original(self, task, **kwargs)
        if kwargs.get("resume_checkpoint") is not None:
            results.append(result)
        return result

    monkeypatch.setattr(_SourceScopeGuardedHostExecution, "execute", spy)
    return results


@pytest.fixture
def lkw_shadow_writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every shadow write performed through the real ``ShadowWorkspace`` (the side effect under test)."""
    writes: list[str] = []
    original = ShadowWorkspace.write_text

    def counted(self: ShadowWorkspace, relative_path: str, content: str, **kwargs: Any) -> Any:
        writes.append(str(relative_path))
        return original(self, relative_path, content, **kwargs)

    monkeypatch.setattr(ShadowWorkspace, "write_text", counted)
    return writes


@pytest.fixture
def lkw_smoke_client(
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_run_services: list[Any],
    lkw_resumed_results: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    otlp_loopback_endpoint: str,
):
    fixture_doc, fixture_path = lkw_smoke_workspace
    _ = fixture_doc
    workspace_root = fixture_doc.parent

    use_lkw_strict_composition(monkeypatch)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", _HARNESS_API_KEY)
    monkeypatch.setenv("INTERGRAX_ALLOWED_READ_ROOTS", str(workspace_root.resolve()))
    # A per-test durable store: the governance seed below must not collide across tests.
    sqlite_dir = workspace_root.parent / "sqlite"
    sqlite_dir.mkdir()
    monkeypatch.setenv("INTERGRAX_SQLITE_DATA_DIR", str(sqlite_dir))
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG_INGEST", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", otlp_loopback_endpoint)
    # The test provisions ingest governance itself; no shipped LKW deployment does.
    use_lkw_ingest_governance_seed(
        monkeypatch,
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        principal_id=_RUN_PRINCIPAL_ID,
        workspace_ids=(_RUN_WORKSPACE_ID,),
        operations=(LKW_PROOF_INGEST_OPERATION, LKW_PROOF_WRITE_OPERATION),
    )
    use_offline_embedding(monkeypatch)

    app = create_local_workspace_backend_app(registry_projection=build_lkw_test_registry_projection())
    with TestClient(app) as client:
        yield client


def _post_run(client: TestClient, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post(f"{_PREFIX}/run", json={"tenant_id": LKW_TEST_HOST_TENANT_ID, **payload})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("state") == "completed", body
    return body


def _metadata(body: Mapping[str, Any]) -> dict[str, Any]:
    metadata = body.get("metadata")
    assert isinstance(metadata, dict), body
    return metadata


def _assert_trace_not_exposed(metadata: dict[str, Any]) -> None:
    assert "full_trace" not in metadata
    assert "agent_run_trace" not in metadata


def _assert_app_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    assert _APP_SUMMARY_KEY in metadata
    summary = metadata[_APP_SUMMARY_KEY]
    assert isinstance(summary, dict)
    assert summary.get("schema_version") == "application_run_summary.v1"
    assert summary.get("terminal_status") is not None
    invocations = summary.get("agent_invocations")
    assert isinstance(invocations, list)
    assert invocations, "expected at least one agent invocation"
    return summary


def _assert_evidence_shell(
    metadata: dict[str, Any],
    *,
    capability: str,
) -> dict[str, Any]:
    assert _EVIDENCE_KEY in metadata
    evidence = metadata[_EVIDENCE_KEY]
    assert isinstance(evidence, dict)
    assert evidence.get("schema_version") == _EVIDENCE_KEY
    assert evidence.get("capability") == capability
    diagnostics = evidence.get("diagnostics")
    assert isinstance(diagnostics, dict)
    return evidence


def _assert_no_unsafe_diagnostic_keys(diagnostics: dict[str, Any]) -> None:
    for schema_id, payload in diagnostics.items():
        assert isinstance(payload, dict), schema_id
        leaked = _UNSAFE_DIAGNOSTIC_KEYS.intersection(payload.keys())
        assert not leaked, f"{schema_id} leaked unsafe keys: {sorted(leaked)}"


def _assert_raw_text_not_in_evidence(evidence: dict[str, Any], raw_text: str) -> None:
    serialized = json.dumps(evidence)
    assert raw_text not in serialized


def _tool_calls_for_capability(summary: dict[str, Any]) -> int | None:
    invocations = summary.get("agent_invocations") or []
    if not invocations:
        return None
    first = invocations[0]
    if not isinstance(first, dict):
        return None
    raw = first.get("total_tool_calls")
    return int(raw) if raw is not None else None


def _assert_runtime_event_summary(
    metadata: dict[str, Any],
    *,
    expected_tool_id: str,
) -> dict[str, Any]:
    assert _RUNTIME_EVENT_SUMMARY_KEY in metadata
    summary = metadata[_RUNTIME_EVENT_SUMMARY_KEY]
    assert isinstance(summary, dict)
    assert summary.get("schema_version") == _RUNTIME_EVENT_SUMMARY_KEY
    tool_events = summary.get("tool_events")
    assert isinstance(tool_events, dict)
    assert tool_events.get("total", 0) > 0
    by_type = tool_events.get("by_type")
    assert isinstance(by_type, dict)
    assert by_type.get("TOOL_REQUESTED", 0) >= 1
    tools = tool_events.get("tools")
    assert isinstance(tools, list) and tools
    matched = next((entry for entry in tools if entry.get("tool_id") == expected_tool_id), None)
    assert matched is not None, tools
    assert matched.get("requested", 0) >= 1
    serialized = json.dumps(summary)
    assert _FIXTURE_TEXT not in serialized
    assert _QUERY not in serialized
    for key in _UNSAFE_DIAGNOSTIC_KEYS:
        assert f'"{key}"' not in serialized
    return summary


def _assert_companion_metadata_unchanged(metadata: dict[str, Any]) -> None:
    app_summary = metadata.get(_APP_SUMMARY_KEY)
    assert isinstance(app_summary, dict)
    assert app_summary.get("schema_version") == "application_run_summary.v1"
    evidence = metadata.get(_EVIDENCE_KEY)
    assert isinstance(evidence, dict)
    assert evidence.get("schema_version") == _EVIDENCE_KEY
    bundle = metadata.get(_ARTIFACT_BUNDLE_KEY)
    if bundle is not None:
        assert isinstance(bundle, dict)
        assert bundle.get("schema_version") == _ARTIFACT_BUNDLE_KEY


def _agent_invocation_ids(summary: dict[str, Any]) -> list[str]:
    invocations = summary.get("agent_invocations") or []
    ids: list[str] = []
    for entry in invocations:
        if isinstance(entry, dict) and entry.get("agent_id"):
            ids.append(str(entry["agent_id"]))
    return ids


def _tool_calls_by_agent(summary: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in summary.get("agent_invocations") or []:
        if not isinstance(entry, dict):
            continue
        agent_id = entry.get("agent_id")
        raw = entry.get("total_tool_calls")
        if agent_id is not None and raw is not None:
            counts[str(agent_id)] = int(raw)
    return counts


def _assert_pipeline_agent_order(summary: dict[str, Any]) -> None:
    ids = _agent_invocation_ids(summary)
    assert ids == list(_PIPELINE_AGENTS), ids


def _assert_artifact_bundle(metadata: dict[str, Any]) -> dict[str, Any]:
    assert _ARTIFACT_BUNDLE_KEY in metadata
    bundle = metadata[_ARTIFACT_BUNDLE_KEY]
    assert isinstance(bundle, dict)
    assert bundle.get("schema_version") == _ARTIFACT_BUNDLE_KEY
    workspace = bundle.get("workspace")
    assert isinstance(workspace, list) and workspace, bundle
    serialized = json.dumps(bundle)
    assert _FIXTURE_TEXT not in serialized
    for key in _UNSAFE_DIAGNOSTIC_KEYS:
        assert f'"{key}"' not in serialized
    return bundle


def _assert_runtime_event_summary_present_and_redacted(metadata: dict[str, Any]) -> dict[str, Any]:
    assert _RUNTIME_EVENT_SUMMARY_KEY in metadata
    summary = metadata[_RUNTIME_EVENT_SUMMARY_KEY]
    assert isinstance(summary, dict)
    assert summary.get("schema_version") == _RUNTIME_EVENT_SUMMARY_KEY
    tool_events = summary.get("tool_events")
    assert isinstance(tool_events, dict)
    serialized = json.dumps(summary)
    assert _FIXTURE_TEXT not in serialized
    assert _QUERY not in serialized
    for key in _UNSAFE_DIAGNOSTIC_KEYS:
        assert f'"{key}"' not in serialized
    return summary


def _assert_runtime_event_tools(metadata: dict[str, Any], expected_tool_ids: set[str]) -> None:
    summary = _assert_runtime_event_summary_present_and_redacted(metadata)
    tool_events = summary.get("tool_events")
    assert isinstance(tool_events, dict)
    assert tool_events.get("total", 0) > 0
    tools = tool_events.get("tools")
    assert isinstance(tools, list) and tools
    seen = {str(entry.get("tool_id")) for entry in tools if isinstance(entry, dict)}
    missing = expected_tool_ids - seen
    assert not missing, f"missing tool visibility: {sorted(missing)}; seen={sorted(seen)}"


def _assert_proof_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    assert _PROOF_SUMMARY_KEY in metadata
    proof = metadata[_PROOF_SUMMARY_KEY]
    assert isinstance(proof, dict)
    assert proof.get("schema_version") == _PROOF_SUMMARY_KEY
    assert proof.get("capability") == "local.workspace.pipeline"
    assert proof.get("status") == "passed"
    assert proof.get("agent_order") == list(_PIPELINE_AGENTS)

    tool_calls = proof.get("tool_calls_by_agent")
    assert isinstance(tool_calls, dict)
    assert tool_calls.get("local_indexer", 0) >= 1
    assert tool_calls.get("local_search", 0) >= 1
    assert tool_calls.get("local_synthesizer", 0) >= 1

    evidence = proof.get("evidence")
    assert isinstance(evidence, dict)
    assert evidence.get("present") is True
    assert int(evidence.get("count", 0)) >= 1
    if evidence.get("source_refs_present") is not None:
        assert evidence.get("source_refs_present") is True

    synthesis = proof.get("synthesis")
    assert isinstance(synthesis, dict)
    assert synthesis.get("shadow_write") is True
    assert synthesis.get("content_missing") is not True
    assert synthesis.get("artifact_present") is True

    artifact = proof.get("artifact")
    assert isinstance(artifact, dict)
    assert artifact.get("bundle_present") is True

    safety = proof.get("safety")
    assert isinstance(safety, dict)
    assert safety.get("raw_trace_exposed") is False
    assert safety.get("raw_content_exposed") is False

    serialized = json.dumps(proof)
    assert _FIXTURE_TEXT not in serialized
    assert _QUERY not in serialized
    for key in _UNSAFE_DIAGNOSTIC_KEYS:
        assert f'"{key}"' not in serialized

    assert _APP_SUMMARY_KEY in metadata
    assert _EVIDENCE_KEY in metadata
    assert _RUNTIME_EVENT_SUMMARY_KEY in metadata
    assert _ARTIFACT_BUNDLE_KEY in metadata
    return proof


def test_lkw_evidence_live_smoke_index(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    body = _post_run(
        lkw_smoke_client,
        {
            "message": "index fixture",
            "capability": "local.workspace.index",
            "metadata": {
                "source_paths": [fixture_path],
                "collection_id": _COLLECTION_ID,
            },
        },
    )
    metadata = _metadata(body)
    _assert_trace_not_exposed(metadata)
    summary = _assert_app_summary(metadata)
    evidence = _assert_evidence_shell(metadata, capability="local.workspace.index")

    index_diag = evidence["diagnostics"].get("lkw.index_summary.v1")
    assert isinstance(index_diag, dict), evidence["diagnostics"]
    for field in (
        "accepted_count",
        "rejected_count",
        "ingested_count",
        "chunk_count",
        "source_count",
    ):
        assert field in index_diag, index_diag

    _assert_no_unsafe_diagnostic_keys(evidence["diagnostics"])
    _assert_raw_text_not_in_evidence(evidence, _FIXTURE_TEXT)

    tool_calls = _tool_calls_for_capability(summary)
    assert tool_calls is not None and tool_calls > 0
    _assert_runtime_event_summary(metadata, expected_tool_id="rag.ingest_document")
    _assert_companion_metadata_unchanged(metadata)


def test_lkw_evidence_live_smoke_search(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    _post_run(
        lkw_smoke_client,
        {
            "message": "index fixture",
            "capability": "local.workspace.index",
            "metadata": {
                "source_paths": [fixture_path],
                "collection_id": _COLLECTION_ID,
            },
        },
    )

    body = _post_run(
        lkw_smoke_client,
        {
            "message": _QUERY,
            "capability": "local.workspace.search",
            "metadata": {
                "query": _QUERY,
                "collection_id": _COLLECTION_ID,
                "top_k": 5,
            },
        },
    )
    metadata = _metadata(body)
    _assert_trace_not_exposed(metadata)
    _assert_app_summary(metadata)
    evidence = _assert_evidence_shell(metadata, capability="local.workspace.search")

    search_diag = evidence["diagnostics"].get("lkw.search_summary.v1")
    assert isinstance(search_diag, dict), evidence["diagnostics"]
    assert "num_results" in search_diag
    assert "evidence_count" in search_diag
    if search_diag.get("source_refs") is not None:
        assert isinstance(search_diag["source_refs"], list)
    if search_diag.get("query_digest") is not None:
        assert isinstance(search_diag["query_digest"], str)

    _assert_no_unsafe_diagnostic_keys(evidence["diagnostics"])
    _assert_raw_text_not_in_evidence(evidence, _FIXTURE_TEXT)
    _assert_runtime_event_summary(metadata, expected_tool_id="rag.retrieve")
    _assert_companion_metadata_unchanged(metadata)


def _pipeline_payload(fixture_path: str, output_name: str) -> dict[str, Any]:
    return {
        "message": _QUERY,
        "capability": "local.workspace.pipeline",
        "metadata": {
            "source_paths": [fixture_path],
            "collection_id": _COLLECTION_ID,
            "query": _QUERY,
            "top_k": 5,
            "shadow_workspace": True,
            "output_name": output_name,
        },
    }


def _run_until_human_pause(
    client: TestClient,
    stores: list[Any],
    shadow_writes: list[str],
    *,
    fixture_path: str,
    output_name: str,
) -> tuple[dict[str, Any], str]:
    """Call the run route; it must pend on the human gate with no write. Returns (body, resume_token)."""
    response = client.post(
        f"{_PREFIX}/run",
        json={"tenant_id": LKW_TEST_HOST_TENANT_ID, **_pipeline_payload(fixture_path, output_name)},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("state") == "waiting_for_human", body
    assert shadow_writes == [], "the side effect must not run before the human decision"
    assert len(stores) == 1
    checkpoints = stores[0].list_for_task(body["task_id"], LKW_TEST_HOST_TENANT_ID)
    assert len(checkpoints) == 1, "a durable pause checkpoint must be persisted"
    assert checkpoints[0].resume_token
    return body, checkpoints[0].resume_token


def _resume(
    client: TestClient,
    task_id: str,
    resume_token: str,
    *,
    verdict: str = "approve",
    mutation_id: str = "lkw-smoke-m1",
    api_key: str | None = _HARNESS_API_KEY,
    tenant_id: str | None = None,
) -> Any:
    payload: dict[str, Any] = {
        "mutation_id": mutation_id,
        "resume_token": resume_token,
        "operator_input": {"verdict": verdict},
    }
    if tenant_id is not None:
        payload["tenant_id"] = tenant_id
    headers = {"x-api-key": api_key} if api_key is not None else {}
    return client.post(f"/v1/tasks/{task_id}/resume", headers=headers, json=payload)


def _approve_and_collect_metadata(
    client: TestClient,
    services: list[Any],
    resumed_results: list[Any],
    paused: dict[str, Any],
    token: str,
    *,
    capability: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Approve through the resume route; return its body and the run metadata of the resumed result.

    The resume route answers with the generic task result; the evidence, event summary, artifact bundle and
    proof summary of the resumed run are built by the host's own run service from that same result.
    """
    resumed = _resume(client, paused["task_id"], token)
    assert resumed.status_code == 200, resumed.text
    body = resumed.json()
    assert body["state"] == "completed", body
    assert len(resumed_results) == 1 and len(services) == 1
    metadata = services[0].build_response_metadata(
        resumed_results[0], capability=capability, tenant_id=LKW_TEST_HOST_TENANT_ID
    )
    return body, metadata


def _assert_synthesize_summary_after_approval(evidence: dict[str, Any]) -> None:
    synth_diag = evidence["diagnostics"].get("lkw.synthesize_summary.v1")
    assert isinstance(synth_diag, dict), evidence["diagnostics"]
    for field in ("write_status", "shadow_write", "source_evidence_count"):
        assert field in synth_diag, synth_diag
    assert synth_diag["shadow_write"] is True
    assert isinstance(synth_diag["write_status"], str) and synth_diag["write_status"]
    assert synth_diag.get("artifact_path") or synth_diag.get("artifact_ref"), synth_diag
    if synth_diag.get("artifact_path") is not None:
        assert isinstance(synth_diag["artifact_path"], str)
    if synth_diag.get("artifact_ref") is not None:
        assert isinstance(synth_diag["artifact_ref"], str)
    if synth_diag.get("reason") is not None:
        assert isinstance(synth_diag["reason"], str)
    if synth_diag.get("content_missing") is not None:
        assert isinstance(synth_diag["content_missing"], bool)
    assert synth_diag.get("content_missing") is not True
    assert synth_diag.get("reason") != "content_missing"


def _synthesize_payload(fixture_path: str, output_name: str, search_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": "synthesize draft",
        "capability": "local.workspace.synthesize",
        "metadata": {
            "shadow_workspace": True,
            "output_name": output_name,
            "search_summary": search_summary,
            "evidence": [
                {
                    "text": _FIXTURE_TEXT,
                    "source_path": fixture_path,
                    "chunk_id": "chunk-smoke-1",
                }
            ],
        },
    }


def _synthesize_until_human_pause(
    client: TestClient,
    stores: list[Any],
    shadow_writes: list[str],
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """The direct synthesize call pends on the human gate with no write. Returns (body, resume_token)."""
    response = client.post(f"{_PREFIX}/run", json={"tenant_id": LKW_TEST_HOST_TENANT_ID, **payload})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("state") == "waiting_for_human", body
    assert shadow_writes == [], "the side effect must not run before the human decision"
    checkpoints = stores[-1].list_for_task(body["task_id"], LKW_TEST_HOST_TENANT_ID)
    assert len(checkpoints) == 1 and checkpoints[0].resume_token
    return body, checkpoints[0].resume_token


def test_lkw_evidence_live_smoke_synthesize(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_run_services: list[Any],
    lkw_resumed_results: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    """Index, search, then the direct synthesize call: pause, approval through the resume route, one write.

    The direct capability runs a one-node governed graph (``capability_nodes``), so the autonomy ASK pauses
    on the canonical HITL gate. Every development assertion runs on the resumed ``completed`` result.
    """
    _, fixture_path = lkw_smoke_workspace
    _post_run(
        lkw_smoke_client,
        {
            "message": "index fixture",
            "capability": "local.workspace.index",
            "metadata": {
                "source_paths": [fixture_path],
                "collection_id": _COLLECTION_ID,
            },
        },
    )
    search_body = _post_run(
        lkw_smoke_client,
        {
            "message": _QUERY,
            "capability": "local.workspace.search",
            "metadata": {
                "query": _QUERY,
                "collection_id": _COLLECTION_ID,
                "top_k": 5,
            },
        },
    )
    search_metadata = _metadata(search_body)
    search_evidence = search_metadata[_EVIDENCE_KEY]["diagnostics"].get("lkw.search_summary.v1")
    assert isinstance(search_evidence, dict)

    paused, token = _synthesize_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        _synthesize_payload(
            fixture_path,
            "synthesis-draft.md",
            {
                "query": _QUERY,
                "num_results": search_evidence.get("num_results", 1),
                "evidence_count": search_evidence.get("evidence_count", 1),
            },
        ),
    )
    _assert_trace_not_exposed(_metadata(paused))

    resumed_body, metadata = _approve_and_collect_metadata(
        lkw_smoke_client,
        lkw_run_services,
        lkw_resumed_results,
        paused,
        token,
        capability="local.workspace.synthesize",
    )
    assert len(lkw_shadow_writes) == 1 and lkw_shadow_writes[0].endswith("synthesis-draft.md")
    assert _FIXTURE_TEXT not in json.dumps(resumed_body)

    _assert_trace_not_exposed(metadata)
    summary = _assert_app_summary(metadata)
    # Only the synthesizer ran: no indexer, no search call.
    assert _agent_invocation_ids(summary) == ["local_synthesizer"], summary
    evidence = _assert_evidence_shell(metadata, capability="local.workspace.synthesize")

    synth_diag = evidence["diagnostics"].get("lkw.synthesize_summary.v1")
    assert isinstance(synth_diag, dict), evidence["diagnostics"]
    for field in ("write_status", "shadow_write", "source_evidence_count"):
        assert field in synth_diag, synth_diag
    # The request evidence survived the checkpoint and resume.
    assert synth_diag["source_evidence_count"] == 1, synth_diag
    _assert_synthesize_summary_after_approval(evidence)

    _assert_no_unsafe_diagnostic_keys(evidence["diagnostics"])
    _assert_raw_text_not_in_evidence(evidence, _FIXTURE_TEXT)
    _assert_runtime_event_summary(metadata, expected_tool_id="workspace.write_file")
    _assert_companion_metadata_unchanged(metadata)


def test_lkw_synthesize_rejection_performs_no_write(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    paused, token = _synthesize_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        _synthesize_payload(
            fixture_path, "rejected-synth.md", {"query": _QUERY, "num_results": 1, "evidence_count": 1}
        ),
    )
    resumed = _resume(lkw_smoke_client, paused["task_id"], token, verdict="reject")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["state"] == "failed", resumed.json()
    assert lkw_shadow_writes == []


def test_lkw_evidence_live_smoke_pipeline(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_run_services: list[Any],
    lkw_resumed_results: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    """Pipeline: pause with no write, approve through the resume route, then every development assertion
    on the resumed ``completed`` result, plus exactly one write."""
    fixture_doc, fixture_path = lkw_smoke_workspace
    original_bytes = fixture_doc.read_bytes()

    paused, token = _run_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        fixture_path=fixture_path,
        output_name="pipeline-synthesis-draft.md",
    )
    _assert_trace_not_exposed(_metadata(paused))

    resumed_body, metadata = _approve_and_collect_metadata(
        lkw_smoke_client,
        lkw_run_services,
        lkw_resumed_results,
        paused,
        token,
        capability="local.workspace.pipeline",
    )
    answer = resumed_body["answer"]
    for agent in _PIPELINE_AGENTS:
        assert f"[{agent}]" in answer, answer
    assert "synthesize complete" in answer and "pipeline-synthesis-draft.md" in answer, answer
    assert len(lkw_shadow_writes) == 1 and lkw_shadow_writes[0].endswith("pipeline-synthesis-draft.md")
    assert _FIXTURE_TEXT not in answer

    # The development assertions, unchanged, on the resumed result.
    _assert_trace_not_exposed(metadata)
    summary = _assert_app_summary(metadata)
    _assert_pipeline_agent_order(summary)
    evidence = _assert_evidence_shell(metadata, capability="local.workspace.pipeline")

    tool_calls = _tool_calls_by_agent(summary)
    assert tool_calls.get("local_indexer", 0) >= 1
    assert tool_calls.get("local_search", 0) >= 1
    assert tool_calls.get("local_synthesizer", 0) >= 1

    synth_diag = evidence["diagnostics"].get("lkw.synthesize_summary.v1")
    assert isinstance(synth_diag, dict), evidence["diagnostics"]
    assert synth_diag.get("shadow_write") is True
    assert synth_diag.get("write_status") not in (None, "")
    assert synth_diag.get("content_missing") is not True
    assert synth_diag.get("reason") != "content_missing"
    assert synth_diag.get("artifact_path") or synth_diag.get("artifact_ref"), synth_diag
    _assert_synthesize_summary_after_approval(evidence)

    _assert_no_unsafe_diagnostic_keys(evidence["diagnostics"])
    _assert_raw_text_not_in_evidence(evidence, _FIXTURE_TEXT)
    _assert_artifact_bundle(metadata)
    _assert_runtime_event_summary_present_and_redacted(metadata)
    _assert_proof_summary(metadata)
    _assert_companion_metadata_unchanged(metadata)

    assert fixture_doc.read_bytes() == original_bytes


def test_lkw_approval_flow_reject_performs_no_write(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    paused, token = _run_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        fixture_path=fixture_path,
        output_name="rejected.md",
    )
    resumed = _resume(lkw_smoke_client, paused["task_id"], token, verdict="reject")
    assert lkw_shadow_writes == []
    assert resumed.status_code == 200, resumed.text
    result = resumed.json()
    assert result["state"] == "failed", result
    assert "synthesize complete" not in result["answer"], result


def test_lkw_approval_flow_repeated_resume_performs_no_second_write(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    paused, token = _run_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        fixture_path=fixture_path,
        output_name="once.md",
    )
    first = _resume(lkw_smoke_client, paused["task_id"], token)
    assert first.status_code == 200, first.text
    assert len(lkw_shadow_writes) == 1
    # The same token and a fresh mutation id: the pause is already consumed.
    again = _resume(lkw_smoke_client, paused["task_id"], token, mutation_id="lkw-smoke-m2")
    assert again.status_code in (404, 409), again.text
    # The very same request replayed.
    replay = _resume(lkw_smoke_client, paused["task_id"], token)
    assert replay.status_code in (404, 409), replay.text
    assert len(lkw_shadow_writes) == 1


def test_lkw_approval_flow_resume_route_authorization_is_enforced(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
) -> None:
    _, fixture_path = lkw_smoke_workspace
    paused, token = _run_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        fixture_path=fixture_path,
        output_name="guarded.md",
    )
    task_id = paused["task_id"]
    no_key = _resume(lkw_smoke_client, task_id, token, api_key=None)
    assert no_key.status_code in (401, 403), no_key.text
    wrong_key = _resume(lkw_smoke_client, task_id, token, api_key="not-the-operator-key")
    assert wrong_key.status_code in (401, 403), wrong_key.text
    other_tenant = _resume(lkw_smoke_client, task_id, token, tenant_id="another-tenant")
    assert other_tenant.status_code in (400, 403, 404, 409), other_tenant.text
    wrong_token = _resume(lkw_smoke_client, task_id, "rt_not_the_token")
    assert wrong_token.status_code == 404, wrong_token.text
    assert lkw_shadow_writes == []
    # The pause is still open and the right operator still completes it.
    ok = _resume(lkw_smoke_client, task_id, token)
    assert ok.status_code == 200, ok.text
    assert len(lkw_shadow_writes) == 1


def test_lkw_resumed_write_runs_through_an_invoker_with_pre_effect_idempotency(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The durable snapshot omits live objects (they used to break serialization); the write on resume still
    goes through the host-owned invoker that holds the idempotency coordinator, never around it."""
    from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
    from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker

    _, fixture_path = lkw_smoke_workspace
    paused, token = _run_until_human_pause(
        lkw_smoke_client,
        lkw_checkpoint_stores,
        lkw_shadow_writes,
        fixture_path=fixture_path,
        output_name="rewired.md",
    )
    persisted = lkw_checkpoint_stores[0].list_for_task(paused["task_id"], LKW_TEST_HOST_TENANT_ID)[0]
    snapshot_metadata = persisted.task_snapshot.get("metadata", {})
    for key in (
        AcpMetadataKey.DECLARATIVE_TOOL_INVOKER,
        AcpMetadataKey.IDEMPOTENCY_STORE,
        AcpMetadataKey.COMPENSATION_QUEUE_STORE,
        AcpMetadataKey.CHECKPOINT_STORE,
    ):
        assert key.value not in snapshot_metadata

    seen: list[tuple[str, bool, bool, int]] = []
    original = RuntimeToolInvoker.invoke

    def spy(self: RuntimeToolInvoker, *args: Any, **kwargs: Any) -> Any:
        request = kwargs["request"]
        seen.append(
            (
                str(request.tool_id),
                self._pre_effect_coordinator is not None,
                bool(request.idempotency_key),
                len(lkw_shadow_writes),
            )
        )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RuntimeToolInvoker, "invoke", spy)
    resumed = _resume(lkw_smoke_client, paused["task_id"], token)
    assert resumed.status_code == 200, resumed.text
    write_calls = [entry for entry in seen if entry[0].endswith("write_file")]
    assert write_calls, seen
    for _tool, has_coordinator, has_key, writes_before in write_calls:
        assert has_coordinator and has_key, seen
        assert writes_before == 0, seen
    assert len(lkw_shadow_writes) == 1


def test_lkw_direct_run_without_pause_persists_no_checkpoint(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
) -> None:
    """Long-running is enabled for every LKW run; a run that never pauses leaves no checkpoint."""
    _, fixture_path = lkw_smoke_workspace
    body = _post_run(
        lkw_smoke_client,
        {
            "message": "index fixture",
            "capability": "local.workspace.index",
            "metadata": {"source_paths": [fixture_path], "collection_id": _COLLECTION_ID},
        },
    )
    assert body["state"] == "completed"
    assert "resume_token" not in body or not body["resume_token"]
    store = lkw_checkpoint_stores[0]
    assert store.list_for_task(body["task_id"], LKW_TEST_HOST_TENANT_ID) == []
    assert store.list_paused() == []


def test_lkw_evidence_live_smoke_synthesize_default_autonomy_pauses_and_refuses_without_port(
    lkw_smoke_client: TestClient,
    lkw_smoke_workspace: tuple[Path, str],
    lkw_checkpoint_stores: list[Any],
    lkw_shadow_writes: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shipped default (ASK) pauses the shadow write; without a continuation port it is refused as before."""
    fixture_doc, fixture_path = lkw_smoke_workspace
    payload = _synthesize_payload(
        fixture_path, "synthesis-draft.md", {"query": _QUERY, "num_results": 1, "evidence_count": 1}
    )

    # Default host: pause, nothing written before a decision.
    paused, _token = _synthesize_until_human_pause(lkw_smoke_client, lkw_checkpoint_stores, lkw_shadow_writes, payload)
    assert not list(fixture_doc.parent.parent.rglob("synthesis-draft.md"))
    assert paused["state"] == "waiting_for_human"

    # No continuation port: the canonical gate cannot carry the ask, so the write is refused, never run.
    monkeypatch.setattr(
        "intergrax.runtime.policy.mse_hitl_effect_gate.resolve_continuation_port_for_mse_hitl_gate",
        lambda *args, **kwargs: None,
    )
    body = _post_run(lkw_smoke_client, payload)
    evidence = _metadata(body)[_EVIDENCE_KEY]
    synth_diag = evidence["diagnostics"].get("lkw.synthesize_summary.v1")
    assert isinstance(synth_diag, dict), evidence["diagnostics"]
    assert synth_diag.get("raw_tool_reason") == "ask_requires_human_approval", synth_diag
    assert synth_diag.get("reason") == "write_failed", synth_diag
    assert not synth_diag.get("artifact_path") and not synth_diag.get("artifact_ref"), synth_diag
    assert lkw_shadow_writes == []
    assert not list(fixture_doc.parent.parent.rglob("synthesis-draft.md"))
