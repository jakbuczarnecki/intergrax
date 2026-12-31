# © Artur Czarnecki. All rights reserved.

"""Application dependency workspace contract (APPLICATION-DEPENDENCY-ARCHITECTURE-1)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from intergrax.runtime.observability.exporters.otlp.otlp_dependency import OTLP_OBSERVABILITY_PROFILE_EXTRA

REPO = Path(__file__).resolve().parents[3]
APPLICATIONS = (
    "attestation_demo",
    "dispute_sim_application",
    "governed_contractor_application",
    "intergrax_assistant_application",
    "lab_application",
    "legal_application",
    "local_workspace_application",
    "poc_template_application",
    "research_application",
)
LKW = "local_workspace_application"


def _load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


@pytest.mark.gate
def test_root_workspace_lists_all_real_applications() -> None:
    root = _load_toml(REPO / "pyproject.toml")
    members = root["tool"]["uv"]["workspace"]["members"]
    for name in APPLICATIONS:
        assert f"applications/{name}" in members
    deps = "\n".join(root["project"]["dependencies"])
    for name in APPLICATIONS:
        assert name not in deps
        assert f"intergrax-{name.replace('_', '-')}" not in deps


@pytest.mark.gate
@pytest.mark.parametrize("app_pkg", APPLICATIONS)
def test_application_pyproject_workspace_contract(app_pkg: str) -> None:
    path = REPO / "applications" / app_pkg / "pyproject.toml"
    assert path.is_file(), f"missing {path}"
    data = _load_toml(path)
    deps = data["project"]["dependencies"]
    assert any(dep.startswith("Intergrax-ai") for dep in deps)
    assert data["tool"]["uv"]["package"] is False
    assert data["tool"]["uv"]["sources"]["Intergrax-ai"] == {"workspace": True}
    assert any(dep.startswith("intergrax-") and dep.endswith("-agent") for dep in deps), (
        f"{app_pkg} must declare at least one Tier-2 agent package"
    )

    dockerfile = (REPO / "applications" / app_pkg / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert f"--project applications/{app_pkg}" in dockerfile
    assert re.search(r"uv sync[^\n]*--extra ", dockerfile) is None
    assert (
        "build_application_image.py" in dockerfile
        or "runtime-graph" in dockerfile.lower()
        or "materialized" in dockerfile.lower()
    )
    assert "COPY agents/local_" not in dockerfile or "materialized" in dockerfile.lower()
    deploy = REPO / "applications" / app_pkg / "docs" / "BUILD_AND_DEPLOY.md"
    text = deploy.read_text(encoding="utf-8")
    assert "pyproject.toml" in text
    assert (
        "APPLICATION_DEPENDENCY_MODEL" in text
        or "APPLICATION_RUNTIME_GRAPH_MODEL" in text
        or "--project applications/" in text
        or "build_application_image.py" in text
    )
    assert "\x08" not in text
    assert "```bash" in text
    assert text.count("## Application dependency project") >= 1
    assert text.count("```") % 2 == 0

    ignore = (REPO / "applications" / app_pkg / "docker" / ".dockerignore").read_text(encoding="utf-8")
    assert ".git" in ignore
    assert ".venv" in ignore
    assert ".env" in ignore
    # No hand-written agent allowlists — graph comes from pyproject.
    assert "!agents/" not in ignore
    for line in ignore.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        assert not line.startswith(" ") and not line.startswith("\t"), (
            f"{app_pkg} .dockerignore has indented rule: {line!r}"
        )


@pytest.mark.gate
def test_scaffold_dependency_docs_have_valid_bash_fences(tmp_path: Path) -> None:
    from intergrax.scaffold.new_application import create_application

    target = create_application(
        name="dep_fence_scaffold",
        agents=["echo"],
        profile="lab",
        root=tmp_path,
        port=8192,
        force=True,
    )
    for rel in ("docs/BUILD_AND_DEPLOY.md", "docs/ARCHITECTURE.md"):
        text = (target / rel).read_text(encoding="utf-8")
        assert "\x08" not in text
        assert "```bash" in text
        assert text.count("## Application dependency project") == 1
        assert text.count("```") % 2 == 0
    pyproject = _load_toml(target / "pyproject.toml")
    assert any("echo-agent" in dep for dep in pyproject["project"]["dependencies"])
    dockerignore = (target / "docker" / ".dockerignore").read_text(encoding="utf-8")
    assert ".git" in dockerignore
    assert "!agents/" not in dockerignore


@pytest.mark.gate
def test_lkw_selects_slack_and_related_extras() -> None:
    data = _load_toml(REPO / "applications" / LKW / "pyproject.toml")
    joined = "\n".join(data["project"]["dependencies"])
    for extra in (
        "integrations-slack",
        "integrations-mongodb",
        "integrations-sentry",
        "integrations-kafka",
        "llm-ollama",
        "vector-qdrant",
        "rag-langchain-embeddings",
    ):
        assert extra in joined


# Prints, per application, what its shipped environment profile binds. The shipped configuration is the
# profile in code plus the LLM selection that ``.env.example`` sets; no other process setting is kept.
_BOUND_PROVIDERS_PROBE = """
import importlib, json, os, pathlib, re, sys

from intergrax.applications._shared.runtime_event_delivery_wiring import resolve_observability_export_profile
from intergrax.contracts.observability_export import ExporterKind
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug


def environment_of(app):
    manifests = importlib.import_module(app + ".manifest")
    if app == "legal_application":
        # The legal LLM selection is bound from settings when the host builds its manifest.
        from legal_application.host.settings import LegalBackendSettings
        from legal_application.host.wiring import build_legal_manifest

        return build_legal_manifest(LegalBackendSettings.from_env()).environment
    if app == "governed_contractor_application":
        # Its manifest declares no environment; the host factory builds this one.
        from governed_contractor_application.host.environment_profile import (
            build_governed_contractor_environment_profile,
        )
        from governed_contractor_application.host.settings import GovernedContractorBackendSettings

        return build_governed_contractor_environment_profile(GovernedContractorBackendSettings.from_env())
    declared = [v for v in vars(manifests).values() if type(v).__name__ == "ApplicationManifest"]
    if not declared:
        name = next(n for n in vars(manifests) if n.startswith("build_") and n.endswith("_manifest_default"))
        declared = [getattr(manifests, name)()]
    return declared[0].environment


prefixes = ("INTERGRAX_", "LEGAL_", "RESEARCH_", "DISPUTE_SIM_", "GOVERNED_", "LOCAL_", "LKW_", "LAB_")
base = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
repo = pathlib.Path(sys.argv[1])
bound = {}
for app in sys.argv[2:]:
    os.environ.clear()
    os.environ.update(base)
    example = (repo / "applications" / app / ".env.example").read_text(encoding="utf-8")
    os.environ.update(re.findall(r"^([A-Z0-9_]*LLM_(?:PROVIDER|MODEL))=(\\S+)", example, re.MULTILINE))
    env = environment_of(app)
    integration = env.integration_profile
    export = resolve_observability_export_profile(env).exporter_kind
    bound[app] = {
        "llm": llm_provider_slug(env.llm_profile.provider) if env.llm_profile else None,
        "embedding": str(integration.slug_for_category(IntegrationCategory.EMBEDDING_PROVIDER) or "") or None,
        "vector": str(integration.slug_for_category(IntegrationCategory.VECTOR_STORE) or "") or None,
        "otlp": export in (ExporterKind.OTLP, ExporterKind.DISTRIBUTED_OTLP),
        "providers": sorted(
            str(slug)
            for slug in (
                integration.slug_for_category(category)
                for category in (
                    IntegrationCategory.RELATIONAL_STORE,
                    IntegrationCategory.RERANK_PROVIDER,
                    IntegrationCategory.SEARCH_PROVIDER,
                    IntegrationCategory.DOCUMENT_PARSER,
                )
            )
            if slug
        ),
    }
print("BOUND=" + json.dumps(bound))
"""

_EMBEDDING_EXTRAS = {"ollama": "rag-langchain-embeddings"}

# Extra of the root project that carries each other bound provider's client. None: there is nothing to
# declare (SQLite is in the standard library).
_PROVIDER_EXTRAS: dict[str, str | None] = {
    "cohere_rerank": "llm-cohere-native",
    "docling": "parsing-docling",
    "google_cse": "integrations-requests",
    "jina_rerank": "integrations-requests",
    "postgresql": "integrations-postgresql",
    "sqlite": None,
}

# Applications whose shipped profile binds a provider their dependency project does not declare. Each entry
# is the exact gap, so the test fails when it grows and when it is repaired.
_UNDECLARED_EXTRAS: dict[str, tuple[set[str], str]] = {}


@pytest.fixture(scope="module")
def bound_providers() -> dict[str, dict]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    probe = subprocess.run(
        [sys.executable, "-c", _BOUND_PROVIDERS_PROBE, str(REPO), *APPLICATIONS],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr[-4000:]
    [line] = [line for line in probe.stdout.splitlines() if line.startswith("BOUND=")]
    return json.loads(line.removeprefix("BOUND="))


@pytest.mark.gate
@pytest.mark.parametrize("app_pkg", APPLICATIONS)
def test_application_declares_extras_of_its_shipped_providers(app_pkg: str, bound_providers: dict[str, dict]) -> None:
    bound = bound_providers[app_pkg]
    needed: set[str] = set()
    if bound["llm"]:
        needed.add(f"llm-{bound['llm']}")
    if bound["embedding"]:
        needed.add(_EMBEDDING_EXTRAS[bound["embedding"]])
    if bound["vector"]:
        needed.add(f"vector-{bound['vector']}")
    if bound["otlp"]:
        needed.add(OTLP_OBSERVABILITY_PROFILE_EXTRA)
    needed.update(extra for slug in bound["providers"] if (extra := _PROVIDER_EXTRAS[slug]))
    assert needed <= set(_load_toml(REPO / "pyproject.toml")["project"]["optional-dependencies"])

    data = _load_toml(REPO / "applications" / app_pkg / "pyproject.toml")
    declared: set[str] = set()
    for dep in data["project"]["dependencies"]:
        match = re.fullmatch(r"Intergrax-ai\[([^\]]+)\]", dep)
        if match:
            declared.update(extra.strip() for extra in match.group(1).split(","))
    gap, reason = _UNDECLARED_EXTRAS.get(app_pkg, (set(), ""))
    assert needed - declared == gap, f"{app_pkg}: undeclared extras {sorted(needed - declared)} {reason}"


@pytest.mark.gate
def test_lkw_runtime_graph_includes_ollama_client(tmp_path: Path) -> None:
    from intergrax.application_runtime_graph import (
        load_application_runtime_graph,
    )
    from intergrax.applications._shared.application_build_context import (
        materialize_application_build_context,
    )

    graph = load_application_runtime_graph(REPO, LKW)
    assert "llm-ollama" in graph.platform_extras

    out = tmp_path / "ctx"
    materialize_application_build_context(
        repo_root=REPO,
        application=LKW,
        output=out,
        pkg_port=8020,
    )
    lock_text = (out / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "ollama"' in lock_text


@pytest.mark.gate
def test_lkw_runtime_graph_includes_qdrant_client(tmp_path: Path) -> None:
    from intergrax.application_runtime_graph import (
        load_application_runtime_graph,
    )
    from intergrax.applications._shared.application_build_context import (
        materialize_application_build_context,
    )

    graph = load_application_runtime_graph(REPO, LKW)
    assert "vector-qdrant" in graph.platform_extras

    out = tmp_path / "ctx"
    materialize_application_build_context(
        repo_root=REPO,
        application=LKW,
        output=out,
        pkg_port=8020,
    )
    lock_text = (out / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "qdrant-client"' in lock_text


@pytest.mark.gate
def test_lkw_runtime_graph_includes_langchain_ollama_embeddings(tmp_path: Path) -> None:
    from intergrax.application_runtime_graph import (
        load_application_runtime_graph,
    )
    from intergrax.applications._shared.application_build_context import (
        materialize_application_build_context,
    )

    graph = load_application_runtime_graph(REPO, LKW)
    assert "rag-langchain-embeddings" in graph.platform_extras

    out = tmp_path / "ctx"
    materialize_application_build_context(
        repo_root=REPO,
        application=LKW,
        output=out,
        pkg_port=8020,
    )
    lock_text = (out / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "langchain-ollama"' in lock_text


@pytest.mark.gate
def test_scaffold_emits_application_pyproject(tmp_path: Path) -> None:
    from intergrax.scaffold.new_application import create_application

    target = create_application(
        name="dep_model_scaffold",
        agents=["echo"],
        profile="lab",
        root=tmp_path,
        port=8191,
        force=True,
    )
    pyproject = target / "pyproject.toml"
    assert pyproject.is_file()
    data = _load_toml(pyproject)
    assert data["tool"]["uv"]["sources"]["Intergrax-ai"] == {"workspace": True}
    assert "intergrax-echo-agent" in data["tool"]["uv"]["sources"]
    dockerfile = (target / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert f"--project applications/{target.name}" in dockerfile
    assert "--extra " not in dockerfile.split("uv sync", 1)[-1].split("\n", 1)[0]
    compose = (target / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "runtime-context" in compose
    assert "context: ../../.." not in compose


# System libraries that importing the local docling converter needs: it loads ``cv2`` (the non-headless
# ``opencv-python``), which the slim Debian bookworm base images do not carry.
_DOCLING_SYSTEM_PACKAGES = {"libgl1", "libglib2.0-0"}


def _runtime_stage_packages(dockerfile: str) -> set[str]:
    """Words of the ``apt-get install`` instructions in the last (runtime) stage."""
    stage = re.split(r"(?m)^FROM ", dockerfile)[-1].replace("\\\n", " ")
    installs = [line for line in stage.splitlines() if line.startswith("RUN ") and "apt-get install" in line]
    return {word for line in installs for word in line.split()}


def _declared_extras(pyproject: Path) -> set[str]:
    declared: set[str] = set()
    for dep in _load_toml(pyproject)["project"]["dependencies"]:
        match = re.fullmatch(r"Intergrax-ai\[([^\]]+)\]", dep)
        if match:
            declared.update(extra.strip() for extra in match.group(1).split(","))
    return declared


@pytest.mark.gate
@pytest.mark.parametrize("app_pkg", APPLICATIONS)
def test_docling_application_images_install_system_packages(app_pkg: str) -> None:
    app_dir = REPO / "applications" / app_pkg
    if "parsing-docling" not in _declared_extras(app_dir / "pyproject.toml"):
        pytest.skip("application does not declare parsing-docling")
    images = [
        path
        for path in sorted((app_dir / "docker").glob("Dockerfile*"))
        if f"--project applications/{app_pkg}" in path.read_text(encoding="utf-8")
    ]
    assert app_dir / "docker" / "Dockerfile" in images
    for path in images:
        missing = _DOCLING_SYSTEM_PACKAGES - _runtime_stage_packages(path.read_text(encoding="utf-8"))
        assert not missing, f"{path.name}: runtime stage lacks {sorted(missing)}"


@pytest.mark.gate
@pytest.mark.parametrize("profile", ("lab", "product"))
def test_scaffolded_application_declares_docling_and_its_system_packages(profile: str, tmp_path: Path) -> None:
    from intergrax.scaffold.new_application import create_application

    target = create_application(
        name=f"dep_docling_{profile}",
        agents=["echo"],
        profile=profile,
        root=tmp_path,
        port=8193,
        force=True,
    )
    assert "parsing-docling" in _declared_extras(target / "pyproject.toml")
    dockerfile = (target / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert _DOCLING_SYSTEM_PACKAGES <= _runtime_stage_packages(dockerfile)
