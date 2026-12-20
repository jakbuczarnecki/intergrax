"""EQOA-A4-025: every ambient environment access under intergrax/runtime is classified.

The CONFIG-X semantic scan covers inventoried surfaces only. This gate is closed-world
over the whole runtime tree: a new, moved or removed read fails until the table matches.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_ROOT = Path(__file__).resolve().parents[3]
_RUNTIME = _ROOT / "intergrax" / "runtime"
_OS_NAMES = frozenset({"environ", "environb", "getenv", "getenvb"})

# FALLBACK: an explicit argument wins; the environment is used when it is absent.
# INJECTABLE: the whole mapping can be passed in; os.environ is the default.
# AMBIENT: no argument at this site replaces the value read.
# PROOF: token-optimization proof tooling, not a served runtime path.
# Keys are (file under intergrax/runtime, enclosing function); the value is
# (class, number of accesses).
_CLASSIFIED: dict[tuple[str, str], tuple[str, int]] = {
    ("adaptive/agent_design_search/selection_report.py", "build_report_store_from_environment"): ("INJECTABLE", 1),
    ("architecture/release_cycle_tracker.py", "resolve_release_cycle_count"): ("AMBIENT", 1),
    ("attestation/host_attestation.py", "resolve_host_attestation_sealer_from_env"): ("INJECTABLE", 1),
    ("capacity/production_adapters.py", "resolve_kubernetes_backend"): ("AMBIENT", 1),
    ("capacity/prometheus_bridge.py", "query_gauge"): ("AMBIENT", 1),
    ("execution/budget/owner_accounting_factory.py", "build_owner_accounting_from_environment"): ("INJECTABLE", 1),
    ("events/store.py", "resolve_runtime_event_persistence"): ("FALLBACK", 1),
    (
        "external_operations/worker_execution_ownership_revocation_trust.py",
        "resolve_worker_execution_revocation_trust_from_environment",
    ): ("AMBIENT", 1),
    ("interactions/factory.py", "resolve_interaction_settings"): ("FALLBACK", 1),
    ("interactions/verification/factory.py", "resolve_inbound_verifier_settings"): ("FALLBACK", 1),
    ("interactions/verification/slack_signature.py", "_env_truthy"): ("AMBIENT", 1),
    ("interactions/verification/slack_signature.py", "resolve_slack_signing_secret"): ("FALLBACK", 1),
    ("interactions/verification/teams_signature.py", "_env_truthy"): ("AMBIENT", 1),
    ("interactions/verification/teams_signature.py", "resolve_teams_security_token"): ("FALLBACK", 1),
    ("long_running/recurrence_source.py", "resolve_host_recurrence_rules"): ("INJECTABLE", 1),
    ("long_running/wiring.py", "_poll_interval_seconds"): ("FALLBACK", 1),
    ("notifications/backend_contract.py", "resolve_notification_settings"): ("FALLBACK", 4),
    ("notifications/factory.py", "resolve_notification_adapter"): ("AMBIENT", 3),
    ("observability/composition.py", "resolve_revision_ordering_db_path"): ("FALLBACK", 1),
    ("observability/context_counters.py", "context_metrics_enabled"): ("AMBIENT", 1),
    ("observability/export_bridge.py", "is_journal_export_enabled"): ("AMBIENT", 1),
    ("sandbox/manager.py", "resolve_sandbox_root"): ("FALLBACK", 1),
    ("task_memory/store.py", "resolve_task_memory_persistence"): ("FALLBACK", 1),
    ("token_optimization/proofs/config.py", "load_universal_token_optimization_proof_config"): ("PROOF", 1),
    ("token_optimization/proofs/runner.py", "_compose"): ("PROOF", 1),
    ("token_optimization/proofs/vllm_prefix_cache_live.py", "_resolve_env"): ("PROOF", 1),
    ("token_optimization/protected_regions.py", "get_env_protected_terms"): ("INJECTABLE", 1),
    ("workspace/manager.py", "resolve_shadow_root"): ("FALLBACK", 1),
}


def _scan(source: str, rel: str) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    tree = ast.parse(source)
    os_aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "os"
    }

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = node.name
        if isinstance(node, ast.Attribute) and node.attr in _OS_NAMES:
            if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                found[(rel, scope)] += 1
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            if any(alias.name in _OS_NAMES or alias.name == "*" for alias in node.names):
                found[(rel, scope)] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<module>")
    return found


def _discover() -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for path in sorted(_RUNTIME.rglob("*.py")):
        rel = path.relative_to(_RUNTIME).as_posix()
        found.update(_scan(path.read_text(encoding="utf-8-sig"), rel))
    return found


def test_runtime_environment_reads_are_all_classified() -> None:
    expected = Counter({key: count for key, (_, count) in _CLASSIFIED.items()})
    actual = _discover()
    assert dict(actual - expected) == {}, "unclassified os.environ/getenv access"
    assert dict(expected - actual) == {}, "stale classification entry"


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef f():\n    return os.environ.get('X')\n",
        "import os\ndef f():\n    return os.getenv('X')\n",
        "import os as _os\ndef f():\n    return _os.environ['X']\n",
        "from os import getenv\n",
        "from os import environ as e\n",
    ],
)
def test_scanner_detects_each_access_form(source: str) -> None:
    assert sum(_scan(source, "probe.py").values()) == 1
