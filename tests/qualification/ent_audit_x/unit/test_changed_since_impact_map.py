from __future__ import annotations

import re
import subprocess
from pathlib import Path

from intergrax.platform.enterprise_audit.changed_since import (
    _check_touched,
    git_changed_files,
    invariant_floor,
    select_checks_for_changed_since,
    unmapped_evol_changed_paths,
)
from intergrax.platform.enterprise_audit.impact_map import (
    WAVE_DIFF_FULL_IMPACT_PREFIXES,
    check_ids_for_changed_path,
    load_default_impact_map,
    selected_check_ids_from_impact,
    unmapped_fail_closed_paths,
    unmapped_product_paths,
)
from intergrax.platform.enterprise_audit.manifest import load_default_manifest

REPO_ROOT = Path(__file__).resolve().parents[4]
_PDC_LADDER = REPO_ROOT / "docs/project/maintainers/qualification/platform_domain_completeness/PDC_SHA_LADDER.md"


def _pdc_baseline_sha() -> str:
    match = re.search(r"\|\s*BASELINE_SHA\s*\|\s*`([0-9a-f]{40})`", _PDC_LADDER.read_text(encoding="utf-8"))
    assert match is not None, "BASELINE_SHA row not found in PDC_SHA_LADDER.md"
    sha = match.group(1)
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert ancestor.returncode == 0, f"PDC BASELINE_SHA {sha} is not an ancestor of HEAD"
    return sha


def test_impact_map_selects_invariant_owner() -> None:
    prefixes = load_default_impact_map()
    ids = check_ids_for_changed_path("intergrax/platform/enterprise_audit/changed_since.py", prefixes)
    assert "C024" in ids
    assert "C029" in ids


def test_unknown_platform_path_fail_closed() -> None:
    prefixes = load_default_impact_map()
    fake_path = "intergrax/platform/enterprise_audit/__totally_unmapped_new_module.py"
    fake = frozenset({fake_path})
    unmapped = unmapped_fail_closed_paths(fake, prefixes=prefixes, entrypoint_covered=frozenset())
    assert fake_path in unmapped


def test_development_wave_diff_residual_modules_map_to_manifest_ids() -> None:
    """NT-043M-S3: slice-2 wave-diff prefixes cover KNOWN_RED / train-parity residual groups."""
    prefixes = load_default_impact_map()
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    samples = (
        "intergrax/background_tasks/worker_runtime.py",
        "intergrax/runtime/sandbox/runtime.py",
        "intergrax/runtime/wiring/llm_resolver.py",
        "agents/local_search/steps.py",
        "intergrax/fastapi_core/app_factory.py",
        "intergrax/runtime/decision_exposure_mapping.py",
        "intergrax/llm/messages.py",
        "intergrax/runtime/governance/governance_policy_decision_evidence_recording.py",
        "intergrax/runtime/governance/production_governance_composition.py",
        "intergrax/runtime/governance/sqlite_execution_metrics_store.py",
        "intergrax/runtime/policy/runtime_policy_engine.py",
    )
    for path in samples:
        ids = check_ids_for_changed_path(path, prefixes)
        assert ids, path
        assert ids <= manifest_ids
        assert len(ids) == len(manifest_ids), path


def test_development_wave_diff_touched_modules_map_to_manifest_ids() -> None:
    """NT-043M-S2: development-tor wave-diff prefixes cover remediation-wave touched modules."""
    prefixes = load_default_impact_map()
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    samples = (
        "intergrax/runtime/interactions/intake_service.py",
        "intergrax/runtime/notifications/factory.py",
        "intergrax/model_inference/contracts.py",
    )
    for path in samples:
        ids = check_ids_for_changed_path(path, prefixes)
        assert ids, path
        assert ids <= manifest_ids
    for prefix in WAVE_DIFF_FULL_IMPACT_PREFIXES:
        sample = f"{prefix}/__wave_diff_probe__.py"
        ids = check_ids_for_changed_path(sample, prefixes)
        assert len(ids) == len(manifest_ids), prefix


def test_select_changed_since_requires_ancestor_sha() -> None:
    checks = load_default_manifest()
    bogus = "0" * 40
    try:
        select_checks_for_changed_since(checks, repo_root=REPO_ROOT, since_sha=bogus)
        raise AssertionError("expected ValueError for non-ancestor since_sha")
    except ValueError as exc:
        assert "ancestor" in str(exc).lower()


def test_development_tor_pdc_changed_since_is_fail_closed_clean() -> None:
    """NT-043M-S4: slice-3 governance closure — CHANGED-SINCE over the PDC range at development head."""
    checks = load_default_manifest()
    baseline = _pdc_baseline_sha()
    changed = git_changed_files(REPO_ROOT, baseline)
    selected = select_checks_for_changed_since(checks, repo_root=REPO_ROOT, since_sha=baseline)
    manifest_ids = {check.check_id for check in checks}
    floor = invariant_floor(checks)
    assert floor <= selected <= manifest_ids
    assert not unmapped_evol_changed_paths(checks, changed)
    prefixes = load_default_impact_map()
    covered = frozenset(p for p in changed if any(_check_touched(c, frozenset({p})) for c in checks))
    assert unmapped_fail_closed_paths(changed, prefixes=prefixes, entrypoint_covered=covered) == frozenset()


def test_digests_rule_selects_the_six_family_checks() -> None:
    ids = check_ids_for_changed_path("intergrax/platform/enterprise_audit/digests.py", load_default_impact_map())
    family_checks = {f"ENT-A-{family}-01" for family in ("AUD", "CTL", "DEBT", "FRZ", "HRN", "TRC")}
    assert sorted((family_checks | {"ENT-A-INV-02"}) - ids) == []


_SLICE_12_MODULES = (
    "agents/dispute_analyst/tests/test_dispute_analyst_agent.py",
    "agents/dispute_intake/tests/test_dispute_intake_agent.py",
    "agents/dispute_scenario/tests/test_dispute_scenario_agent.py",
    "agents/dispute_strategist/tests/test_dispute_strategist_agent.py",
    "intergrax/runtime/codecraft/qualified_capability_execution_handler.py",
    "intergrax/runtime/codecraft/qualified_capability_execution_wiring.py",
    "intergrax/runtime/governance/execution_admission_composition.py",
    "intergrax/runtime/governance/root_execution_authority_admission.py",
    "intergrax/runtime/kernel/step_kernel.py",
    "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
    "intergrax/runtime/transport/bootstrap.py",
)


def test_slice_12_modules_select_the_full_manifest() -> None:
    prefixes = load_default_impact_map()
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    for path in _SLICE_12_MODULES:
        assert (REPO_ROOT / path).is_file(), path
        assert check_ids_for_changed_path(path, prefixes) == manifest_ids, path


def test_slice_12_mapping_does_not_widen_to_unlisted_siblings() -> None:
    """Exact-file rules only: a new module next to a mapped one stays unclassified and is reported."""
    prefixes = load_default_impact_map()
    probes = frozenset(f"{path.rsplit('/', 1)[0]}/__slice_12_probe__.py" for path in _SLICE_12_MODULES)
    for probe in probes:
        assert not check_ids_for_changed_path(probe, prefixes), probe
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    unmapped = unmapped_product_paths(
        probes, prefixes=prefixes, manifest_check_ids=manifest_ids, entrypoint_covered=frozenset()
    )
    assert unmapped == probes


_KR31_MODULES = (
    "intergrax/cli/mvp_evolution.py",
    "intergrax/proof_data/transport/http.py",
    "intergrax/runtime/decision_flow.py",
    "intergrax/runtime/decision_flow_host.py",
    "intergrax/runtime/external_operations/operation_termination.py",
    "intergrax/runtime/token_optimization/proofs/vllm_prefix_cache_live.py",
    "intergrax/speech_adapters/providers/elevenlabs_speech.py",
    "intergrax/utils/egress_http_clients.py",
    "intergrax/websearch/fetcher/http_fetcher.py",
)


def test_kr31_modules_select_the_full_manifest() -> None:
    prefixes = load_default_impact_map()
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    for path in _KR31_MODULES:
        assert (REPO_ROOT / path).is_file(), path
        assert check_ids_for_changed_path(path, prefixes) == manifest_ids, path


_PROBLEM_LIFECYCLE_MODULES = (
    "intergrax/runtime/diagnostics/document_store_problem_persistence.py",
    "intergrax/runtime/diagnostics/problem_lifecycle.py",
)


def test_problem_lifecycle_modules_select_the_full_manifest() -> None:
    prefixes = load_default_impact_map()
    manifest_ids = frozenset(check.check_id for check in load_default_manifest())
    for path in _PROBLEM_LIFECYCLE_MODULES:
        assert (REPO_ROOT / path).is_file(), path
        assert check_ids_for_changed_path(path, prefixes) == manifest_ids, path


_DEFAULT_DENY_RUNTIME_MODULES = (
    "intergrax/runtime/enterprise_reliability/provider_invocation_lifecycle.py",
    "intergrax/runtime/enterprise_reliability/provider_invocation_recovery_execution_validation.py",
    "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
    "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py",
    "intergrax/runtime/adaptive/adaptation_executor.py",
    "intergrax/runtime/adaptive/policy_learning_approval.py",
    "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
    "intergrax/runtime/adaptive/activation_consistency.py",
    "intergrax/runtime/adaptive/adaptation_models.py",
    "intergrax/runtime/adaptive/profile_promotion.py",
    "intergrax/runtime/adaptive/promotion_authority.py",
    "intergrax/runtime/context_lifecycle/sqlite_repository.py",
    "intergrax/runtime/external_operations/worker_execution_ownership_revocation_trust.py",
    "intergrax/runtime/governance/contracts/stage_approval.py",
    "intergrax/runtime/governance/orchestration_governance_evidence_composition.py",
    "intergrax/runtime/governance/sqlite_stage_approval_store.py",
    "intergrax/runtime/middleware/hook_runtime_guard.py",
    "intergrax/runtime/tools/sqlite_idempotency_store.py",
    "intergrax/utils/sqlite_schema_migration.py",
)


def test_unproven_runtime_modules_stay_default_deny() -> None:
    """ECS-S1-16-R1 (V-3): unproven runtime modules select the FULL set, never a subset.

    ECS-S5-42-P13: the form changed. The six R1 modules used to be pinned by having no entry (default deny), which
    contradicted the PDC wave-diff test that requires every touched module to map to a check. They now carry an exact
    FULL entry (with the other PDC-touched modules); the guarantee is kept and stated directly: the final selection
    is the complete manifest set and the mapped ids equal every manifest id, so a subset entry turns this red.
    """
    prefixes = load_default_impact_map()
    checks = load_default_manifest()
    manifest_ids = frozenset(check.check_id for check in checks)
    changed_files = frozenset(_DEFAULT_DENY_RUNTIME_MODULES)
    for path in _DEFAULT_DENY_RUNTIME_MODULES:
        assert (REPO_ROOT / path).is_file(), path
        assert path in WAVE_DIFF_FULL_IMPACT_PREFIXES, path
        assert check_ids_for_changed_path(path, prefixes) == manifest_ids, path
        entrypoint_covered = frozenset(p for p in (path,) if any(_check_touched(c, frozenset({p})) for c in checks))
        unmapped = unmapped_product_paths(
            frozenset({path}),
            prefixes=prefixes,
            manifest_check_ids=manifest_ids,
            entrypoint_covered=entrypoint_covered,
        )
        assert unmapped == frozenset(), path
        selected = frozenset(invariant_floor(checks)) | (
            selected_check_ids_from_impact(frozenset({path}), prefixes=prefixes) & manifest_ids
        )
        assert selected == manifest_ids, path
    assert selected_check_ids_from_impact(changed_files, prefixes=prefixes) == manifest_ids
