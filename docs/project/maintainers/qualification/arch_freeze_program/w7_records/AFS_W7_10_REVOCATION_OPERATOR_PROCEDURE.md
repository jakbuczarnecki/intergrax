# AFS-W7-10: operator procedure for the emergency revocation entry point (EX-D1-03)

- Date: 2026-12-21. Facts at M3 `026479a835588a281517cf302e390e6770b725bc`; every statement below was read from the code named next to it.
- This record changes no status. EX-D1-03 stays an accepted exception; whether this procedure satisfies "with an operator procedure" (DS-EXC, MEP:308) is for the Operator.
- Scope: what an operator can do today with existing code. No command is invented. Where no code exists, the step says so.

## 1. Result in one paragraph

The only authorized revocation entry point of agent distribution is the method `AgentPlatformAdminService.respond_to_emergency_revocation` (`intergrax/agent_distribution/admin_service.py:1760`). It is a Python method, not a command: no CLI, script, HTTP route, scheduler task or revocation-feed subscriber calls it (a search of `intergrax/`, `applications/` and `scripts/` finds only its definition, the gate declaration `scripts/gates/not_composed_declarations.py:22` and tests). The revocation list it evaluates is a callable the host must inject; no shipped composition connects it to a revocation list (one shipped file loader exists for the strict serving startup of the governed-contractor host, see section 3, but it does not feed this method). So the procedure below can be carried out only by running host-side Python that builds the service with a real revocation state. Steps that need code that does not exist are marked **NOT POSSIBLE WITH EXISTING CODE**.

## 2. Who may call it

- The caller passes a `RequestIdentity` (`intergrax/contracts/agent_run.py:25`; `tenant_id`, optional `user_id`, `principal_type`, `auth_subject`) as `principal`.
- First check (`admin_service.py:2386`): the tenant that owns the application environment (resolved by the injected `ApplicationEnvironmentTenantResolver`) must equal `principal.tenant_id`; otherwise `AgentPlatformAdminGovernanceBlockedError("AP-11_BLOCKED_BY_TENANT_AUTHORITY", ...)` is raised and nothing changes.
- When the serving record has a prior revision (a rollback is possible), the call is authorized as a rollback mutation through the injected `ControlPlaneMutationAuthorizationBoundary` (`admin_service.py:1796-1812`, `_authorize_rollback`, `admin_service.py:2741`). The principal must be allowed by that boundary; a denial raises and nothing changes.
- Without a `ApplicationEnvironmentTenantResolver` the call raises `AgentPlatformAdminBlockedError("AP-11_BLOCKED_BY_MISSING_TENANT_AUTHORITY")` (`admin_service.py:2375`). Without a mutation authorization boundary the rollback authorization and the serving stop raise `AP-11_BLOCKED_BY_MISSING_MUTATION_AUTHORIZATION_BOUNDARY` (`admin_service.py:2364`).
- Which principals the boundary admits is host configuration; this record does not name one.

## 3. Inputs

| Input | Where it comes from | Source |
| --- | --- | --- |
| `application_id`, `application_environment_id` | the caller | `admin_service.py:1760-1766` |
| `principal` | the caller | same |
| `expected_current_traffic_revision_id`, `expected_serving_pointer_revision` | optional caller guards; when set and the serving record differs, the response is `BLOCKED_NO_SAFE_TARGET` with reason `serving_pointer_mismatch` and nothing is changed | `emergency_revocation_response.py:476-505` |
| revocation state (`AgentPackageTrustRevocationState`: revoked publisher ids, package digests, evidence ids, catalog source ids, disabled catalog source ids) | `package_trust_revocation_state_source`, a callable the host injects; the caller cannot substitute it | `admin_service.py:1818`, `trust.py:295` |
| trust policy and evaluation time | `package_trust_policy_source`, `package_trust_evaluation_time_source`, injected (default: an empty policy and the UTC clock) | `admin_service.py:1819-1820` |

An enabled roster entry becomes an impact when its package digest, its publisher id or one of its trust evidence ids is in the state (`emergency_revocation_response.py:565-640`; the catalog source fields are not read there). It also becomes an impact with reason `active_trust_evidence_unavailable` when the entry has no active installation or no stored trust record, whatever the state holds. Consequence: calling the method with an empty state against a serving revision whose installations lack a trust record is not a no-op; it can end in the serving stop of section 5.

**Preparing the revocation state.** The production composition (`ProductionPackageTrustComposition`, `intergrax/applications/_shared/production_agent_capability_runtime.py:130`) requires a `revocation_state_source` callable but ships no loader for it: the only provided source is the empty `_empty_revocation_state` of the lab composition (`production_agent_capability_runtime.py:168-188`), which the strict startup refuses. One file loader does exist elsewhere: `load_strict_serving_package_trust_from_env` (`intergrax/applications/_shared/strict_serving_package_trust.py:124`) reads a JSON file named by `INTERGRAX_STRICT_PRODUCTION_PACKAGE_TRUST_FILE` (keys `revocation_state`, `max_qualification_age_seconds`, `publisher_keys`; the file is re-read on every evaluation; digests are normalized). It is called only by the governed-contractor strict serving command (`applications/governed_contractor_application/host/package_b_strict_production_serving_command.py:182`) and feeds the serving-time trust admission of the ACTIVE revision at startup (`strict_production_serving_launcher.py:393-412`), which refuses a revoked package digest. That command builds no admin service and never calls `respond_to_emergency_revocation`. Its `revocation_state_source` has the type the admin service expects, so a host could pass it into a non-lab `ProductionPackageTrustComposition`; no shipped host does, and writing that composition is host code, not an operator step. For every other host, where the revocation data comes from is not defined by any code at M3.

## 4. Steps

1. **Obtain the admin service.** `build_production_agent_platform_admin_service` (`production_agent_capability_runtime.py:317`) builds it; `ProductionAgentCapabilityRuntime.admin_service` (`production_agent_capability_runtime.py:268`, `build_production_agent_capability_runtime` at `:409`) exposes it. It must be built with a non-lab `ProductionPackageTrustComposition` (a non-lab policy must set `forbid_unsigned_or_unqualified`, `__post_init__` at `:144-163`) whose `revocation_state_source` returns the real revocation state. **How an operator reaches that live instance in a running host: NOT POSSIBLE WITH EXISTING CODE** (no shipped host, route or script hands it out; it can be reached only by host code or a test harness that builds the same composition against the same durable stores).
2. **Call** `admin_service.respond_to_emergency_revocation(application_id=..., application_environment_id=..., principal=RequestIdentity(tenant_id=...), expected_current_traffic_revision_id=..., expected_serving_pointer_revision=...)`. The two `expected_*` arguments are optional; supplying them makes the call refuse when the serving pointer moved after the operator read it.
3. **Read the returned `AgentEmergencyRevocationResponse`** (`emergency_revocation_response.py:130-145`): `action`, `response_reason_code`, `impacts`, `affected_packages`, `observed_serving_revision_id`, `rollback_target_revision_id`, `final_serving_revision_id`, `audit_event_types`.

## 5. Effects

The method evaluates once; it does not loop and has no hidden kill switch.

| Situation | `action` / reason | Effect | Source |
| --- | --- | --- | --- |
| no serving revision | `no_action` / `no_serving_revision` | none | `emergency_revocation_response.py:238-248` |
| serving revision has no enabled package matched by the revocation state | `no_action` / `no_active_revocation` | none | `:264-276` |
| matched, caller's expected pointer differs | `blocked_no_safe_target` / `serving_pointer_mismatch` | none | `:278-280,476-505` |
| matched, a prior revision exists and passes current trust admission | `rollback` / `safe_rollback_completed` | the serving pointer moves to the prior revision through `ActivationService.rollback` (compare-and-set on the expected revision and pointer); events `agent_trust.active_revocation_detected`, `agent_trust.emergency_rollback_completed` are listed in `audit_event_types` | `:391-415` |
| rollback done but the drain of the old revision did not finish | `rollback` / `drain_recovery_required` | pointer moved; the operator must complete the drain with `complete_revision_drain` (`admin_service.py:1949`) | `:416-438` |
| rollback lost a race | `blocked_no_safe_target` / `rollback_conflict` | none; re-run | `:439-456` |
| no prior revision, prior revision untrusted, trust evidence unavailable, or the rollback failed | `blocked_no_safe_target` / `no_prior_revision`, `rollback_target_untrusted`, `active_trust_evidence_unavailable`, `rollback_failed` | the serving revision's deployment instance is marked failed through `mark_post_cutover_failure` with evidence ref `emergency-revocation:<reason>`, and `agent_trust.emergency_serving_stopped` is emitted; the serving pointer and the response action are unchanged. If the serving revision changed meanwhile: `agent_trust.emergency_serving_stop_superseded`, nothing stopped | `admin_service.py:1823-1835,1838-1925`, `_EMERGENCY_SERVING_STOP_REASONS` at `:240` |

Events reach the host's `lifecycle_event_sink` only for the stop and stop-superseded paths (`_emit_events`, `admin_service.py:2156`); for the rollback and no-action paths the event types appear only in the returned response, because the method returns the response without delivering them (`admin_service.py:1823-1824`).

## 6. How to verify

- The returned response: `action`, `response_reason_code` and `final_serving_revision_id` (equal to `rollback_target_revision_id` after a completed rollback).
- Read the serving record again (`ApplicationEnvironmentServingStore.get_serving_record`): `traffic_serving_revision_id` is the prior revision and `serving_pointer_revision` increased.
- For a stop: the deployment instance of the revoked revision is `failed` (`DeploymentInstanceStore.get_instance`), and the sink received `agent_trust.emergency_serving_stopped` (in the production composition the `_LifecycleEvidenceSink` writes one security audit entry per event, `production_agent_capability_runtime.py:196`).
- Repeat the call with the same revocation state: a completed rollback now reports `no_action` / `no_active_revocation`.
- Tests that pin this behaviour: `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py`, `tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py`, `tests/integration/agent_distribution/test_ac6_trust_lifecycle_e2e.py`, `tests/qualification/pdc_x/d1/test_d1_adversarial_lifecycle.py`.
- Whether the processes that already serve traffic stop using the revoked revision after the pointer moved: not derived here (not read at M3 in this item).

## 7. Failure behaviour

- Governance denial, missing tenant resolver or missing boundary: an exception, nothing changed.
- `RuntimeActivationConflict` raised by the serving stop propagates; the caller retries (`admin_service.py:1840-1850`).
- A failing lifecycle sink on the stop path raises `LifecycleEvidenceSinkError` after the store writes are committed (`admin_service.py:2156-2180`); the stop is not undone.
- An active revision without roster authority raises `EffectiveRosterAuthorityNotFound` (`emergency_revocation_response.py:256-262`).
- Fail-closed construction: the response is never silently empty; every block names a reason code.

## 8. What is missing for EX-D1-03 as written

The trigger asks for "a revocation-feed subscriber or documented operator procedure that invokes the now-authorized entry point". This record documents the invocation. The following parts do not exist at M3 and are not claimed: a shipped connection of any revocation source to this method (the strict-serving file loader of section 3 feeds a different check), an operator-reachable command or route, a subscriber, and a decision about which principals the mutation boundary admits. Closing the exception is reserved for the Operator.
