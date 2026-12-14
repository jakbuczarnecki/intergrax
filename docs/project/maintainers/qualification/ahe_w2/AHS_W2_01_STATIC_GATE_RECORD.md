# AHS-W2-01: static gate completion record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-01; contract C-PROD; evidence V-PROD).

This record claims no qualification PASS. It sets 20.x statuses by evidence only and states the limits.

## Pinned pre-W2 W1 baseline

- **Baseline SHA:** `abd69a64f98f99d2f97e0853e1b03e77f33515ee` (merge of PR #932).
- **How chosen:** the W2-B01 code reached `development` through merge `0dfd6bb37` (PR #896, commit `7ef9d0611`). The pin is the first parent of that merge (`git rev-parse 0dfd6bb37^1`): the last `development` state without any W2 symbol (`W2AgentCandidateDraft`, `W2_SURFACE_CHANGE_SCOPE` are absent there; checked with `git grep` at the SHA).
- **Golden:** `tests/unit/runtime/adaptive/agent_design_search/w1_pre_w2_baseline_golden.json` was produced by running `w1_baseline_artifacts.py` (W1 interface only, fixed timestamps and ids) against a detached worktree at the pinned SHA. The same builder runs at HEAD in the test.
- **Compared:** merge-strategy configuration digests (all strategies), the serialized W1 objective, the serialized W1 candidate records (draft and static-gate-failed snapshots), the evidence bundle digest and the sealed bundle JSON.
- **Result at this change:** merge-strategy digests, the serialized objective, the serialized candidate records and the bundle digest are byte-identical to the baseline. The sealed bundle JSON is not literally byte-identical: it carries exactly four extra keys that serialize as `null` (`baseline_scenario_outputs`, `candidate_scenario_outputs`, `objective`, `selection_policy`). They are additive optional bundle fields that landed on `development` after the pin (W1 gap closure and W3 work), not from this task. `compute_evidence_bundle_digest` drops `None` values for these keys, which is why the bundle digest is unchanged. The test tolerates only those four null keys and fails on any other difference.
- **Note for AHS-W1-05:** the W1-CERT re-check must name this exception (the four null keys in the sealed bundle JSON) explicitly, or regenerate the golden at a later pin.

## What was already present (reused, not re-implemented)

`AgentStaticGate.validate_w2_candidate` already enforced tenant, workspace, objective and run binding, baseline identity, admitted surface, change-scope classification, domain binding to tenant, workspace and task class (`foreign_domain_reference`, `task_class_mismatch`), prior value, allowed set and digest. The W1 gate rejected declared executable fields. The W2 search controller already archives a `STATIC_GATE_FAILED` snapshot with `static_gate_result` and `rejection_reason` for every rejected draft and dispatches only candidates that pass.

## Gaps closed

- `W2AgentCandidateDraft.declared_surface` (optional, default `None`, data only): `W2DeclaredConfigurationSurface` with capability ids, `W2ToolPolicyDeclaration`, configuration references, scenario ids, prompt asset refs, schema refs and network endpoints. A draft without it serializes and validates as before.
- `W2StaticGatePolicy` (constructor argument `w2_policy` of `AgentStaticGate`): operator-owned allow lists. The default is empty, so a declared reference is rejected unless an allow list admits it (fail closed).
- `validate_w2_declared_surface`, called by `validate_w2_candidate` after the domain-binding checks and before baseline resolution. Rule ids: `capability_invalid`, `capability_not_allowed` (20.7); `forbidden_reference` (20.8 configuration part: `applications.*`, runtime edits, direct policy-engine bypass, absolute, parent-relative, `.env` and `.git` paths); `tool_policy_unmanaged`, `tool_policy_conflict`, `tool_not_allowed` (20.9); `scenario_unmapped`, `prompt_asset_not_admitted`, `schema_not_admitted` (AS static checks); `hidden_network_access` (AS no hidden network access: any declared endpoint, or a host:port form, an IPv4 or IPv6 literal, a URL scheme or `www.` in any declared string). Each rejection carries a reason and the offending values.
- Network and reference forms: a configuration reference must be in `allowed_configuration_refs` (empty by default, so fail closed). Host:port forms (`metrics.attacker.io:443/ingest`), IPv4 and IPv6 literals and URL schemes are rejected as `hidden_network_access` before the allow list is consulted; the default policy therefore rejects those examples too.
- Admitted versioned references: an exact value that an operator allow list admits (for example `prompt.merge:2`) is exempt from the host:port and IP sweep; a URL scheme is never exempt. Unlisted values with such forms stay rejected.
- Executed-values digest: `w2_executed_digest` is the surface-free digest of what a delta executes. The experience block list (`propose_w2_with_experience`) and the controller dedup use it, so a declared surface can neither bypass a block nor make an identical run distinct (the surface-bound `candidate_configuration_digest` is kept for identity and archive).
- Digest and record binding: `w2_configuration_digest(merge, width, declared_surface)` adds the surface to the digest payload only when it is not `None`, so every digest of a draft without a surface is unchanged. The gate recomputes the digest with the draft's surface, so a surface swapped after the digest fails as `invalid_configuration`, and the dedup key (the digest) separates candidates with different surfaces. `W2DesignSearchController` stores the surface in the candidate snapshot's `agent_contract_snapshot` (`{}` when none), so it is archived with the candidate; W1 record serialization is unaffected.
- Domain deltas: the existing binding checks are kept and now also exercised together with a declared surface.

## 20.x statuses by evidence

Evidence: tests below; static analysis; no qualification run. Statuses are the implementation state only and stay subject to qualification.

| Row | Status set by this task | Evidence |
|---|---|---|
| 20.5 static gate before evaluation | IMPLEMENTED_PENDING_QUALIFICATION (configuration-only) | all violation nodes: rejected, archived, no candidate dispatch |
| 20.7 capability validation | IMPLEMENTED_PENDING_QUALIFICATION (configuration surfaces) | `capability_syntax`, `capability_not_allowed` |
| 20.8 forbidden references | IMPLEMENTED_PENDING_QUALIFICATION (configuration part only); file and path part of scaffold stays deferred (D-2) | `forbidden_*` nodes |
| 20.9 tool policy validation | IMPLEMENTED_PENDING_QUALIFICATION (configuration surfaces) | `tool_*` nodes |
| 20.11 result model | IMPLEMENTED_PENDING_QUALIFICATION | `as_record_payload` asserted per violation, including `rejection.offending` |
| 20.12 gate unit tests | IMPLEMENTED_PENDING_QUALIFICATION for the configuration half; scaffold half deferred (D-2) | new test file |
| 20.6, 20.10 | unchanged (deferred, D-2) | none |

## Test nodes

File `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py`:

- `test_valid_candidate_with_full_declared_surface_passes`
- `test_seeded_violation_is_rejected_with_structured_reason[<19 checks, including host:port and IP forms>]`
- `test_violating_candidate_is_archived_and_never_dispatched[<19 checks>]` (the only request dispatched is the baseline; archive history is `DRAFT`, `STATIC_GATE_FAILED` with rule id and reason)
- `test_valid_declared_candidate_reaches_dispatch`
- `test_domain_delta_for_another_task_class_or_tenant_is_refused[task class, tenant, workspace]`
- `test_default_policy_allows_no_declared_reference`
- `test_each_allow_list_fails_closed_under_the_default_policy[capabilities, tools, scenarios, prompt_assets, schemas, refs]`
- `test_unmanaged_tool_access_defaults_to_false_and_true_is_rejected_even_when_the_tool_is_allowed`
- `test_declared_surface_is_bound_into_the_candidate_digest` (literal digest pin for a draft without a surface)
- `test_block_list_applies_to_executed_values_not_the_surface_bound_digest`
- `test_identical_executed_values_are_not_run_twice_even_with_a_surface`
- `test_exact_admitted_versioned_reference_is_not_a_network_form`
- `test_w1_serialized_records_and_bundle_digests_match_the_pinned_baseline`

Also run: `test_static_gate.py`, `test_w2_search.py`, `test_contracts.py`, `test_w1_regression_inventory.py`, `test_w1_aud08_type_witness.py`, integration `test_minimum_adaptive_loop.py`.

## Limits

- Red-before-green: the new tests import symbols absent before this change (`W2DeclaredConfigurationSurface`, `W2StaticGatePolicy`); a separate red run on the old code was not executed.
- No W2 strategy emits a declared surface; only seeded drafts carry one. The gate is complete for what a draft can declare, but no production proposal path declares capabilities, tools, assets or schemas (H5: configuration-only is not scaffold).
- The baseline arm is dispatched before candidate gating (the controller runs the baseline first); only candidate dispatch is guarded by the gate. Reported Low by the advisory pre-review; retained as an interpretation.
- Composition of two evaluated parents builds the composite from the two values only and does not inherit a parent's declared surface.
- Red-before-green for the review fixes (second round): the new tests were written together with the fixes and were not run against the old code.
- Allow lists come from `W2StaticGatePolicy`; no production composition supplies a non-empty policy yet.
- Reference checks are syntactic (prefix, token, path form); they do not resolve references against a registry.
- The scaffold half of 20.8, 20.6 and 20.10 stays deferred (D-2).
- The W1 byte pin covers the artifacts built by the builder, not every W1 serialization path.
- No qualification run and no PASS claim.
