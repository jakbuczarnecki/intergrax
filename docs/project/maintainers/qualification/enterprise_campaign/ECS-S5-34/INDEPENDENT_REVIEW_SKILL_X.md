# SKILL-X: independent exact-revision review (ECS-S5-34)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-34)

| Item | Value |
| --- | --- |
| Reviewed revision | `889c64e6e51f48f4c2c48d5eea7b5c506b8df691` |
| Reviewer identity | Claude Code session `1242f5a0-6027-4ff8-bbb6-2f1c45dd2a62` (app session `local_fb47f24a-faf8-46fb-87c3-e44cc5e8ece5`), model `claude-sonnet-5-5` |
| Review date | 2026-12-11 |
| Scope | Roadmap section 3.0.4 (EC1-EC11) as claimed by `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md`, checked against the code at the reviewed revision |
| Verdict | **NOT ACCEPTED** |

The verdict concerns the reviewed revision only. It changes no qualification status, acceptance criterion or earlier decision record.

## 1. Limits of independence

- The reviewer did not write the SKILL-X code, tests or evidence in this session and had no memory of doing so.
- The reviewer is an AI session started by another Claude Code session (the campaign orchestrator). It is not a person and not an external organisation. It uses the same model vendor as other agents of this repository and the same git account as the repository owner.
- The reviewer read the earlier audit `AUD-SKILLX` and the record `EVIDENCE_CURRENCY_RECORD.md` before concluding, so it is not blind to prior opinions.
- Not done: GOV-X2 replay, signed-artifact supply chain, broad or directory test runs, concurrency stress, replay of historical SHAs.

## 2. Verdict reasons

D1 below is a reproduced fail-open on the resume path of the canonical consumer entry. It contradicts the parent record's EC5 and EC9 statements (fail closed on same-version catalog substitution; fail closed when executable content cannot be verified) for resumed executions. No test covers it. All targeted tests pass, and D1 exists alongside them.

What would be needed for a new review: D1 fixed with a negative test on the recovery path, and a disposition for D2 and D3.

## 3. Defects at the reviewed revision

| ID | Severity | Location | Defect |
| --- | --- | --- | --- |
| D1 | HIGH | `intergrax/skills/execution_binding.py:650-658` (compare `:669-677`); `:557` | On the recovery-required path, `resolve_bound_skill_pack` returns `recover_bound_skill_pack(...)` immediately. It does not call `resume_skill_execution_bridge` (prompt and policy pin verification) and verifies the stored record without `skill_registry` (no catalog content witness). The non-recovery path does both. Recovery is required exactly when the canonical continuation lifecycle is `RESUMED` (`intergrax/skills/skill_execution_recovery.py`), reached in production through `intergrax/runtime/nexus/tools/tool_selection.py:98-108`. Reproduced (section 5): a changed pinned policy fragment, a substituted same-version package digest and a missing host policy bundle are all accepted when resumed. Limit of impact: the returned pack, and so the tool ids, is the pinned one; tools are not widened. The witness part predates the acceptance baseline `552e37984`; the bridge check was added later (`52f1fa067`) and never reached this path. |
| D2 | MEDIUM | `intergrax/skills/registry/factory.py:42-43`; `intergrax/skills/registry/profile.py:11-24`; `intergrax/skills/host_lifecycle.py:103-110,135-141` | A profile with both `enabled` and `enabled_bundles` drops every bundle-enabled skill from the effective set, while `is_skill_enabled` reports them enabled. So `enable_installed_skill` on a bundle-only profile silently removes all bundle skills (hidden precedence; EC1, EC4). Reproduced (section 5). |
| D3 | MEDIUM | `intergrax/applications/_shared/skill_bridge_wiring.py:46-66`; `intergrax/skills/execution_binding.py:561-572` | Skill prompt instructions are pinned and verified but never reach a prompt: `skill_prompt_metadata` has no caller in `intergrax/`, `applications` or `agents`, and `resume_skill_execution_bridge` discards the loaded prompts. The "Skill influences context" part of the certified flow is not delivered for prompt instructions. |
| D4 | LOW | `intergrax/skills/execution_binding.py:150-151,170-171` | One skill without runtime binding metadata silently downgrades the whole pack to manifest-observation (v1) integrity, with no content witness. Skills registered through `register()` without a binding are in this state. The parent record (`...RECONCILIATION.md:100`) says "Fail-closed when executable content cannot be verified: Yes". |
| D5 | LOW | `intergrax/runtime/nexus/tools/tool_selection.py:99`; `intergrax/skills/execution_binding.py:649,695` | An empty tenant id (`ctx.tenant_id or ""`) skips pinning and resolves from the live registry without any signal (it fails closed only when recovery is required). |
| D6 | LOW | `intergrax/skills/host_lifecycle.py:103-110` | `enable_installed_skill` changes `skill_profile` without `_bind_lock`, unlike disable, remove and upgrade; a concurrent update can be lost. |
| D7 | LOW | `intergrax/skills/host_lifecycle.py:213-227,262-279` | `upgrade_skill` unregisters the installed release before materialising the new one, while registry readers take no lock (a concurrent resolution can see the skill as unknown). Operation-id idempotency is held in memory only and is lost on restart. |
| D8 | LOW (known) | `intergrax/skills/host_lifecycle.py` (whole service) | `SkillHostLifecycleService` and `DynamicSkillAcquisitionService` are constructed only in `testing_support/`; no production host composes the lifecycle. Already recorded as F-D1-08 / EX-D1-06. EC1 is evidenced at library level only. |
| D9 | LOW | `intergrax/skills/host_lifecycle.py:139,145,180,283` | The lifecycle event types are only returned in the transition object; no consumer in `intergrax/` records them. |

### Record defects

| ID | Location | Defect |
| --- | --- | --- |
| R1 | `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:15` | Header disposition still says `READY FOR INDEPENDENT AUDIT`; line 6 says `CLOSED`. |
| R2 | `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:25` | Still rests acceptance on an "external independent review" that has no artefact; `OD-SKILLX-ACCEPT-2026-11-07` replaced that claim and the file does not say so. |
| R3 | `enterprise_campaign/ECS-S5-34/EVIDENCE_CURRENCY_RECORD.md:22` | Says there is no named reviewer and no report in the repository. `iiac_evidence/SKILL-X/audit/AUD-SKILLX/` (report, findings, log at `552e37984`) and `iiac_evidence/CERT-CAMPAIGN-2026-11-07/signing/SIGN-2_SKILLX/` exist. |
| R4 | `SKILL_X_BATCH_D_COMPLETE_QUALIFICATION_EVIDENCE.md:110-111`; `SKILL_X_BATCH_E_INTEGRATED_QUALIFICATION_EVIDENCE.md:75` | The cited logs are under `.tmp/` and are not in the repository. The only retained log is the `AUD-SKILLX` replay. |
| R5 | `docs/project/maintainers/qualification/` | Waves A, B and C have no batch evidence document; only commit references exist. |

## 4. Check of the batch documents and currency

- Batch D and E documents were read. Their gaps recorded by Batch D as `VALIDATION REQUIRED` (EC2, EC5, EC8, EC10) were addressed by Batch E tests, which pass here. Batch D EC9 and Batch E EC11 were closed later by the parent record and `OD-SKILLX-ACCEPT-2026-11-07`.
- The commits `bfb63b49a`, `2d0e9dfb7`, `97a0771fc`, `4a466a568`, `9228f2c9e`, `b413b81f5`, `e00a0aab2`, `552e37984` are ancestors of the reviewed revision.
- Earlier evidence is not current: `git diff --shortstat 552e37984..889c64e6e` over the skill code, skill wiring and skill tests gives 15 files, +1450/-150, including lifecycle disable/remove/upgrade and prompt/policy pins. The statement "skills code unchanged since `e00a0aab`" in the 2026-11-07 records no longer holds.

| Criterion | Result at the reviewed revision |
| --- | --- |
| EC1 lifecycle distinctions | Defects D2, D8, D9 |
| EC2, EC3, EC6, EC7, EC8 | No defect found within the limits of section 1 (code spot checks and the tests below) |
| EC4 determinism, fail closed | D2 |
| EC5 versioning, reconstruction | D1, D4 |
| EC9 supply chain, context boundaries | D1, D3, D4 |
| EC10 tests | Pass; no negative test for D1 |
| EC11 no open blockers | Not met while D1 is open |

## 5. Commands and results

Run in the worktree at the reviewed revision, Windows, Python via `uv`.

Inventory of Batch E section 4:

```powershell
uv run pytest -p no:xdist -q tests/unit/skills/test_skill_host_lifecycle_batch_a.py tests/unit/skills/test_skill_host_lifecycle_bind_failure_paths.py tests/unit/skills/test_skill_x_batch_b_composition_governance.py tests/unit/skills/test_skill_x_batch_c_versioning_provenance_recovery.py tests/unit/skills/test_skill_x_batch_d_trust_boundary_qualification.py tests/unit/skills/test_skill_x_batch_e_integrated_authority_tenant_qualification.py tests/unit/skills/test_architecture_gates.py
```

Result: **118 passed** (exit 0).

Surfaces added or changed after the baseline:

```powershell
uv run pytest -p no:xdist -q tests/unit/skills/test_skill_execution_pin_restart_composition.py tests/unit/skills/test_skill_execution_pinning_durability_guard.py tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py tests/unit/skills/test_version_pinning.py tests/unit/skills/test_p1_10_execution_binding.py tests/unit/skills/registry/test_tool_requirements.py tests/unit/skills/test_skill_resolver.py tests/unit/skills/test_requires_skills.py tests/unit/skills/test_skill_registry_factory.py tests/unit/skills/test_skill_host_marketplace_composition_isolation.py tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py
```

Result: **94 passed** (exit 0).

Reproduction of D1 (scratch script, not committed): register `a.pack` 1.0.0 with binding digest `sha256:trusted` and `policy_fragment_id="frag.a"`; `bind_resolved_skill_pack` with fragment `{"limit": 1}` in a KV pinning store; then change the registry digest and the fragment to `{"limit": 999}` and call `resolve_bound_skill_pack` for the same execution.

| Call | Result |
| --- | --- |
| not resumed, changed digest and fragment | rejected: `registry content digest mismatch with pinned catalog witness` |
| not resumed, changed fragment only | rejected: `policy fragment digest mismatch on resume` |
| `skill_execution_recovery_required=True`, changed digest and fragment | **accepted** |
| `skill_execution_recovery_required=True`, no host policy bundle | **accepted** |

Reproduction of D2 (scratch script): with the `agent` bundle enabled and `billing.usage_tracker` listed in `enabled`, `is_skill_enabled(profile, "agent.roster_introspect")` is `True`, but `enabled_skill_ids_for_profile` returns only `['billing.usage_tracker']`. With `enabled` empty it returns the two `agent` bundle skills.
