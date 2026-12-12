# T-IGX-044-F — EQO-A remediation node PT-E05 (T-ENF-5): IIAC validator hardening on the material governance paths

Implementer session: local_f49f5be3-807a-4da8-b1cd-38eed5ae38d3

## Scope

Edits five of the six `MATERIAL_GOVERNANCE_PATHS` of `iiac_activation_gate.py`, edits the docstring of one PT-E04 file that becomes material, edits one existing test and adds one test file. Paths: `scripts/governance/iiac_common.py`, `verify_iiac_audit_manifest.py`, `verify_iiac_role_separation.py`, `iiac_activation_gate.py`, the IIAC certification protocol document; `scripts/governance/iiac_verifier_common.py` (module docstring only); `tests/unit/governance/test_iiac_new_verifiers.py` (only its PT-E04 scope guard, whose three assertions the wiring makes false and which is replaced by an exact-set check); and the new `tests/unit/governance/test_e05_role_separation_identity.py`. Content (details in the plan): a v2 manifest marker with `draft`/`final` state and strict rules for new manifests only; normalised identity comparison and per-role identity provenance with host receipts; an operator countersignature line checked mechanically (digest over the canonical JSON of the manifest without `handoff_record_ref`, fully specified in the plan); operator line kinds (`personal`, `delegate`) with a delegation resolver in the activation gate; wiring of the PT-E04 verifiers through the gate (the artifact verifier in `_companion_errors`, the corpus verifier once in `evaluate_activation` through `_corpus_errors`, skipped when the evaluated repository lacks `scripts/governance/iiac_known_draft_manifests.v1.json` or `docs/project/maintainers/qualification/`, with the exact call given in the plan), a gate check that a v2 manifest that is not final cannot back an activation, and the four PT-E04 files they depend on added to `MATERIAL_GOVERNANCE_PATHS`. The five-SHA strict chain and the binding of all four digests to their file bytes for a v2 final manifest run through the gate only; direct callers of `verify_iiac_audit_manifest.py`, in code and in three procedure documents, do not get them (plan section 2, Operator decision Q-E05-12). Source: EQO-A Campaign A findings A2-038, A2-006 (consumed through PT-E04), WP-7 plan B designs V1, V2, V3; decisions DP-58, DP-68; RW-PLAN v13 Appendix A1 block `PT-E05` and row NT-ROW-010. Baseline of the findings: `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`.

Consequence recorded here: until the single RB-2 re-pin, the activation gate reports `ACT-N11 stale audit after material governance change` for every edited or newly material path (9 lines). This ticket does not suppress that and does not re-pin.

Out of scope: `verify_iiac_policy_activation.py`, the activation record file, every published manifest, the handoff template, `iiac_g0_inventory.py`, every workflow, hook and `igx_gov` command, the ticket validators (PT-E02), the PT-E04 files themselves (read and executed; only the module docstring of `iiac_verifier_common.py` is edited, see Scope; no code line of a PT-E04 file changes), every product path, the IIAC re-pin (RB-2), the PDC-X and EBH-7 pins, GitHub settings and rulesets, and any PASS, closure, FRZ promotion or certification claim.

## Plan digest

Plan digest: 3b5e5d4f776f747a6d509a6cdd11770428bda019dad682ff12840d17c2691de3

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-044-F.md`](plans/PLAN_T-IGX-044-F.md) (amendment 5, drafted at `.tmp/session/arch-freeze/w3-packet-2/044-F/PLAN_T-IGX-044-F_amend5.md`; copied unchanged when the ticket is committed). The digest is computed with `scripts/governance/plan_digest.py` and must be recomputed after any edit of the plan.

## Approved

Approved: operator-delegate @ 2026-11-18T09:48:29+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_STANDING_DELEGATION_RECORD.md@881428fb231f34215a67364aa5788a4f2f986e83
Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

## Test contract

One process at a time under the shared pytest lock, at most 15 minutes (plan section 8):

- `uv run pytest tests/unit/governance/test_e05_role_separation_identity.py tests/unit/governance/test_iiac_negative_guards.py tests/unit/governance/test_iiac_activation_gate.py tests/unit/governance/test_iiac_g0_inventory.py tests/unit/governance/test_iiac_new_verifiers.py -o cache_dir=<scratch dir>`
- `ruff check` and `ruff format --check` over the changed Python files.
- Red-first run of the new test file and of the inverted guard at the pre-change commit: 20 of the 27 measured negative tests are measured in their final form (reds and the two controls as logged by the implementer; NT-E05-06 and NT-E05-19..24 are structural reds, not behavioural); seven tests (NT-E05-11, 12, 14, 17, 18, 25, 26) are rewritten for the amended design; step 0: before any code line is aligned the amended test file and the renamed guard alone are run once at `7fa785485`, and implementation stops if any outcome differs from the plan (plan sections 6a and 8); `NT-E05-28` and control C3 are regression guards, not red-first; `test_canonical_policy_is_in_force_and_verifies` and `test_n12_policy_is_in_force_only_with_valid_activation_evidence` are already red at the train head (ACT-N11 product-path lines for 62 distinct paths, registered expected-red set, KR-08) and this ticket adds 9 ACT-N11 stale-governance lines to them, compared by node id (the 9 added lines are informational); reviewer check `git diff --stat origin/arch-freeze/rw-train...HEAD` lists exactly the paths of the plan's write set.
- Independent audit AUD-ENF-2 at the exact head SHA by the IIAC re-audit session (not the implementer, not the certifier).

## Out of scope

See Scope. No Docker, vendor integration or production configuration.

## Lifecycle state

quality_gate

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

This ticket owns no row of the RW CODE_FIX inventory.

| Audit row | Campaign A finding | Negative test named in the RW plan |
|---|---|---|
| NT-ROW-010 | A2-038 | NT-E05-01 |

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## AF-W3-BATCH-15-19 — amendment-5 qualification (2026-11-28)

**ALREADY_IMPLEMENTED_VERIFIED** against amendment 5; no new implementation delta and therefore no artificial rollback/RED run or step-0 rewrite. Write set: this ticket only. Actual executor: Codex, with the Operator's session-scoped ticket-commit/push exception. Plan digest `3b5e5d4f776f747a6d509a6cdd11770428bda019dad682ff12840d17c2691de3` and approval are unchanged.

| Contract | Current verification |
|---|---|
| V2 schema/state | Unknown schema/state fail closed; draft cannot activate; final requires identity/provenance/countersignature records; legacy compatibility controls pass |
| Identity/provenance | Case/whitespace/role-label bypasses rejected; per-role normalized identities, ancestor host receipts, corpus uniqueness and placeholder rules verified |
| Countersignature | Top-level handoff_record_ref alone removed; compact sorted UTF-8 JSON, ensure_ascii=False, allow_nan=False; duplicate keys/floats/non-object roots refused without traceback; v2-final BOM handling and vector 09ad9fd2fb648cb2f62141215828ea00a62c299db05d20aa9ade2f527a301cc6 pass |
| Delegation | Personal/delegate kinds, resolver, record ancestry/stage and delegate != implementer verified |
| PT-E04 wiring | Artifact verifier is in _companion_errors; corpus runs once via _corpus_errors from evaluate_activation, never inside _companion_errors; exact skip conditions and no v2 allowlist bypass verified |
| Material exact set | The four named PT-E04 paths are present, with the approved inverted exact-set guard passing |
| Strict artifact chain | Five-SHA chain and four digest/file bindings run through activation's artifact verifier; direct manifest callers retain Q-E05-12 behavior |

All **NT-E05-01..28 and C1-C3 pass**. In particular, the seven amended tests (11/12/14/17/18/25/26) have current GREEN evidence; their older RED evidence is not automatically attributed to the amended form.

Exact four PT-E04 material entries verified: `scripts/governance/iiac_verifier_common.py`, `scripts/governance/verify_iiac_manifest_corpus.py`, `scripts/governance/verify_iiac_manifest_artifacts.py`, `scripts/governance/iiac_known_draft_manifests.v1.json`.

| Exact node | Current result |
|---|---|
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_01_sessions_differing_only_in_case_or_whitespace_are_rejected` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_02_one_id_under_two_role_labels_is_rejected` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_03_v2_identical_session_uuid_across_roles` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_04_v2_placeholder_identity_is_rejected` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_05_v2_final_without_identity_provenance` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_06_host_receipt_duplicated_across_stages` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_07_receipt_not_at_an_ancestor_or_without_the_session_id` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_08_v2_auditor_commit_under_governance_scripts` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_09_v2_product_diff_fails_without_the_explicit_opt_out` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_10_missing_countersignature` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_11_countersignature_digest_mismatch` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_12_v2_manifest_listed_in_the_known_draft_allowlist` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_13_unknown_schema_marker_or_state_fails_closed` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_14_draft_used_as_certifying` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_15_final_with_a_non_passing_verdict` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_16_final_with_a_placeholder_string` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_17_final_with_a_missing_sha_object_or_a_strict_chain_violation` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_18_final_with_a_digest_not_bound_to_file_bytes` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_19_delegate_line_without_a_record` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_20_delegation_record_not_an_ancestor_of_head` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_21_delegation_record_naming_another_stage` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_22_personal_form_line_pointing_at_a_delegation_file` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_23_new_record_without_operator_line_kind` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_24_delegate_equal_to_the_implementer` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_25_unlisted_invalid_manifest_makes_the_corpus_check_fail` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_26_changed_known_draft_digest_makes_the_corpus_check_fail` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_27_each_wired_file_is_a_material_governance_path` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_nt_e05_28_companion_errors_alone_runs_no_corpus_check` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_c1_published_manifests_keep_their_verdicts` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_c2_v1_activation_record_still_passes_its_own_companion_calls` | PASSED |
| `tests/unit/governance/test_e05_role_separation_identity.py::test_c3_corpus_check_is_skipped_without_the_allowlist_or_the_qualification_root` | PASSED |

Approved inverted guard: `tests/unit/governance/test_iiac_new_verifiers.py::test_wired_new_files_are_material_and_only_the_gate_names_them` **PASSED**.

Canonical five-file regression, deduplicated: **156 passed, 2 failed, 1 skipped** (159 nodes). Slot 1 at `69815bdcf6382b9a1111125b19cbf9534a95dcda` ended at `1c395a868cdfd16a73d0af11a417b2c2403ed028`: 76 PASSED, 2 FAILED, 1 SKIPPED captured in the verbose log before the 15-minute timeout; process exit -1. Slot 2 started at `1c395a868cdfd16a73d0af11a417b2c2403ed028`, ended at `a10324df78fa0b0749c35c03f3e7f7404560001c`: **80 passed, 2 failed, 77 deselected**, exit 1. Completed GREEN/SKIP nodes were not repeated; only the two failures were replayed to retain their full output. The symlink-escape node `test_act_n14_symlink_escape` remains SKIPPED; its runtime reason was not retained by the interrupted first reporter.

| Exact registered failing node | Exact result / disposition |
|---|---|
| `tests/unit/governance/test_iiac_activation_gate.py::test_canonical_policy_is_in_force_and_verifies` | return 1 vs expected 0; captured IIAC activation failure contains 107 ACT-N11 path lines and no other ACT-N code |
| `tests/unit/governance/test_iiac_negative_guards.py::test_n12_policy_is_in_force_only_with_valid_activation_evidence` | exact assertion `assert 1 == 0` for _run('verify_iiac_policy_activation.py', '--require-in-force'); this helper discards its raw subprocess output. Separate identical CLI diagnostic at b1768eaddb01627f84f09592449e39cec386b717 exits 1 with 106 ACT-N11 lines only; this supports the registered expected-red classification without pretending its stderr was captured inside this node |

The differing ACT-N11 path counts are actual observations at different campaign heads, not the plan's old 62+9 prediction. The direct diagnostic has zero stale-material-governance lines; this batch makes no material or product delta and adds no stale path. The transient execution commit `1c395a868cdfd16a73d0af11a417b2c2403ed028` is not an ancestor of the later shared-checkout HEAD. A scoped `git diff --quiet` of the E05 verifier/test/protocol files against the later HEAD exits 0; only that byte identity is asserted, not global semantic parity.

| Evidence | SHA256 |
|---|---|
| `.tmp/session/codex/af-w3-15-19/e05/pytest.log` | `88f5f35a3271820effdb8d093b98e4e85d89ca6f5974aaa264d411fc15f054b3` |
| `.tmp/session/codex/af-w3-15-19/e05-resume/pytest.log` | `6d2e6de985b52ecbdffcbb1e60d42e62a816b0bc47ddd989665536fd6ec60428` |
| `.tmp/session/codex/af-w3-15-19/gates/iiac-activation.log` | `d14ae3bbd95be3c124484c7b3e37a4acc8101ccf5b4dda5c7c9fad034f839b09` |

Ruff/format/Pyright: not triggered by this batch (no tracked Python edit). Lifecycle **quality_gate** is a qualification handoff, not independent PASS or closure. AUD-ENF-2/PT-Q02 remains a separate independent session; no activation/published manifest edit, RB2, certification or FRZ promotion.

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: IIAC verifiers. Residuals: AUD-ENF-2 audit not evidenced; direct callers of verify_iiac_audit_manifest.py skip strict bindings.
