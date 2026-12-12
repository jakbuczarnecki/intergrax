# ECS-S5-13-V2 - independent verdict on the ECS-S5-13 residual corrections (PR 1692)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14, instance ECS-S5-13 (EQO-W2-12).

## Subject and independence

- Subject revision: `development` @ `4a143eb83ce74aa23d3f0b3674dd4f71251713e3`. Corrections under review: PR 1692, merge `ab8f14013`.
- Independence: this verdict was produced by an agent session (possibly the same model family as the author) that wrote none of the PR 1692 content. It is not a human acceptance and does not replace the Operator decisions E4 and E5.
- The "earlier verdict bound to 6e0837090" is not a separate file in `ECS-S5-13/`: `6e0837090` is the AFS-W3-22 commit, and the earlier statement on this instance is `ECS-S5-27/CAMPAIGN_B_CLOSURE_RECORD.md` (row ECS-S5-13: PARTLY_MET, "pending PR #1692, unmerged"). That text is superseded by this record.

## Verdict

PASS WITH FINDINGS. The code corrections claimed by #1692 are present at HEAD, fix the cause and are detected by their tests (mutation-checked). E4 and E5 are still open and need the Operator. One residuum (A-07) is only partly covered. No finding below is a FAIL of a claimed correction.

## Per-residuum table

| Residuum | Claim in #1692 | Cause fixed at HEAD? | Test detects defect (mutation) | Verdict |
|---|---|---|---|---|
| F-3 (ECS-S5-14 record) | already delivered as T-IGX-200-A, `7109a4d73` (#1039), `212509be2` (#1196) | Yes. Both commits are ancestors of HEAD. The file named in `RW_TRAIN_STANDING_DELEGATION_RECORD_2.md:59` is the one the ticket changed (tests only). | Test file restored to `7109a4d73^`: 5 failed, 3 passed (`missing package contract authority`, exactly the five tests the ticket names). HEAD file: 8 passed. | MET. The identification of F-3 with T-IGX-200-A rests on the file name; no document names the pair (finding V2-8). |
| A-06 (Q-RC-04) | discovery test; two retention ticks listed with reasons | Yes. `test_rw_rec_08_every_production_enqueue_site_is_classified` compares every production `path::scope` of `TaskRequest(` outside the six adopted files to `NO_CALLER_IDENTITY_SITES` (equality, per call). | Entry of `worker_bootstrap.py` removed: that test fails, the other passes. | MET (limits V2-5). |
| EX-D1-01 | revision build, revision admission and strict serving admission re-verify stored attestation | Yes. One shared `assert_trust_record_attested` serves install, upgrade and re-check; `verify_attestation` is a required parameter without default; `admin_service.py:2118-2126,2154` and `strict_production_serving_launcher.py:401-413`. The cause (material verified only at install) is addressed, not a symptom. | `revision_trust_admission.py` call replaced by `pass`: `sup_01e`, `sup_01g[key_removed]`, `sup_01g[key_replaced]`, `sup_01h` fail (4 failed, 18 passed). `admin_service.py` build-time call replaced by `pass`: `sup_01f` fails. | MET with the recorded limit RES-AB-5 (V2-4). |
| Strict trust file `publisher_keys` | required entry, refused if absent | Yes (`_TrustFile.publisher_keys` has no default; `extra="forbid"`; 32-byte key check; duplicate pairs refused; file re-read per resolution). | `test_gca_strict_serving_trust_admission.py`, `test_reference_package_install.py` pass with the new field. Absent-key refusal not mutated. | MET. An Operator input format change, as the PR states. |
| F-D5-12 | absent and foreign id refused alike | Yes (`_resolve_observation`, one `OnlineEvaluationObservationUnavailableError`, a subclass of both `OnlineEvaluationTenantBoundaryError` and `KeyError`, so existing handlers still catch it). Both stores use `_resolve_observation` (lines 158, 220). | Old two-branch logic restored: `sup_13b[memory]`, `sup_13b[file]` fail. | MET. |
| EX-D1-04 (read side) | verified, no change | Not changed. `test_sup_03a` passes at HEAD. | Not mutated. | MET (verification claim only). |
| C-03 | strict-root refusals covered per root | Table in `EVIDENCE.md` names a test per strict root; the files named pass at HEAD (see tests run). | Not mutated beyond EX-D1-01. | MET. |
| A-05 | delivered earlier | `list_uncertain` / `resolve_uncertain` present; SQLite tests were not re-run here. | not run | NOT RE-VERIFIED here; PostgreSQL contract test never run (V2-6). |
| A-07 | delivered for dispute_sim and legal | Controller wiring present in `queue_active_work.py` / `queue_worker_wiring.py`; `test_queue_worker_active_work_wiring.py` passes at HEAD. `vendor_knowledge` and LKW `sync_runtime.py` compositions were not examined by #1692 and are not here. | not mutated | PARTLY MET (V2-1). |

Added by #1692 and not weakened: no assertion, gate or negative test was removed or loosened in the diff of the five changed test files and the replay-X rows (`_ecs_s5_13_res_prod_delta.py` adds rows; `_prod_delta_disposition.py` gains 16 lines). The PR adds tests and replaces the `foreign`-flag branch with a strictly narrower (same-refusal) one.

## Post-merge changes (#1704, #1706 and others) to the same files

- Product files of #1692 (`agent_distribution/*`, `strict_production_serving_launcher.py`, `strict_serving_package_trust.py`, `online_evaluation_registry.py`) and the five changed test files: unchanged since `ab8f14013` (`git diff ab8f14013 HEAD` is empty for them). Conclusions hold at HEAD, and the mutation runs above were made at HEAD.
- `intergrax/applications/_shared/queue_active_work.py` changed (#1706 line, `b5e584631`): `InFlightExecutionAdapter` and `QueueIntakeClosedError` moved to `intergrax/fastapi_core/execution/adapters/in_flight_adapter.py`; `queue_worker_wiring.py` imports it from there. Behaviour kept (`test_queue_worker_active_work_wiring.py` passes), but `EVIDENCE.md` cites `queue_active_work.py:91-125` (stale, V2-2).
- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` changed after the merge (not for the three files #1692 added rows for). See V2-7.

## E4 and E5: still open, Operator decision needed

Both confirmed open at HEAD by code search: `resolve_security_audit_trail_wiring` has no caller outside tests and qualification inventories; `defense_plugin.py:101` still passes `allow_unscoped=True`. No Operator answer exists in the repository.

### E4 - durable audit backend (rows EX-D6-01 / F-D6-02, D1-R017)

Question for the Operator: for a strict production host, who guarantees a durable, tamper-evident security and lifecycle audit trail: the product (a chosen durable backend with external anchor, wired by default) or the deploying host (a stated duty)?

Facts in code: `resolve_security_audit_trail_wiring` (`security_audit_trail_wiring.py:37`) builds the durable `EvidencePlaneSecurityAuditTrail` plus a multi-region wrapper, but only with an `EvidencePersistencePort` and two regions; nothing calls it. `security_assembly_resolver.py:278` already refuses a profile with `immutable_audit_trail_enabled` and no persistence port or fewer than two regions, so the setting is validated but not consumed. The only trail on the package-trust path is `lab_package_trust_composition()` (`production_agent_capability_runtime.py:184-191`, in-memory `SecurityAuditTrail`, marked "never a strict root"); a non-lab composition gets its `lifecycle_evidence_trail` from the host.

Options and consequences:
1. Product wiring with a chosen backend: a vendor and production-configuration decision (reserved class: new vendor / production configuration), new code to call the resolver from the harness host, new qualification against that backend; closes EX-D6-01 and D1-R017 as code.
2. Stated host duty: a text in the host contract that the host supplies a durable `SecurityAuditSink`; no code, the row closes as "documented duty", with the in-memory trail remaining the only trail the product itself ships. Residual risk: nothing in the product refuses a strict start with a non-durable sink unless a gate is added (possible follow-up, not required by the option).
3. Neither: the rows stay open; a lab-grade trail can sit behind a strict host.

### E5 - tenant-less resource rule (row D6-11)

Question for the Operator: may a resource without a tenant id be accessed by a tenant-scoped request (today yes), or must it be denied unless the resource is explicitly declared global?

Facts in code (this corrects the record): `tenant_scope.py:31-32` returns True whenever the request has a tenant and the resource has none, irrespective of `allow_unscoped`. `allow_unscoped` only decides the case where both are absent (line 27-28). So changing `defense_plugin.py:101` to `allow_unscoped=False`, as the evidence text suggests, would NOT close D6-11. `application_security_wiring.py:188` already uses `allow_unscoped=False` and substitutes `resource_tenant_id or request_tenant_id` (line 192), so the task-intake path treats a tenant-less resource as the caller's own.

Options and consequences:
1. Keep (tenant-less allowed): no change, row closes as accepted risk; any untagged resource is readable by every tenant.
2. Deny unless declared global (K1-C recommendation): change `tenant_scope_is_valid` semantics (new input such as an explicit global marker on the subject), update both callers and the test fixtures; a security-posture change that can break existing flows whose resources carry no tenant id, so a measured inventory of such flows comes first.
3. Deny always (no global resources): simplest code (line 31-32 returns False), largest breakage; only valid if no shared resource exists.

## Acceptance clauses of ECS-S5-13 (spec block ECS-S5-02 .. ECS-S5-14), read literally

| Clause | Result |
|---|---|
| Product change located on an identified revision | MET for F-3, A-06, EX-D1-01, F-D5-12, EX-D1-04, C-03, F-4, B3, B4, F-5, F-1 Part D (`ab8f14013`, HEAD `4a143eb83`). NOT MET for the E4 and E5 rows (no product change; the exact-blocker alternative applies). A-07: MET for two hosts only. |
| A test exercising it passes | MET for every residuum listed above except where noted: PostgreSQL contract test not run (skipped without infrastructure), A-05 not re-run by this verifier. |
| Routed findings carry a disposition | MET: the spec lists none (`-`) for this instance. |
| Or an exact blocker names the missing input | MET for E4 and E5 as to owner and decision, NOT MET as to precision in `EVIDENCE.md` alone: the record gives no options and a wrong remedy for E5 (see above). This file supplies the precise questions. |

## Findings

| ID | Severity | Finding |
|---|---|---|
| V2-1 | Medium | A-07 covers dispute_sim and legal only. `vendor_knowledge/sync_runtime.py` and LKW `workspaces/sync_runtime.py` are "not examined" in `EVIDENCE.md`: neither delivered nor given an exact blocker, so the residuum has no disposition for them. Not verified here either. |
| V2-2 | Low | `EVIDENCE.md` cites `queue_active_work.py:91-125`; after #1706 the adapter lives in `fastapi_core/execution/adapters/in_flight_adapter.py`. Behaviour unchanged, citation stale. |
| V2-3 | Low | `ECS-S5-27/CAMPAIGN_B_CLOSURE_RECORD.md` still lists ECS-S5-13 as "pending PR #1692 (draft, unmerged)" and "not claimed". Stale after the merge; not edited here. |
| V2-4 | Low | RES-AB-5: an installation that stores no attestation material, and an idempotent install replay, are not re-verified. Accepted limit, recorded; a strict deployment holding such installations is not protected by EX-D1-01. Re-verification also depends on the composed admin service having attestation enforcement (always set in `production_agent_capability_runtime.py:379`; a bare `AgentPlatformAdminService` without it skips the check). |
| V2-5 | Low | The A-06 discovery matches only the literal name `TaskRequest` (name or attribute); an alias import or a factory would not be found. The two exempt sites are listed but nothing asserts that they stay identity-free. No alias exists today (searched). |
| V2-6 | Low | PostgreSQL contract tests for the schedule store (A-05) were not run by #1692 or by this verifier. |
| V2-7 | Info | In one combined run, `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` failed 4 tests (`raw_candidates 7588 != accepted current-head 7585`; run twice with the same result) when run together with five other files; the file alone passed (25 passed). Not attributed: not reachable from the #1692 product diff, cause not investigated (possible order or environment dependence; an ignored `build/` directory exists in this worktree after `uv run`). Reported as pre-existing or environmental, not repaired. |
| V2-8 | Low | F-3 is identified with T-IGX-200-A by the shared test file name only; the delegation record, the W2 train verification and the ticket never name each other. Plausible and consistent, not proven by a document. |
| V2-9 | Medium | E5 record accuracy: `EVIDENCE.md` points at `defense_plugin.py:101` as the place of the open rule, but the rule is `tenant_scope.py:31-32`; flipping the flag does not close D6-11. |

## Tests run (offline, Windows, `uv run --extra vector-chroma pytest`, no `-n`)

1. `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py`, `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py`, `tests/unit/applications/test_reference_package_install.py`, `tests/unit/queueing/test_rw_recovery_producer_identity.py`, `tests/unit/runtime/security/test_rw_supply_fail_open_set.py`: 60 passed.
2. `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py`: 8 passed at HEAD; 5 failed, 3 passed with the pre-`7109a4d73` file (file restored with `git checkout`).
3. Mutation runs (each restored with `git checkout -- <file>`, working tree clean afterwards): `revision_trust_admission.py` re-verify call removed (4 failed, 18 passed); `admin_service.py` build-time re-verify removed and `online_evaluation_registry.py` old branches restored (together: `sup_01f`, `sup_13b[memory]`, `sup_13b[file]` failed, 29 passed); `NO_CALLER_IDENTITY_SITES` entry removed (1 failed, 1 passed).
4. `tests/unit/applications/test_queue_worker_active_work_wiring.py`, `test_ac4_phase9_production_composition_e2e.py`, `test_rw_supply_host_strict_security_composition.py`, `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py`, `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`: 77 passed, 4 failed (the V2-7 file); that file alone: 25 passed.

## Not verified

- PostgreSQL stores and contract tests (no qualification infrastructure).
- A-05 behaviour at HEAD (SQLite schedule tests not re-run); `test_ec_e2_scheduler_residuals.py` untouched by this run.
- A-07 for `vendor_knowledge` and LKW `sync_runtime.py` compositions.
- Whether a product host passes `execution_terminal` to the reconciler composition.
- Absent-`publisher_keys` refusal and EX-D1-04 by mutation; the package-wide strict-root refusal files other than those listed in the tests run.
- The cause of V2-7.
- Whether the Operator has answered E4 or E5 outside the repository.
