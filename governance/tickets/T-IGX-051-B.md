# T-IGX-051-B — T-AF2-RW-SUPPLY: supply chain and security (attestation, revocation, trust hook order, digests, fail-open set, strict validator, secrets, evidence sink, retention)

## Scope

Product-path ticket of the RW train (master-plan node `T-AF2-RW-SUPPLY`, lane 4; branch `arch-freeze/rw-train` only; DP-11 single integrated wave). Binding scope: `RW_PLAN.md` v13 Appendix A1 block `T-AF2-RW-SUPPLY (T-IGX-051-B)`, its negative-test rows NT-ROW-075..096 and NT-ROW-159, its regression row and its lane and overlaps. The ticket closes nothing by itself; closure conditions are in plan section 11. Draft of 2026-11-17, **revision 2** after the step-0 dry run (`dry-run/DRY_RUN_T-IGX-051-B.md`, 10 findings, each answered in plan section 17); written against `origin/arch-freeze/rw-train` `05699b633cdb1318c215f6529e449420efc1382c` (the merge of PT-WA); every product path of the write set is identical there and at `origin/development` `2727a2c2364a97492202b931375772a400279a9b`, and unchanged at the train head `881428fb231f34215a67364aa5788a4f2f986e83` (dry run).

Findings addressed, by ID and title only (labels quoted with their source: DS-EXC, the PDC exception and debt registers, the RW-PLAN):

- EX-D1-01 attestation not verified on the composed install/upgrade path (plan part A);
- EX-D1-02 revocation source, trust coordinator and pipeline hook not composed in the production path, both launchers; EX-D1-04 revoked revision without a trusted rollback target keeps serving; PDC-D1-R017 lifecycle evidence sink has no production consumer (part B);
- A-01 trust hook runs after the revision is persisted (part C);
- EX-D6-03 no installed-file digest check for plugins; FRZ-SEC-06 security-defense loader without provenance on a strict or product root, basis C (part D);
- EX-D6-01 and F-D6-02 audit trail without tamper evidence; F-D6-03 listing truncation and stored secret-shaped values (part E);
- fail-open set A-12: F-D3-12 / PDC-D3-R018 quota disables itself on a malformed value, F-D6-09 poisoning default differs by path, F-D6-11 tenant-less resource open to a scoped tenant and identity not normalised, F-D5-12 registry lock lease (class C), F-D8-14 legal hold overwritable and lossy (part F);
- F-D6-10 / PDC-D6-R024 strict-config validator accepts weak or disabled settings; EX-D6-02 and F-D6-04 production host composes no D6 controls (requalify first, class C) (part G);
- F-D6-14 / PDC-D6-R007 static secret-gate evasions; PDC-D6-R010 sandbox gate checks presence, not strength (part H);
- EX-D8-01 no retention composition and no AUDIT_EVIDENCE producer (part I).

Related items named in the RW-PLAN row but owned elsewhere, not edited here: FRZ-PLG-05 and FRZ-EXE-02 (PT-FC1), A4-040 (PT-WB; the scope ruling is open, Q-RW-16 b). This ticket takes no position on A4-040 and does not edit the bind-host default, the `uvicorn.run` block, the compose file, the RUNBOOK or the env example.

Write set (exact lists in the plan, section 5; equal to Appendix A1 and to `rw_plan.v1.json`, checked path by path): **20 firm product paths** (19 files and the glob `intergrax/core/plugins/*`, 9 tracked files at the head), **2 conditional product paths** (`intergrax/core/security_bootstrap.py`, `intergrax/applications/_shared/security_runtime_bridge.py`, conditions in the plan), **11 firm test and script paths** (9 new test files, 2 new scripts), firm total 31, conditional total 2; 19 negative-test ids written in 50 test nodes; **the merge set is 18 ids in 48 nodes: NT-RW-SUP-11 and 12a are held out of the merge set** (kept in the worktree or the draft folder) until Q-SUP-11 or the split ticket gives them a fixer, and **no expected-red test merges inside this ticket**. No docs, no edited existing tests in the base write set. The design keeps direct constructions of the admin service, the pipeline context and `PluginProvenanceAdmission` unchanged ('not composed' states) and enforces only through the production composition, so the existing callers (about 26 and 23 files in the dry run) need no edit. **Proposed additions to A1 (plan section 5b; not in scope until RW-PLAN is amended and the digest is recomputed): 3 firm** (P1-P3: the three constructors of `ProductionAgentPlatformAdminConfig`, `testing_support/canonical_agent_lifecycle_composition.py`, `platform_proofs/.../production_validation.py`, `tests/unit/applications/test_ac4_phase9_production_composition_e2e.py`) **and 8 conditional** (C1-C3b: the poisoning-default and tenant-scope paths; C4-C7: pins of the trail append site and the SQLite schema constant). **Proposed split: T-IGX-051-I** (F-D6-09 and the semantic half of F-D6-11, an Operator decision, paths in plan section 5b). `package_b_strict_production_serving_command.py` is firm in A1 and is not edited by this plan. Open items with owner: NT-RW-SUP-11 and 12a held out (Operator for Q-SUP-05, orchestrator for Q-SUP-11; F-D6-09 and the semantic half of F-D6-11 stay open), EX-D1-02 for the GCA strict path if it composes no admin service (orchestrator), EX-D6-03 composition (orchestrator), secret-gate true positives (Operator); registered classes KR-08 and KR-09 (plan section 7); planned expected-red of existing `tests/qualification/tenant_x` pin nodes if this ticket adds tenant carriers (owner RW-TENANT, registered by the orchestrator). The shared strict serving command is serialized after PT-WB (Part G of PT-WB is conditional and out of scope here). ACT-N11: every product path above breaks the IIAC activation until the single RB-2 re-pin; this ticket does not perform it and must not merge outside the wave.

**Amendment A1 (2026-12-04, session AF-A3; plan section 18).** Takes gap G-05 into the write set so that a STRICT application root requires security-defense provenance (FRZ-SEC-06). The write-set paragraph above describes revision 2; with the amendment: **21 firm product paths** (added `intergrax/applications/_shared/environment_wiring.py`), **14 firm test and script paths** (added, as edited tests, `tests/unit/applications/test_security_plugin_adoption_wiring.py`, `tests/unit/applications/test_tool_skill_bootstrap_evidence.py`, `tests/unit/applications/test_plugin_qualification_authority_wiring.py`), firm total 35, conditional total 2; 20 negative-test ids written in 51 test nodes, merge set 19 ids in 49 nodes (added id NT-SEC-06-1b: its host node is no longer held out, plus one new non-STRICT control node). `rw_plan.v1.json` and Appendix A1 are regenerated in the Amendment A1 publication commit (`Ref: governance/tickets/T-IGX-073-E.md`). The amendment commits are made on candidate branch `af-a3-051b`; push, merge and integration are human.

Contract surfaces: the ticket edits `intergrax/contracts/agent_run.py`; the wave-packet contract check (`.tmp/session/arch-freeze/closed-world/typ_measure.py` and `.tmp/session/arch-freeze/rw-plan/work/typ05/measure_typ05.py`) must report no new `Any`, `object` or reflection metric and no new string-keyed lookup table (OD-AF-11).

Scope hold: no edit of `intergrax/`, `agents/` or `applications/` before the wave of this ticket and the delegate approval below. Commits carry the trailer `Ref: governance/tickets/T-IGX-051-B.md`.

No PASS, closure, FRZ promotion, stage certification or independent verification is claimed anywhere in this ticket or its plan.

## Plan digest

Plan digest: 7c031fca1b3d3127ad493d1f5bfb93cb01d344b13dbaab231972c2ade1a56e02

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-B.md` (drafted at `.tmp/session/arch-freeze/w3-drafts/rw-supply/PLAN_T-IGX-051-B.md`; the plan is copied unchanged into `governance/tickets/plans/` when the ticket is committed). The digest was computed with a copy of `scripts/governance/plan_digest.py` from `origin/development` on the draft; it must be recomputed after any edit of the plan. The digest above was recomputed with `scripts/governance/plan_digest.py` on the plan with Amendment A1; the revision 2 digest was `969407ba56159dc4be23820146609c3d284a49ff6ca1332c8c2229677e2cc562`.

## Approved

Approved: operator @ 2026-12-04T07:47:40+01:00
Approved digest: 7c031fca1b3d3127ad493d1f5bfb93cb01d344b13dbaab231972c2ade1a56e02
Relayed by: orchestrator session local_0d598241 (ARCH-FREEZE native orchestration)

Superseded approval (revision 2, digest 969407ba56159dc4be23820146609c3d284a49ff6ca1332c8c2229677e2cc562; history, not a current approval): operator-delegate @ 2026-11-18T08:24:46+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_STANDING_DELEGATION_RECORD.md@881428fb231f34215a67364aa5788a4f2f986e83 | Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

## Test contract

Nothing was run when this ticket was drafted. One process at a time, one `uv run pytest` per verification step with several paths, under the lock `D:/Projekty/_wt/_locks/pytest.lock` (`mkdir` must succeed, `rmdir` right after, also on failure; only the creator removes it); exact files in plan sections 6 and 7:

- Red-first (S0): the nine new test files (NT-RW-SUP-11 and 12a are written but held out of the merge set until their paths are added or the split is made) and the two new scripts' tests on a detached worktree at the pre-change commit; every R, S and G test fails for a behavioural reason (not an import error alone); the control tests (C) and the three conditional rows (NT-RW-SUP-08, NT-RW-SUP-13, NT-SEC-06-1) are recorded and, if green at the base, re-dispositioned by the RW-PLAN rule; the log is kept for the auditor.
- Amendment A1 (plan section 18.5): NT-SEC-06-1b is run at the test-only commit, where it must fail on its mechanism assertion (any other failure stops the work), and again after the host edit, where it passes; the regression run, `ruff`, the RW-plan build and verifier runs and the ticket gate are listed there.
- After each part: the new test file of the part plus its regression directories; at the end the RW-PLAN regression row (`tests/unit/agent_distribution`, `tests/unit/core/plugins`, `tests/unit/runtime/security`, `tests/qualification/pdc_x/xd`, `scripts/maintenance/check_immutable_security_audit_trail.py`, `scripts/maintenance/check_sandbox_policy_wiring.py`) and the additional files named in plan section 7.
- Gates: the two new scripts and the two existing audit-trail and sandbox-wiring scripts; the contract check above; `uv run ruff check`, `uv run ruff format --check` and `uv run pyright` on the changed Python files; a mechanical lint-and-format commit per touched file before its first behavioural hunk (the dry run found findings in six touched files).
- No broad or diagnostic suite, no Docker, no vendor integration, no real keys, revocation feeds or live backends (C10/C15 freeze); in-process fixtures are labelled as stubs in the PR body. Secrets and key material in tests are generated at run time; nothing echoes a candidate secret.
- The independent audit is a separate session at the exact wave head (node `PT-Q02`).

## Out of scope

- A4-040 and everything in PT-WB Part G (bind-host default, `uvicorn.run` block, compose file, RUNBOOK, env example); `intergrax/applications/_shared/production_lifecycle.py` (PT-WF); the paths and tests listed in plan sections 4 and 5b until an amendment adds them (among them the two lifecycle launcher files, the serving command, `package_trust.py`, `plan_context_invocation.py`, `application_security_wiring.py`, `raw_secret_gate.py`, `multi_region_audit_trail.py`, `worker_bootstrap.py`, `agent_runtime_context.py`, the governed artifact callers, and the existing tests whose pins the change inverts). `environment_wiring.py` was on this list until Amendment A1, which takes in only the G-05 change of plan section 18.3; any other change of that file stays out of scope.
- Real publisher keys, a real revocation feed, a live evidence backend or a real sandbox provider (PROD-Q); the EX-D8-01 responsibility-statement alternative (a documentation artefact); holder-scoped release of legal holds; the revocation-feed subscriber of EX-D1-03.
- The IIAC re-pin (RB-2), the EBH-7 pin, FRZ status promotion, stage closure, GitHub settings and rulesets, validator code, `.github/`, `pyproject.toml`, `uv.lock`, the roadmap, the FRZ checklist, PDC-X and IIAC record directories, Docker or vendor work.

## Lifecycle state

in_progress

## AF-V2 review residual (2026-12-04, MINOR-1 and MINOR-2)

STRICT-with-discovery consumers outside the write set pass no `plugin_provenance` and now stop at `PLUGIN_TRUST_POLICY_MISSING`:

- `tests/unit/applications/test_policy_wiring.py`: the four tests at `:858`, `:895`, `:920` and `:977`; red at base for `EmbeddingProviderConfigurationError`.
- `tests/integration/platform_plugins/test_plugin_engine_cross_flow.py` `:362` and `:426`: error in fixture setup at head, from a fixture and host file state that predate this ticket (base not executed by the review); once the fixture is repaired, the happy path is expected to stop at the same code (static reading).

Owner: the follow-up T-IGX-043-A amendment that composes `plugin_provenance` in the host for FRZ-PLG-05 (orchestrator-tracked). These files are not edited under this ticket.

## Implementer session

Implementer session: local_eaf9ef72-d1c1-44d0-acbc-fac05f02edf7

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-SEC-06 | NT-SEC-06-1, NT-SEC-06-1b |

FIND-AF2 mapping that names this ticket: FIND-AF2-10.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## AF-W3-BATCH-15-19 — consolidated SUPPLY qualification (2026-11-28)

Actual executor: Codex under the Operator's batch-only ticket-commit/push exception. **No product implementation delta**: existing authorized mechanisms were qualified instead of reimplemented. Write set: this checkpoint only. Plan revision-2 digest `969407ba56159dc4be23820146609c3d284a49ff6ca1332c8c2229677e2cc562` and approval remain unchanged. No new authority is inferred from proposed section-5b paths or from the 43-path live inventory.

| Part | Existing implementation and current evidence | Remaining limit |
|---|---|---|
| A | Production install/upgrade attestation controls 01a-d: 4 PASS | In-process generated keys/stubs only; no live publisher integration |
| B | Required trust composition, both launchers, revoked/no-target stop, recovery and lifecycle evidence sink: 12 PASS (02/03/04) | Existing A/B code includes work already delivered under T-IGX-051-N; no position 20-29 work is started here |
| C | Trust hook before persistence/validation/registration/prepare and explicit direct-construction pass-through: 4 PASS | Direct-construction compatibility retained |
| D | Installed-file digest controls 06a-h: 8 PASS; separate Sec-06 policy control: 1 PASS | G-05 host caller still omits required provenance; do not equate helper policy with host enforcement; documented bytecode-cache limit remains |
| E | Tamper evidence, full-chain distinction, listing truncation and value redaction: 7 PASS | No external anchoring/backend claim |
| F | Quota rejection, tenant normalization and foreign-lock protection: 8 PASS; legal holds in Part I below | 11, 12a and 13b remain held out under existing scope conditions |
| G | Weak/disabled strict configuration controls 09a-e: 5 PASS | Host composition control 08/G-09 remains held out; validator existence alone is insufficient |
| H | Script escape/parse/allowlist and sandbox-strength controls: 7 PASS; both new scripts exit 0 | Existing sandbox-policy-wiring maintenance gate exits 1; no CI/runtime strength wiring is invented |
| I | Multi-holder holds/migration, AUDIT_EVIDENCE producer and pure composition gate: 5 PASS | No shipped worker/runtime caller of require_retention_composition; G-11 roots are outside this approved write set |

Current focused merge inventory is **61 passing nodes in nine files** (60 in the eight other files plus Sec-06 separately), not an invented replay of the historical 19-ID/50-node count. Fresh RED was not manufactured for already implemented code.

| NT ID | Current measured arms / disposition |
|---|---|
| NT-RW-SUP-01 | a-d: 4 PASS |
| NT-RW-SUP-02 | a-d: 4 PASS |
| NT-RW-SUP-03 | a-e: 5 PASS |
| NT-RW-SUP-04 | a-c: 3 PASS |
| NT-RW-SUP-05 | a-d: 4 PASS |
| NT-RW-SUP-06 | a-h: 8 PASS |
| NT-SEC-06-1 | 1 PASS; 1b held out (G-05) |
| NT-RW-SUP-07 | a/b/c/e: 4 PASS; 07d NOT_APPLICABLE because NOT_CLAIMED alternative was not chosen |
| NT-RW-SUP-08 | HELD_OUT: host D6 composition/G-09 |
| NT-RW-SUP-09 | a-e: 5 PASS |
| NT-RW-SUP-10 | 6 parametrized/control nodes PASS |
| NT-RW-SUP-11 | HELD_OUT; no poisoning-default fixer authority inferred |
| NT-RW-SUP-12 | b PASS; a HELD_OUT |
| NT-RW-SUP-13 | a PASS; b HELD_OUT |
| NT-RW-SUP-14 | a-c: 3 PASS |
| NT-RW-SUP-15 | a/b: 2 PASS for producer/pure helper; shipped-root enforcement NOT_VERIFIED |
| NT-RW-SUP-16 | a-e: 5 PASS |
| NT-RW-SUP-17 | a-c: 3 PASS |
| NT-RW-SUP-18 | a/b: 2 PASS |

### FRZ-SEC-06 candidate — incomplete, not settled

Canonical owner remains T-IGX-051-B. Exact node: `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py::test_sec_06_1_strict_root_refuses_unattested_defense_plugins`. Current isolated **GREEN exit 0** at `57e8bf769a53c2858b49a48702103c0855625f67`; assertions require `require_provenance=True`, discovery on, provenance None, SecurityConfigurationError with PLUGIN_TRUST_POLICY_MISSING and `loaded == []`; discovery-off/lab controls retain their behavior. Actual test blob `811a35adf21b928ac7bfe69d89e523593a915c00`. Current log `.tmp/session/codex/af-w3-15-19/sec06/pytest.log`, SHA256 `82616ec99b585e80bac9c7b0c571d75e42e429ea57939e04fd7e235db5004125`. The broad regression deselects this exact node to avoid a duplicate GREEN.

Historical prefix `459dfebc712f54eef6d9e025557930f1171c40d8`, policy-API fix `2cd836a0c4a7e9aa7c82223a8b3f77474dd7c7cf`, historical pin `aabd3925c48bce40bfa5357f39e81bdc7858f8cc`, test/pin blobs both `811a35adf21b928ac7bfe69d89e523593a915c00`. Historical RED prefix exit **1** is **STRUCTURAL**: `assert 'require_provenance' in {ep_name_conflict, on_load_failure, plugin_id_conflict, provenance, shipped_id_override}` fails because the field did not exist. It is not evidence of admitting an unattested plugin. Prefix log SHA256 `5a8b4986ad835da87b665fcc5a1087b03987d147182ebab6940a0b8bbd62e23c`. Historical pin node PASSED inside a batch exiting 1, log SHA256 `2686c4dea8f442ce8075b1149a09a48a16877ad4ce5ba9572d2fbbabab170590`. All three historical commits were verified ancestors of the qualification head.

Tracked source: `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.json#FRZ-SEC-06`. Current host chain is `environment_wiring._bootstrap_application_security_providers -> bootstrap_security_providers -> load_security_defense_plugin_report`; the first call passes discovery only, not a required-provenance admission. NT-SEC-06-1b is absent from the merge set. `environment_wiring.py` (G-05) is not an approved SUPPLY fixer path; the existing admission parameter makes the conditional bootstrap edit unnecessary. **Host-enforcement fix SHA: ABSENT; behavioral host RED: NOT_OBTAINED; candidate NOT_READY_FOR_SETTLEMENT.** GA2R inventory/OP-B statuses are unchanged; ChatGPT's later independent settlement is not preempted.

### Current full regression

**1877 passed, 30 failed, 1 deselected**, exit **1**, in 516.56 seconds. Execution SHA `57e8bf769a53c2858b49a48702103c0855625f67`; end SHA `b1768eaddb01627f84f09592449e39cec386b717`. Log `.tmp/session/codex/af-w3-15-19/supply/pytest.log`, SHA256 `963937b39a30fcd454339049f7f1e5284ac2087590bab83bd25b987f0830571a`. Scoped SUPPLY write-set bytes are identical between those two commits (`git diff --quiet`, exit 0). The run includes the live RW inventory, four canonical directories and the additional section-7 files; command inventory is retained in `supply-current-paths.log`.

Every remaining row below is **UNRESOLVED**, with **no controlled pre-batch replay**. The historical-node column compares IDs with the three old baseline logs only; it does not certify matching assertions, environment or current baseline reproduction. Canonical regression carrier is this ticket; XD12's domain-impact-map obligation remains with T-IGX-043-I. FRZ-PLG-05 and FRZ-EXE-02 remain owned by PT-FC1/T-IGX-043-A and are not closed by the passing installed-digest test.

| Exact failing node | Expected / target | Actual / exception | ID in historical baseline log |
|---|---|---|---|
| `tests/qualification/compat_x/test_compat_x_event_evolution_f35_security_audit_trail_site.py::test_f35_production_bypass_count_and_constructor_rule_integrity_are_zero` | no production RuntimeEvent constructor lacking positive evidence | AssertionError: missing positive evidence at intergrax/queueing/providers/document_store/document_store_task_queue.py:_emit_queue_lifecycle_event:283 | no |
| `tests/qualification/pdc_x/d1/test_d1_adversarial_lifecycle.py::test_r004_agent_registry_is_defined_exactly_once` | one canonical AgentRegistry definition | AssertionError: 4 definitions instead of 1; 3 are copied Docker runtime-context trees | no |
| `tests/qualification/pdc_x/d1/test_d1_discovery_owner.py::test_r020_only_the_discovery_owner_scans_setuptools_entry_points` | only canonical discovery-owner scans/definitions | AssertionError: copied Docker runtime-context discovery definitions/scans enter the census | no |
| `tests/qualification/pdc_x/d1/test_d1_discovery_owner.py::test_r020_discovery_primitives_are_defined_only_by_the_owner` | only canonical discovery-owner scans/definitions | AssertionError: copied Docker runtime-context discovery definitions/scans enter the census | no |
| `tests/qualification/pdc_x/d6/test_d6_demo_seed_gate.py::test_d6_r027_seed_and_lab_builder_are_referenced_only_from_lab_proof_paths` | no seed/lab-builder reference outside lab/proof paths | AssertionError: seed/lab references in copied Docker runtime-context trees | no |
| `tests/qualification/pdc_x/d6/test_d6_secrets.py::test_d6_r007_product_source_has_no_raw_secret_findings` | empty raw-secret finding list | AssertionError: critical_action_signing_wiring.py fallback/literal findings in copied Docker runtime-context trees (no value printed) | no |
| `tests/qualification/pdc_x/d8/test_d8_artifact_ref_contract.py::test_durable_ref_carries_producer_scope_lineage_and_retention` | ref.run_id == run-1 | AssertionError: assert ('run_dddddddddddddddddddddddddddddddd' == 'run-1' - run-1 + run_dddddddddddddddddddddddddddddddd) | no |
| `tests/qualification/pdc_x/d8/test_d8_collaborative_work_and_bundle.py::test_business_artifacts_are_read_through_the_same_governed_port` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): work-artifact-1 | no |
| `tests/qualification/pdc_x/d8/test_d8_collaborative_work_and_bundle.py::test_business_artifact_download_uses_the_provider_url_after_authorization` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): work-artifact-1 | no |
| `tests/qualification/pdc_x/d8/test_d8_governed_port.py::test_storage_presigned_url_tool_fails_closed_and_signs_nothing` | authorization refusal; no provider signing | RuntimeError: storage_audit_sink_not_configured | no |
| `tests/qualification/pdc_x/d8/test_d8_retention.py::test_direct_deletion_of_evidence_is_refused_by_the_store[memory]` | ArtifactDeletionRefused; atomic preservation | Failed: DID NOT RAISE <class 'intergrax.runtime.nexus.artifacts.store_base.ArtifactDeletionRefused'> | no |
| `tests/qualification/pdc_x/d8/test_d8_retention.py::test_direct_deletion_of_evidence_is_refused_by_the_store[sqlite]` | ArtifactDeletionRefused; atomic preservation | Failed: DID NOT RAISE <class 'intergrax.runtime.nexus.artifacts.store_base.ArtifactDeletionRefused'> | no |
| `tests/qualification/pdc_x/d8/test_d8_retention.py::test_delete_for_run_is_atomic_when_a_protected_artifact_is_present[memory]` | ArtifactDeletionRefused; atomic preservation | Failed: DID NOT RAISE <class 'intergrax.runtime.nexus.artifacts.store_base.ArtifactDeletionRefused'> | no |
| `tests/qualification/pdc_x/d8/test_d8_retention.py::test_delete_for_run_is_atomic_when_a_protected_artifact_is_present[sqlite]` | ArtifactDeletionRefused; atomic preservation | Failed: DID NOT RAISE <class 'intergrax.runtime.nexus.artifacts.store_base.ArtifactDeletionRefused'> | no |
| `tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py::test_put_appends_a_new_version_instead_of_overwriting[memory]` | list contains art-1 | AssertionError: assert [] == ['art-1'] Right contains one more item: 'art-1' Full diff: + [] - [ - 'art-1', - ] | no |
| `tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py::test_put_appends_a_new_version_instead_of_overwriting[sqlite]` | list contains art-1 | AssertionError: assert [] == ['art-1'] Right contains one more item: 'art-1' Full diff: + [] - [ - 'art-1', - ] | no |
| `tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py::test_artifacts_survive_a_restart` | restart lists keep and other | AssertionError: assert set() == {'other', 'keep'} Extra items in the right set: 'other' 'keep' Full diff: + set() - { - 'keep', - 'other', - } | no |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_large_tool_output_spills_to_an_artifact_reference_and_round_trips` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): spill_402a739c145c43778da9db6e355e0fd6 | no |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_text_and_bytes_inputs_round_trip_identically` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): spill_0e2fdd0bf7e343f7923ba8ef1a2507d2 | no |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_spilled_output_survives_restart` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): spill_c8221eaef89d4f14a8aaf4a5e04a8e36 | no |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_a_reference_with_the_wrong_digest_is_rejected_on_resolve` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): spill_1fed2bba6cb44bd6b283a5d4b4ad14ad | no |
| `tests/qualification/pdc_x/d8/test_xd09_spill_and_context_reference.py::test_context_reference_resolves_after_real_fragment_compaction` | authorized same-run artifact resolve/download/round trip | intergrax.runtime.nexus.artifacts.governed_access.ArtifactAccessDenied: artifact access denied (run_mismatch): spill_9bc3e2a1fe5c4df08a25628ae6b68630 | no |
| `tests/qualification/pdc_x/xd/test_xd_01_agent_model.py::test_xd01_an_unconfigured_provider_fails_closed_instead_of_defaulting` | LLMProviderNotConfiguredError | Failed: DID NOT RAISE <class 'intergrax.llm_adapters.registry.registration_contract.LLMProviderNotConfiguredError'> | no |
| `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check` | every touched product module has a domain check | AssertionError: 1 PDC-touched product modules map to no check, e.g. ['intergrax/fastapi_core/app_factory.py'] assert ['intergrax/fastapi_core/app_factory.py'] == [] Left contains one more item: 'intergrax/fastapi_core/app_factory.py' Full diff: - [] + [ + 'intergrax/fastapi_core/app_factory.py', + ] | yes (not a new baseline proof) |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py::test_phase5_initial_activation_build_ready_commit_serve_nexus` | reach N/N+1 activation/serving assertions | intergrax.applications._shared.roster_agent_contract_authority.StrictAgentContractAuthorityError: missing package contract authority for digest='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' contract_id='search' | yes (not a new baseline proof) |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py::test_phase5_n_plus_one_switch_preserves_n_until_commit` | reach N/N+1 activation/serving assertions | intergrax.applications._shared.roster_agent_contract_authority.StrictAgentContractAuthorityError: missing package contract authority for digest='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' contract_id='search' | yes (not a new baseline proof) |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py::test_phase5_failed_prepare_preserves_active_n` | reach N/N+1 activation/serving assertions | intergrax.applications._shared.roster_agent_contract_authority.StrictAgentContractAuthorityError: missing package contract authority for digest='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' contract_id='search' | yes (not a new baseline proof) |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py::test_phase5_historical_n_resolvable_after_n_plus_one_commit` | reach N/N+1 activation/serving assertions | intergrax.applications._shared.roster_agent_contract_authority.StrictAgentContractAuthorityError: missing package contract authority for digest='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' contract_id='search' | yes (not a new baseline proof) |
| `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py::test_phase5_commit_projection_failure_leaves_serving_on_n` | reach N/N+1 activation/serving assertions | intergrax.applications._shared.roster_agent_contract_authority.StrictAgentContractAuthorityError: missing package contract authority for digest='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' contract_id='search' | yes (not a new baseline proof) |
| `tests/unit/core/plugins/test_platform_plugin_semantics.py::test_duplicate_entry_point_conflict_kind_without_behavior_change` | duplicate entry-point conflict raises Exception | Failed: DID NOT RAISE <class 'Exception'> | yes (not a new baseline proof) |

Copied runtime-context trees under `applications/{governed_contractor_application,lab_application,local_workspace_application}/docker/runtime-context/` contaminate several current source-census assertions. No foreign generated tree was removed or changed. Other assertion/authority/run-scope failures are not automatically declared baseline or expected-red.

| Historical comparison log | SHA256 |
|---|---|
| `.tmp/session/arch-freeze/w3-drafts/rw-supply/impl/s2-base-check-A.log` | `f4555acf030cffc1800895c0dcf8e5d1b3ed06e6eed702d35f3b16fb9e054c4b` |
| `.tmp/session/arch-freeze/w3-drafts/rw-supply/impl/s2-base-check-A2.log` | `ab83021c2e105b23e5a33002edc6ea75ca7b21c985624d3d48426b523070d0bd` |
| `.tmp/session/arch-freeze/w3-drafts/rw-supply/impl/s2-base-check-B.log` | `b2a88bff25c9b810e207882b864da4538657f8d34a19de64ca7d99f71d9959bf` |

### Maintenance and common gates

All gates below executed at `b1768eaddb01627f84f09592449e39cec386b717`; full logs are under `.tmp/session/codex/af-w3-15-19/gates/`.

| Gate/log stem | Exit | SHA256 |
|---|---|---|
| docs | 0 | `1c690cec493a899963152da2476d5ace4d6d1921062e9e52995cc5900c62085c` |
| immutable-audit | 0 | `7fc95fe232e73d6a8a5e0eb6d30ad1ec065ef8d5cfe0af1d7acc0da94d6bce7b` |
| sandbox-wiring | 1 | `3202d87a5c327df7891f60dd69ba7040045ae9007a4376314b5198ad8b3d95f4` |
| sandbox-strength | 0 | `23d405ad26305ebd23bf5c03056adaf80f1238f5e2a0f253730c22aa67adb87b` |
| static-secrets | 0 | `15c0ebe3fa3e02470400346de57b6cb2a49bf3575407d18edad4b6e19a972826` |
| iiac-activation | 1 | `d14ae3bbd95be3c124484c7b3e37a4acc8101ccf5b4dda5c7c9fad034f839b09` |
| phase-check3 | 0 | `e3e58c660737e34518770a005782850ca6de21e55533ebc985e467e75fcca989` |
| pre-g2 | 1 | `36befbf1b893e0236859fefacb7a2c5eb845217947c3c22cbba312dcdf1bb170` |
| traceability | 0 | `9c974b844cda6cc7838ce1213f443405003bb451a32f188184601cf4861439f4` |
| igx-gov-ticket | 0 | `092ceef1602fd00fafd035648a7dfcc8774b34c255764fb7aeeaf75163178715` |

Sandbox wiring blocker: `tool_profile_with_sandbox must not add sandbox.exec when enable_exec_tool is false`. Its product fixer `intergrax/applications/_shared/sandbox_wiring.py` and the existing checker are outside this ticket's write authority; neither is weakened or edited. The sandbox-strength definition gate and static-secret gate pass independently.

Contract metrics/string-dispatch ratchet, Ruff/format/Pyright: **not triggered** (no tracked Python or agent_run.py change). No dependency, vendor, production configuration, hooks or .github change.

Batch ledger: **2191 unique nodes = 2128 PASSED / 62 FAILED / 1 SKIPPED**. There are 2193 recorded attempts because the two interrupted E05 failures were replayed for full output; completed GREEN nodes were not replayed in that resume. Detailed ledger retains each node's actual execution/end SHA, test blob, source-tree identity, result, process exit and log/hash.

Disposition: **in_progress**, not complete. Blocking for full SUPPLY closure: host provenance/D6/retention composition gaps, the sandbox-wiring gate and unresolved canonical regression failures. Existing held-out conditions remain due to their canonical authority, never a waiver; no OP-B obligation is deferred beyond G2. PT-G02 plan remains required independently. `SCOPE=CLOSED` per the execution mandate; `PT-Q02=PENDING`, `G2=OPEN`, `RB2=NOT_PERFORMED`, `FRZ_PROMOTION=NONE`, `OP_B_PENDING=11`; pre-G2 exit 1 reflects those exact eleven outstanding obligations. No independent PASS or certification is claimed.

## AF-W3-FUNCTIONAL-DELIVERY-07 firm-scope landing (2026-11-29)

Session: `AF-W3-FUNCTIONAL-DELIVERY-07`. Plan digest `969407ba56159dc4be23820146609c3d284a49ff6ca1332c8c2229677e2cc562` unchanged. Reuse AF-W3-BATCH-15-19; no product delta this session.

**Firm-scope landing:** SATISFIED within approved A1 write-set. G-05 / G-09 / G-11 held out; FRZ-SEC-06 host chain not settled on helper-only evidence.

**Qualification:** representative SUPPLY firm batch 29/29 PASS @ head.

## Landing record: PR #827 (2026-12-04)

Recorded by ARCH-FREEZE task L-03 (S0.1). The ticket text naming `arch-freeze/rw-train` is read as `development` (decision D-01 of `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`). It changes no scope, plan, plan digest or approval.

| Item | Result |
|---|---|
| Integration | PR #827 (merge `10db2bee615f445aee11408252398ea1a2bd189b`, 2026-12-04T08:45:41+01:00) into `development`; branch merge `2bdda0194` (`af-a3-051b`). |
| Landed | FRZ-SEC-06 OP-B red-first evidence (`RED_AT_PREFIX`) with the host change for gap G-05 (amendment A1, `51e31f587`). |
| Still open | The ticket residuals, including the AF-V2 review residual (MINOR-1, MINOR-2) and the open items of the SUPPLY closure; the independent audit `PT-Q02` is pending. |
| Lifecycle | `in_progress`. No completion, `PT-Q02`, FRZ, G2 or G6 PASS is claimed. |
