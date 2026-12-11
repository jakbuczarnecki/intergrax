# AFS-W3-21 quality-gate ticket closure records

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, item AFS-W3-21 (closure of six quality-gate tickets).

Implementer session: local_cd8f723d-9d17-48a4-8eeb-2c20609a1097

## 0. Method and limits

- Base: `development` at `7e9e036cc` (worktree `agent-a18edc5728006e620`). Every status below was re-derived from the code and tests at this commit, not copied from a ticket's older settlement. Ticket text is quoted only to name the scope and acceptance items.
- Statuses: **MET** (item holds at this commit, evidence cited), **NOT MET** (item does not hold), **RESIDUAL** (item or its evidence is partly open; each residual gets a class, **FIX** = product or test defect needing a code change or **ENV** = environment/tooling condition, or else a stated disposition: audit item, process item, by-design, or Operator decision; every residual names an owning AFS task or decision owner).
- Re-check on the merged head: the results first measured at `7e9e036cc` were re-run at `9741004d7` (merged `development` `0267b582f`), see section 0.2. Where the two differ, the re-check is the current status.
- Tests: targeted files only, one `uv run pytest` process per ticket, no xdist, no broad run. Logs are LOCAL_ONLY under `.tmp/session/w3-21/` (not committed). The worktree venv was created by `uv run` without extras: the `redis` package is absent (see 1.3 and 6.1).
- No independent verification, closure, PASS or FRZ promotion is claimed here. This file is the closure record; the independent review happens through the pull request review (C-AUD).
- Not edited by this item (by order): `governance/tickets/*`, `scripts/`, `.github/`. The known-red register was left out of the first delivery; on review it is now changed here (stacked on PR #1414), rows KR-29..KR-33, see section 8.
- Out-of-band state: PR #1415 (AFS-W3-09, merged as `92884ad0a`; evidence in `AFS_W3_09_FC4_RED_FIRST_EVIDENCE.md`) records red-first evidence for the FC-4 guard only; its restart criterion is open. It is reflected in section 1, not redone.

## 0.1 Verdict summary

| Ticket | Verdict | Open residuals |
|---|---|---|
| T-IGX-043-D | RESIDUAL (implementation MET; two evidence items open) | R-D1 restart red-first (Operator disposition), R-D2 OPEN-ATT-1 (Operator), R-D3 ENV redis x5 |
| T-IGX-043-E | MET for part 1 (capacity gate); part 2 held outside this ticket | E7 mutation check (audit-only) and E8 RW plan landing; neither is a defect |
| T-IGX-043-I | MET (403 passed, 0 failed at `9741004d7`); audit AUD-ENF-3 and the static check are separate obligations | R-I2 audit item, R-I3 re-pin process step, R-I4 I10 static check not re-run (audit item, AFS-W4-01); R-I1 resolved by #1433 |
| T-IGX-044-F | MET (171 passed, 1 skipped, 0 failed); audit AUD-ENF-2 is a separate obligation | R-F1 audit item, R-F3 ENV skip (symlinks), R-F5 F10 ruff not re-run (audit item, AFS-W4-01), R-F6 F11 red-first step 0 not replayed (process, AFS-W4-02) |
| T-IGX-046-D | MET (documentation scope); one adjacent stale-doc residual outside the write set | R-046-1 FIX (separate doc owner) |
| T-IGX-051-I | RESIDUAL (V2 is mandatory and red: 5 ENV-class nodes, register KR-30; V4 final census MET by static read at `7e9e036cc`, step-0 census not replayed; A4-007 not closed by design) | R-051-1 ENV, R-051-2 FIX, R-051-3 FIX |

Also: the "8 Embedding-config failures": 2 Embedding-related nodes reproduce at this commit (both FIX, KR-32); the count 8 comes from the roadmap plan and is reconciled with #1120 in section 7.1: all 8 were fixed by #1120 (6 sourced by node id, 2 inferred) and are green here; the 2 KR-32 reds are additional nodes, not among the 8. One unrelated scaffold test red (KR-33, FIX, a test defect) surfaced in the same run. Every red measured in this record is a row in the known-red register (KR-29..KR-33, class and AFS-W3-22 mapping; KR-31 is now FIXED); 0 unclassified.

## 0.2 Re-check on the merged head

Run at `9741004d7`, which contains `development` `0267b582f`. Targeted files only.

| Item | Measured at `9741004d7` | Against `7e9e036cc` |
|---|---|---|
| 043-D, 13 files (section 1.1) | 180 passed, 5 failed (`redis` missing) | unchanged (KR-29) |
| 043-E, capacity script and regression node | exit 0; 1 passed | unchanged |
| 043-I, selection of section 3.1 | 403 passed, 0 failed | **changed**: the 3 red nodes are green (#1433, KR-31 FIXED) |
| 044-F, five files (section 4.1) | 171 passed, 1 skipped (symlink unavailable on this host), 0 failed, 1207.72 s | unchanged |
| 046-D, docs pair gate | exit 0; the `INTERGRAX_RAG_GRAPH_STORE` lines of R-046-1 are still present | unchanged |
| 051-I V1, V2, V3, ruff | 21 passed; 279 passed, 5 failed (`qdrant-client` missing); exit 0; passed | unchanged (KR-30) |
| 051-I V4 final census (`git grep`) | the call sites cited in S11 are unchanged; no new call line of the census names since `7e9e036cc` | unchanged |
| Embedding-config, five files of Run 3 (section 7.1) | 52 passed | unchanged |
| KR-32 (2 nodes), KR-33 (1 node) | 3 failed | unchanged |

The other candidate files of Run 2 (section 7.1) carried no status and were not re-run.

## 1. T-IGX-043-D: skill execution pin durability and KV durability attestation (EQOA-A4-002)

Ticket lifecycle `quality_gate`; product set landed on `development` (six files). Verdict: **RESIDUAL** (implementation MET; red-first restart criterion, one Operator decision and one environment condition open). Not "fully MET".

### 1.1 Targeted run

`uv run pytest` over 13 files (the four FC-4 files, the six SKILL-X/pin regression files, `test_redis.py`, the me15 marketplace e2e, the PROD-Q HTTP admission file): **180 passed, 5 failed** (185 items), exit 1, 64 s. Log `.tmp/session/w3-21/d.log` (LOCAL_ONLY). The directory-level regression entry `tests/unit/distributed` of the ticket contract was not run as a directory (broad); its two durability files ran inside the four FC-4 files. All five failures: `ModuleNotFoundError: No module named 'redis'` in `test_redis.py`.

### 1.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| D1 | `DistributedKVStore.survives_process_restart` defaults to False | MET | `intergrax/distributed/contracts/kv_store.py:54`; `tests/unit/distributed/contracts/test_kv_durability_attestation.py` in the 180 passed |
| D2 | Sqlite KV declares True | MET | `intergrax/distributed/providers/sqlite_kv_store.py:28`; `test_sqlite_kv_store_durability.py` passed |
| D3 | Redis durable only through typed `KVDurabilityAttestation` (both AOF mechanisms) | MET | `kv_store.py:13` (`KVDurabilityMechanism`), `:21` (`KVDurabilityAttestation`); `redis_kv_store.py:48`; `test_redis_kv_store_durability.py` passed (composition-root tests replace the `redis` module in `sys.modules`) |
| D4 | KV pin store derives `is_durable` from the backing store | MET | `intergrax/skills/execution_pinning_persistence.py:314` calls `kv_store_survives_process_restart` (`kv_store.py:118`) |
| D5 | Document-backed pin store reads the process-restart capability strictly (`is True`) | MET | `execution_pinning_persistence.py:411-414` |
| D6 | Guard accepts only `is_durable is True` in `production_mode` | MET | `intergrax/skills/execution_pinning_durability.py:36`; `test_skill_execution_pinning_durability_guard.py` passed |
| D7 | Attestation procedure documented | MET | `docs/project/architecture/SKILLS.md:404-415`; `check_docs_domain_pairs.py` exit 0 (23 domain pairs, 8 feature pairs) |
| D8 | Static: ruff check on the six product files | MET | `uv run ruff check` on the six files: "All checks passed!" (ruff format and pyright not re-run here) |
| D9 | Regression nodes (25 unchanged, six migrated) green | RESIDUAL (ENV) | SKILL-X files, me15 and PROD-Q admission pass in this run (the seven nodes the ticket listed as red at settlement now pass). Two of the 25 listed nodes (`test_create_redis_key_value_cache_uses_injected_client`, `test_create_redis_integration_bundle_shares_one_client`) cannot show green in this worktree venv (R-D3) |
| D10 | Red-first: guard and new tests red at the pre-change commit, green after | RESIDUAL | PR #1415 (merged, `92884ad0a`): HEAD FC-4 test files replayed against pre-fix product `fe1405db4`; guard refusal tests fail pre-fix for the real reason and pass at `4c9470ddc` (36 passed). That is red-first evidence **for the guard only**. The restart criterion ("restart tests RED before, GREEN after") is **NOT MET as worded** and not demonstrable: the Sqlite cross-process restart test passes pre-fix too. Needs an Operator disposition (change or defer). The Campaign A baseline `258bbf6a` was not replayed. Not redone here |
| D11 | Wave-level checks (EBH-7 F10 probe, COMPAT-X inventory, ROADMAP-REPLAY-X, RB-2 re-pin, live Redis) | RESIDUAL | Not run; out of the ticket's scope by design; no live Redis evidence exists |
| D12 | Who may attest Redis durability (OPEN-ATT-1) | RESIDUAL | Reserved Operator decision; no role named in `SKILLS.md`; stays open |
| D13 | pyright on the six product files | RESIDUAL (FIX) | Ticket records 24 findings at qualification (12 in `bundle.py` `**config_overrides: object` forwarding; 1 protocol return; 11 test doubles). Not re-run here, so no current count is claimed |

### 1.3 Residual classification

| ID | Residual | Class | Owning AFS task |
|---|---|---|---|
| R-D1 | Restart red-first criterion not demonstrable as worded (D10) | FIX (criterion/evidence; no product defect found) | AFS-W3-09 (evidence merged by PR #1415; restart criterion needs an Operator disposition) |
| R-D2 | OPEN-ATT-1 Redis attestation authority | Operator decision (reserved; not FIX/ENV) | AFS-W3-09 |
| R-D3 | `redis` not installed in the `uv run` worktree environment: 5 nodes in `tests/unit/integrations/providers/key_value_cache/test_redis.py` fail with `ModuleNotFoundError` | **ENV** (package is in the `dev` and `dev-ci` extras, `pyproject.toml:289,310`) | register row KR-29 (PENDING-ENV, AFS-W3-22); no code change |
| R-D4 | pyright findings in the six product files and tests | FIX | AFS-W3-17 (RW-TYP) |
| R-D5 | Wave-level evidence (D11) | audit item, not a defect | AFS-W4-01 (PT-Q02), AFS-W4-02 (RB-2) |

Not closed: A4-002 matrix closure and FRZ-PRD-07 promotion remain with the independent audit and PT-Q02.

## 2. T-IGX-043-E: production capacity maintenance gate (gate slice of FC-2)

Ticket lifecycle `quality_gate`. Verdict: **MET** for the ticket's own scope (part 1, the capacity gate). Part 2 (sandbox gate script) was withdrawn from this ticket by its own text and is not an item of this closure.

### 2.1 Targeted run

- `uv run python scripts/maintenance/check_production_capacity_adapters.py`: exit 0, line `OK: production Celery/K8s capacity adapters (refuse a missing boundary; unqualified without a cluster; in-memory never a passed probe)`. Log `.tmp/session/w3-21/e1.log`.
- `uv run pytest tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py::test_audit_ideal_30_4_production_capacity`: **1 passed**.

### 2.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| E1 | Gate refuses capacity wiring without a mutation boundary | MET | `scripts/maintenance/check_production_capacity_adapters.py:52` (`_check_missing_boundary`), run at `:101`; exit 0 |
| E2 | No cluster reports unqualified (`UNQUALIFIED_NO_CLUSTER`) | MET | `:63` (`_check_default_posture_without_cluster`), run at `:102` |
| E3 | `CI_DETERMINISTIC`/in-memory backend never yields a passed probe | MET | `:78` (`_check_ci_deterministic_posture`), run at `:103` |
| E4 | Regression node `test_audit_ideal_30_4_production_capacity` | MET | 1 passed (this run) |
| E5 | Write set limited to the capacity script, no product path or test file | MET (ticket record) | Ticket implementation record; script unchanged since `85d12790f` per the owner settlement (not re-diffed here). `ruff check` on the script: "All checks passed!" |
| E6 | Red-first of the unedited script (E-1) | MET (recorded evidence) | Owner settlement AF-W3-FF-01: unedited blob `d72a4543` exit 1 with `ControlPlaneCompositionError`; replayed by the owner, not by this record |
| E7 | Mutation check (E-3) | RESIDUAL, disposition: audit item (not a defect) | The ticket assigns it to the wave audit; not run. Owner AFS-W4-01 (PT-Q02) |
| E8 | RW plan landing of `PT-FC2-E` | RESIDUAL, disposition: process item (plan landing) | Ticket records `NOT_SYNCHRONIZED` (RW plan and bindings are outside the ticket's write set). Owner AFS-W3-04 (FC-2) / AFS-W4-02 |

No FIX or ENV residual: E7 is an audit item and E8 a process item (plan landing), both owned by other items. The full runner `scripts/gates/check_audit_ideal_gates.py` is outside the ticket contract and was not run.

## 3. T-IGX-043-I: ENT-AUDIT-X engine fixes (CHANGED-SINCE default-deny, FRZ family attribution, FAST disclosure)

Ticket lifecycle `quality_gate`. Verdict: **MET** for implementation and its pinned test contract; the independent audit AUD-ENF-3 and the static check are open residuals with an owner (section 3.4). Parts A-D (the five Campaign A defects) are MET. The product-coverage defect found at `7e9e036cc` (nine unmapped PDC-touched modules) is resolved by AFS-W3-08 (PR #1433, merge `5eb10df00`).

### 3.1 Targeted run

`uv run pytest tests/qualification/ent_audit_x/unit tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py tests/qualification/pdc_x/p6_impact tests/qualification/pdc_x/p8_repair/test_r4_impact_map_classification.py` (the scope listed in the ticket's M-002 completion): **393 passed, 3 failed** (396), exit 1, 145 s. Log `.tmp/session/w3-21/i.log`. The four WD files (`test_wd_changed_since_default_deny.py`, `test_wd_evol_x_tree_mapping.py`, `test_wd_frz_family_attribution.py`, `test_wd_fast_promotion_disclosure.py`) are inside `ent_audit_x/unit` and had no failure. The Tier-1 98-node list is a historical selection, not execution evidence; no 98/98 claim is made.

Re-run of the same selection at `9741004d7`: **403 passed, 0 failed**, exit 0 (log `.tmp/session/w3-21-r/i.log`, LOCAL_ONLY).

### 3.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| I1 | EQOA-A6-007: unmapped changed product path escalates CHANGED-SINCE to FULL, fail-closed map, disclosed | MET | `test_wd_changed_since_default_deny.py`, `test_changed_since_impact_map.py` pass |
| I2 | EQOA-A6-003: evol_x test-support tree mapped | MET | `test_wd_evol_x_tree_mapping.py`, `test_r4_impact_map_classification.py` pass |
| I3 | EQOA-A6-005 and A6-004: explicit FRZ family attribution, certifying run refused when missing, `stage_gate_only` block for six families | MET | `test_wd_frz_family_attribution.py`, `test_frz_coverage_matrix_complete.py`, `test_frz_aud_03_unmapped_neg.py` pass |
| I4 | EQOA-A6-008: promoted FAST status disclosed | MET | `test_wd_fast_promotion_disclosure.py`, `test_non_certifying_fast_modes.py`, `test_fast_floor.py` pass |
| I5 | Manifest, baseline and IIAC validators untouched; no baseline promoted | MET (ticket scope and record) | `test_manifest_digest.py`, `test_baseline_manifest_digest_promotion.py` pass. The manifest has 91 checks after sibling ticket T-IGX-043-M (the ticket text still says 85) |
| I6 | Pinned PDC wave-diff nodes green | MET | 403 passed at `9741004d7`; red at `7e9e036cc` (3.3) |
| I7 | `test_run_qual_wave.py::test_acceptance_tests_not_collected_as_ent_l2` (earlier subprocess-PATH environment residual) | MET | passed in this run |
| I8 | Two legacy 85-check manifest guards | MET (resolved) | Corrected to 91 under T-IGX-043-M; no failure in this run |
| I9 | Tier-2 (47 nodes) and independent audit AUD-ENF-3 | RESIDUAL (audit-only) | Defined by the ticket as exact-wave-SHA work; not run. Owner AFS-W4-01 |
| I10 | Static (ruff/pyright 0) | RESIDUAL, disposition: evidence gap (audit item, not a defect; no FIX/ENV class applies because no failing check was measured) | Recorded in ticket checkpoints only; no claim made here. Closed by running ruff and pyright on the 043-I write set at the exact wave SHA. Owner AFS-W4-01 (PT-Q02), row R-I4 |

### 3.3 The three nodes that were red at `7e9e036cc` (resolved)

All three failed with `AssertionError: 9 PDC-touched product modules map to no check`:

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`

The nine unmapped modules (read with `-vvv` from the XD-12 node):

1. `intergrax/cli/mvp_evolution.py`
2. `intergrax/proof_data/transport/http.py`
3. `intergrax/runtime/decision_flow.py`
4. `intergrax/runtime/decision_flow_host.py`
5. `intergrax/runtime/external_operations/operation_termination.py`
6. `intergrax/runtime/token_optimization/proofs/vllm_prefix_cache_live.py`
7. `intergrax/speech_adapters/providers/elevenlabs_speech.py`
8. `intergrax/utils/egress_http_clients.py`
9. `intergrax/websearch/fetcher/http_fetcher.py`

This is the defect family already fixed before (commit `cde2d5445`, "map 11 later PDC wave-diff modules so XD-12 passes"): modules added to the PDC wave diff after the last mapping. It was a missing mapping entry, not an environment condition. All nine modules are mapped since `5eb10df00` and the three nodes are green.

### 3.4 Residual classification

| ID | Residual | Class | Owning AFS task |
|---|---|---|---|
| R-I1 | Nine unmapped PDC-touched modules; 3 red nodes at `7e9e036cc` (I6) | resolved (was FIX): PR #1433 | AFS-W3-08 done; register row KR-31 FIXED |
| R-I2 | Tier-2 selection and AUD-ENF-3 not run | audit item | AFS-W4-01 |
| R-I3 | The mapping change touches ACT-N11-sensitive paths (IIAC re-pin) | process | AFS-W4-02 (RB-2) |
| R-I4 | I10: ruff and pyright on the 043-I write set not re-run here | audit item (evidence gap, no failing check measured) | AFS-W4-01 (PT-Q02) |

No red node and no unclassified red remains for this ticket; the audit items stay open with their owners.

## 4. T-IGX-044-F: IIAC validator hardening (PT-E05)

Ticket lifecycle `quality_gate`. Verdict: **MET** for implementation and its test contract; the independent audit AUD-ENF-2 is a separate obligation, not a defect. No FIX or ENV residual; open residuals are R-F1, R-F3, R-F5 (F10) and R-F6 (F11), all audit, process or ENV items with an owner (section 4.3).

### 4.1 Targeted run

`uv run pytest tests/unit/governance/test_e05_role_separation_identity.py tests/unit/governance/test_iiac_negative_guards.py tests/unit/governance/test_iiac_activation_gate.py tests/unit/governance/test_iiac_g0_inventory.py tests/unit/governance/test_iiac_new_verifiers.py` (the ticket's five-file command): **171 passed, 1 skipped**, 0 failed, 955.98 s (15:55; a single process, as the ticket's 15-minute bound is exceeded by 55 s, so the run was left to finish rather than killed). Log `.tmp/session/w3-21/f.log`. The skip is `test_iiac_activation_gate.py:448` "symlink creation is unavailable" (Windows host condition, ENV; the ticket recorded the same node as skipped). Notably the two nodes the ticket recorded as registered-red at its settlement (`test_iiac_activation_gate.py::test_canonical_policy_is_in_force_and_verifies`, `test_iiac_negative_guards.py::test_n12_policy_is_in_force_only_with_valid_activation_evidence`; ACT-N11 stale-path lines) did not fail in this run.

### 4.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| F1 | v2 manifest marker with `draft`/`final` state; unknown schema/state fail closed; draft cannot back an activation | MET | `test_e05_role_separation_identity.py` NT-E05-13, -14, -15 in the 171 passed |
| F2 | Normalised identity comparison and per-role identity provenance with host receipts | MET | NT-E05-01..07 passed |
| F3 | Operator countersignature checked mechanically (digest over canonical JSON without `handoff_record_ref`) | MET | NT-E05-10, -11 passed |
| F4 | Operator line kinds (`personal`, `delegate`) with a delegation resolver | MET | NT-E05-19..24 passed |
| F5 | PT-E04 verifiers wired: artifact verifier in `_companion_errors`; corpus verifier once in `evaluate_activation` via `_corpus_errors`; skip conditions | MET | `scripts/governance/iiac_activation_gate.py:405` (`_corpus_errors`), `:451` (`_companion_errors`), `:492` (`evaluate_activation`), corpus call at `:669`; NT-E05-25, -26, -28 and control C3 passed |
| F6 | Four PT-E04 files added to `MATERIAL_GOVERNANCE_PATHS` | MET | `iiac_activation_gate.py:55-69` (10 entries: the six original plus `iiac_verifier_common.py`, `verify_iiac_manifest_corpus.py`, `verify_iiac_manifest_artifacts.py`, `iiac_known_draft_manifests.v1.json`); NT-E05-27 and the inverted guard `test_iiac_new_verifiers.py::test_wired_new_files_are_material_and_only_the_gate_names_them` passed |
| F7 | Five-SHA strict chain and four-digest binding for v2 final manifests, through the gate | MET | NT-E05-17, -18 passed |
| F8 | Published manifests and the v1 activation record keep their verdicts | MET | controls C1, C2 passed |
| F9 | NT-E05-01..28 and C1-C3 all green | MET | 171 passed, 0 failed (five-file run) |
| F10 | ruff / ruff format on changed Python files | RESIDUAL, disposition: evidence gap (audit item, not a defect; no FIX/ENV class applies) | No Python file of this ticket changed in this record; the ticket records no edit since qualification. No claim made. Closed by running ruff and ruff format on the 044-F write set at the exact wave SHA. Owner AFS-W4-01 (PT-Q02), row R-F5 |
| F11 | Red-first (step 0) of the amended test file and guard at the pre-change commit | RESIDUAL (recorded only), disposition: process item (red-first replay at the pre-change commit is not redone; the pre-amendment RED evidence stands as the record). Owner AFS-W4-02 (RB-2), row R-F6 | The ticket's qualification notes that no artificial rollback or RED replay was made; earlier RED evidence belongs to the pre-amendment form. Not redone here |
| F12 | Independent audit AUD-ENF-2 at the exact head SHA | RESIDUAL (audit-only) | Separate session; the closure review of the ticket records it as not evidenced |
| F13 | Direct callers of `verify_iiac_audit_manifest.py` skip the strict bindings (by design, Q-E05-12) | RESIDUAL (by design, documented) | Strict chain and digest binding run through the gate only (scope text); noted in the closure review |

### 4.3 Residual classification

| ID | Residual | Class | Owning AFS task |
|---|---|---|---|
| R-F1 | AUD-ENF-2 independent audit not evidenced | audit item | AFS-W4-01 (PT-Q02) |
| R-F2 | Direct manifest-verifier callers skip strict bindings | by design; documented behaviour, no defect | AFS-W2-06 (IIAC corpus and validator hardening) to decide whether to tighten |
| R-F3 | symlink-escape node skipped on this Windows host | **ENV** (host cannot create symlinks) | AFS-W3-22 (proves the skip on a symlink-capable host; no register row, skipped not red) |
| R-F4 | Past ACT-N11 expected-red set: green here; re-pin remains a process step | process | AFS-W4-02 (RB-2) |
| R-F5 | F10: ruff and ruff format on the 044-F write set not re-run here | audit item (evidence gap, no failing check measured) | AFS-W4-01 (PT-Q02) |
| R-F6 | F11: red-first step 0 of the amended test file not replayed at the pre-change commit | process (pre-amendment RED evidence stands) | AFS-W4-02 (RB-2) |

## 5. T-IGX-046-D: documentation under product-path prefixes (agents roster, Neo4j graph-store usage)

Ticket lifecycle `quality_gate`. Verdict: **MET** (documentation scope; no code or test). The ticket's contract has no pytest component.

### 5.1 Targeted run

`uv run python scripts/docs/check_docs_domain_pairs.py`: exit 0, "OK (23 domain pairs; 8 feature pairs)". No pytest file applies.

### 5.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| P1 (H01) | Five roster rows present: BoundaryDemoAgent, ExternalContractorAdapterAgent, ModelRoutingQualifierAgent, ToolSelectionQualifierAgent, WebSearchQualifierAgent | MET | `agents/README.md:58-62` |
| P2 (H03) | Lifecycle values equal the agent contracts | MET | SignoffProbe development (`README:43`, `agents/signoff_probe/contract.py:22`); OrganizationWorker staging (`README:54`, `organization_worker_agent.py:90`); BoundaryDemo staging (`boundary_demo/contract.py:22`); three qualifiers staging (`*/contract.py:19`); ExternalContractorAdapter production (`external_contractor_adapter/contract.py:25`); Lab mock agents development (`README:63`, `agents/lab/contract.py:35`) |
| P3 (H04) | Label under the roster: lifecycle is a contract state, not a certification | MET | `agents/README.md:65` |
| P4 (H02) | Neo4j usage names the profile binding and `create_default_rag_stack`, no env selector | MET | `intergrax/integrations/providers/graph_store/neo4j/USAGE.md:25-31` (`IntegrationBinding.from_slug("neo4j")`, `create_default_rag_stack`, `GRAPH_STORE`, `RagProfile.graph_rag_enabled`; states `INTERGRAX_RAG_GRAPH_STORE` is not read) |
| P5 | Docs-pair gate | MET | exit 0 |
| P6 | Write set exactly the two documents | MET (ticket record) | Ticket Write set; not re-diffed here |

### 5.3 Residual (outside this ticket's write set)

| ID | Residual | Class | Owning AFS task |
|---|---|---|---|
| R-046-1 | Two other documents still present `INTERGRAX_RAG_GRAPH_STORE` as a live selector (`intergrax/tools/providers/rag/USAGE.md:63`, `docs/project/technical/guides/RAG_OPERATOR_GUIDE.md:121` and `:140` (the Neo4j environment variables line, "Set `INTERGRAX_RAG_GRAPH_STORE=neo4j`")), contradicting the corrected Neo4j USAGE. The ticket lists both as out of scope and its closure review flags them | **FIX** (documentation) | AFS-W2-02 (documentation residual batches) |

ACT-N11 note: both edited documents are product-prefix paths; a future change needs the RB-2 re-pin (AFS-W4-02). 046-D itself is MET; R-046-1 belongs to other documents.

## 6. T-IGX-051-I: A4-007 import allowlist threaded through the product callers

Ticket lifecycle per its text (settled at `a766d2a7`); plan amendment A1 (2026-12-05) added three stale-fixture test fixes. Verdict: **RESIDUAL**: V1, V3 and ruff pass; the mandatory V2 regression is red (five nodes, all tracing to a missing optional extra in this environment, class ENV, row KR-30, not yet proven by a run with the extra installed); the V4 final census (static `git grep` read, no pytest) holds at `7e9e036cc`, the step-0 census was not replayed; A4-007 is explicitly not claimed closed by the ticket.

### 6.1 Targeted runs

- V1: `uv run pytest tests/unit/applications/test_a4007_caller_import_refusal.py tests/unit/applications/test_a4007_import_policy_derivation.py tests/unit/scripts/test_a4007_migration_gate_allowlist.py`: **21 passed**, exit 0 (log `.tmp/session/w3-21/v1.log`). (`-p no:cacheprovider` is invalid in this repo per the owner settlement and was not used.)
- V2: one process over the 25 plan files plus the A1 file `test_historical_projection_isolation_phase4e.py` (26 files; `test_wb_import_allowlist.py`, `test_agent_resolution.py`, `test_migration_wiring.py`, the EBH architecture pins and the two AC3 files included): **279 passed, 5 failed**, exit 1 (log `.tmp/session/w3-21/v2.log`). The five failures: `test_capability_graph_deploy_gate.py::test_strict_product_capability_graph_deploy_gate[dispute_sim|legal|local_workspace|research]` and `test_package_wiring.py::test_strict_product_package_closure_passes`, all `Qdrant integration requires qdrant-client` (`ModuleNotFoundError: qdrant_client`). The owner's earlier V2 at `a766d2a7` showed 16 failed; the current count is 5.
- V3: `uv run python scripts/maintenance/check_application_migrations.py`: exit 0, "application migrations gate: OK".
- V4 (final census only): `git grep -n -E "resolve_agent_type_from_binding|resolve_agent_type\(|load_callable\(|resolve_roster_agent_contract\(|materialize_manifest_contract_authority_lab_compat\(|check_application_migrations\(|load_agent_class\(|load_mcp_server_builder" 7e9e036cc -- intergrax agents applications scripts platform_proofs`, every hit read in context. Result in S11 of 6.2. The step-0 census at the pre-change head (`881428fb2`) was not replayed.
- V5 (partial): `uv run ruff check` on the five product files, `import_policy.py` and the two scripts: "All checks passed!". pyright was not run here; the owner settlement records pyright exit 1 on the write set (pre-existing typing drift), not re-measured.

### 6.2 Scope and acceptance items

| # | Item | Status | Evidence |
|---|---|---|---|
| S1 | Part A: module deriving permitted package sets from registered manifests (no hand-typed list) | MET | `intergrax/applications/_shared/import_policy.py` exists; `test_a4007_import_policy_derivation.py` passed (inside V1: 21 passed) |
| S2 | Part B: agent-import callers pass the Tier-2/factory sets and `fail_closed` in guard postures | MET | `intergrax/applications/_shared/wiring.py:130-131,154-155,249-250,258-259`; `environment_conformance.py:66-70`; `roster_agent_contract_authority.py:18,107-112`; `agent_resolution.py:31-32,79-80,108-109`; `test_a4007_caller_import_refusal.py` passed |
| S3 | Part C: both `check_application_migrations` callers pass the application-package set and `fail_closed` | MET | `scripts/maintenance/check_application_migrations.py:29-30`; `scripts/gates/check_application_production_gates.py:236-237`; `test_a4007_migration_gate_allowlist.py` passed; V3 exit 0 |
| S4 | LAB/non-guard postures stay unrestricted; typed rosters unaffected | MET | V2 import-oracle files (`test_wb_import_allowlist.py`, `test_agent_resolution.py`, `test_migration_wiring.py`, EBH pins) and the two AC3 files are in the 279 passed |
| S5 | Red-first: NT-A7C-01..10 fail by assertion at the base, controls pass | MET (recorded evidence, not replayed here) | Owner settlement AF-W3-FF-02: at base `1941a42c1`, 10 failed, 6 passed, exit 1; log SHA-256 `0CFE463B...AE8298` (LOCAL_ONLY, not available to this session) |
| S6 | V2 regression green | RESIDUAL (ENV) | 5 red nodes, all missing `qdrant-client` (R-051-1) |
| S7 | Ruff | MET | see 6.1 |
| S8 | pyright on the write set | RESIDUAL (FIX) | Not re-run; owner records exit 1 (R-051-2) |
| S9 | Residuals RES-1..RES-5 of the plan (`load_agent_class`, reference-roster compat call, `agent_resolution.py:111`, rehydration context) | RESIDUAL | Preserved by design; the ticket states A4-007 is not claimed closed |
| S10 | Independent wave audit PT-Q02 | RESIDUAL (audit-only) | Not part of the ticket contract |
| S11 | V4 final caller census: no product caller passes less than the policy; X-1 and X-2 the only unthreaded | MET (final census only; step-0 not replayed) | Read at `7e9e036cc`. Threaded: `wiring.py:128,152,256` (policy from ctx/import_policy), `wiring.py:247` (`load_callable` with `factory_modules`, `fail_closed`), `environment_conformance.py:67`, `package_wiring.py:326`, `agent_resolution.py:118` (forwards), `check_application_migrations.py:27-30` and `check_application_production_gates.py:229-237`; `materialize_manifest_contract_authority_lab_compat` derives the policy from the manifest (`roster_agent_contract_authority.py:134-142`). `allow_compatibility_resolver=False` sites with an authority (`agent_certification_wiring.py:131`, `capability_graph_deploy_gate.py:110`, `capability_graph_wiring.py:89`, `health_score_wiring.py:86`) never reach the importing resolver. `environment_diff_wiring.py:108` (C-6) is unthreaded by design (no import; control CTL-A7C-03). X-1 `load_agent_class` (`wiring.py:653`) and X-2 (`agent_certification_wiring.py:52`) are now threaded with the registered prefixes and `fail_closed`, more than the plan required (RES-1 and RES-2 narrowed). Residual: none for the final census; the auditor repeats the step-0 census (R-051-4, AFS-W4-01). |

### 6.3 Residual classification

| ID | Residual | Class | Owning AFS task |
|---|---|---|---|
| R-051-1 | 4 `test_strict_product_capability_graph_deploy_gate` nodes + `test_strict_product_package_closure_passes`: `qdrant-client` extra not installed in the worktree env | **ENV** (`vector-qdrant` extra; register row KR-30, PENDING-ENV) | AFS-W3-22 (proves or reclassifies) |
| R-051-2 | pyright drift on the write set | FIX | AFS-W3-17 (RW-TYP) |
| R-051-3 | RES-1..RES-5 import-site residuals; A4-007 not closed | FIX (product follow-up; not in this ticket) | AFS-W3-12 (trust isolation) |
| R-051-4 | PT-Q02 independent audit | audit item | AFS-W4-01 |

Verified here: V1 (21 passed), V3 (exit 0), ruff, and the V4 final census (S11). Not verified: the V4 step-0 census, pyright (V5) and V6. V2 is mandatory and is red (5 nodes, ENV-class, KR-30); the ticket stays RESIDUAL until R-051-1 is shown green in an environment synced with the `vector-qdrant` extra.

## 7. Embedding-config failures and environment notes

All environment-class failures seen here (redis x5 in 1.1; qdrant-client x5 in 6.1) come from the worktree `uv run` environment lacking the `dev`/`dev-ci`/`vector-qdrant` dependencies. They are ENV, not product defects, but this record did not run them in a fully synced environment, so no green is claimed for those nodes.

### 7.1 Embedding-config failures

AFS-W3-21 counts eight Embedding-config failures. Sources: `agent-env/plans/archive/ARCH_FREEZE_ROADMAP_PLAN.md:255` ("Pre-existing red app tests (EmbeddingProviderConfigurationError, 8 tests)", classify in S0.2); `governance/tickets/T-IGX-051-B.md:70` (the AF-V2 residual names four `tests/unit/applications/test_policy_wiring.py` nodes at `:858/:895/:920/:977`, red at base for `EmbeddingProviderConfigurationError`, and two `tests/integration/platform_plugins/test_plugin_engine_cross_flow.py` nodes at `:362` and `:426`); `agent-env/plans/archive/ARCH_FREEZE_G2_ACCOUNT.md:34` (W-04 "8 embedding-config failures classified", MET by #1120, merge `2081c5444`, ticket T-IGX-229-A). Neither source lists all eight by node id; six are named by the ticket and the other two are inferred below.

**Run 1** (targeted, one process, `7e9e036cc`, log `.tmp/session/w3-21/pw.log`): `tests/unit/applications/test_policy_wiring.py`, `tests/integration/platform_plugins/test_plugin_engine_cross_flow.py`, `tests/qualification/pdc_x/p6_debt/test_p6debt_ollama_single_manifest.py` (the KR-27 proxy file in the `af-r4b/run3` junit), `tests/unit/integrations/test_p2_002_b3_runtime_binding_extension.py`: **45 passed, 0 failed**.

| # | Node | Source | State | Evidence |
|---|---|---|---|---|
| 1 | `test_policy_wiring.py::test_strict_wire_application_environment_allows_valid_policy_plugin` (was `:858`) | T-IGX-051-B:70 | **fixed** | `2081c5444` (#1120, T-IGX-229-A: strict wiring fixtures compose an explicit embedding binding via `lab_embedding_provider_slug()`); green in Run 1 |
| 2 | `..::test_strict_wire_application_environment_fails_on_unqualified_policy_plugin` (`:895`) | same | **fixed** | same |
| 3 | `..::test_strict_wire_application_environment_fails_on_invalid_policy_target` (`:920`) | same | **fixed** | same |
| 4 | `..::test_strict_wire_application_environment_fails_on_broken_policy_plugin_load` (`:977`) | same | **fixed** | same |
| 5 | `test_plugin_engine_cross_flow.py::test_strict_application_plugin_cross_flow_happy_path` (`:362`) | same | **fixed** | `2081c5444` (the ticket records it as a fixture-setup error, not necessarily the embedding error); green in Run 1 |
| 6 | `..::test_strict_application_plugin_cross_flow_rejects_invalid_plugin` (`:426`) | same | **fixed** | same |
| 7, 8 | inferred, not sourced by node id: `test_policy_wiring.py::test_handler_discovery_occurs_once_per_bundle` and `::test_strict_wire_application_environment_discovery_disabled_policy_report_acceptable` | the #1120 diff of `test_policy_wiring.py` also adds the embedding binding in these two tests | **fixed** (inference) | `2081c5444`; green in Run 1 |

**Run 3** (re-run at `ac95e5cd2`, one process, log `.tmp/session/w3-21/r2.log`, exit 0): `test_policy_wiring.py`, `test_plugin_engine_cross_flow.py`, both KR-27 proxy files (`p6_debt/test_p6debt_ollama_single_manifest.py`, `p6_ecapfix/test_p6_ecapfix_register_catalog_slug.py`) and `test_p2_002_b3_runtime_binding_extension.py`: **52 passed, 0 failed**. All eight nodes above are green, so each is classed "fixed" (commit `2081c5444`, #1120) and none needs a register row; nodes 7 and 8 are inferences from the #1120 diff, not sourced by node id.

So of the eight, none of the policy_wiring or cross_flow nodes is red at this commit; the roadmap's S0.2 classification was FIX and #1120 closed it. This reconciles with the W-04 row (MET). The two Embedding-config reds that exist now are different nodes (KR-32, below) and are not among the eight.

**Run 2** (targeted candidate files, one process, log `.tmp/session/w3-21/emb.log`): the VPI `test_embedding_*` files, `tests/unit/rag/embedding/*`, the `test_p2_002_b1/b2/b3` integration files, `config_x/test_config_x_fc3_vendor_slug_defaults.py`, `pdc_x/p6_ecapfix/test_p6_ecapfix_openai_embedding_resolve.py`, `test_platform_configuration_reference.py`, `test_scaffold_application_configuration.py`, plus `test_nt_ent_iso_red_first_probes.py`. Result: **3 failed, 254 passed, 2 skipped**. Two failures are Embedding-config (KR-32); the third is a scaffold test that is not embedding-related (KR-33) and is not one of the eight.

| Node | Cause | Class | Register row |
|---|---|---|---|
| `test_embedding_configuration.py::test_vendor_swap_through_environment` | `ValidationError: unknown embedding provider slug 'ollama'` (the test sets `VPI_EMBEDDING_PROVIDER=ollama`, `test_embedding_configuration.py:41`; node re-run alone, `.tmp/session/w3-21/vs.log`): `platform_proofs/scenarios/verified_product_identification/integrations/embedding/bootstrap.py:9-21` registers only `hf` | **FIX** | KR-32 |
| `test_embedding_configuration.py::test_openai_provider_string_is_configurable` | same error with slug `openai` | **FIX** | KR-32 |
| `tests/unit/scaffold/test_scaffold_application_configuration.py::test_shared_setting_specs_match_settings_base_source` | test defect, not an embedding failure: the test scans the source only from `def _load_platform_env` onward (`test_scaffold_application_configuration.py:120-123`) and misses the `MCP_MOUNT_PATH` load in the helper `_resolve_mcp_mount_path_env` (`settings_loader.py:112`, called at :173), so `MCP_MOUNT_PATH` looks like an extra spec suffix (:126). The product source is correct | **FIX** (test) | KR-33 |

Re-run evidence (single node each, `uv run pytest <node> -q -x`, exit 1 for both): `test_vendor_swap_through_environment` fails with `ValidationError ... Value error, unknown embedding provider slug 'ollama'; slug is not registered in the Integrations catalog` (`embedding_configuration.py:121`); `test_openai_provider_string_is_configurable` fails with the same error for slug `openai`. The ollama node is red on its own `ollama` slug, not on `openai`.

KR-27 (ollama slug, integration catalog registration) has two proxy files, both re-run at `7e9e036cc` and green: `tests/qualification/pdc_x/p6_debt/test_p6debt_ollama_single_manifest.py` (Run 1) and `tests/qualification/pdc_x/p6_ecapfix/test_p6_ecapfix_register_catalog_slug.py` (7 passed, `.tmp/session/w3-21/rc.log`). KR-27 stays FIXED. The `ollama` failure in KR-32 is the VPI scenario bootstrap, a different path that neither proxy file covers; it is tracked in KR-32 and does not reopen KR-27. The four strict deploy-gate nodes that were red on the embedding provider at `dd2723ce2` were fixed by `29b399884` (PR 907, `PT_Q02_REAUDIT_RESULT_2026-12-05.md:39`) and now fail only for the missing `qdrant-client` extra (ENV, KR-30).

`test_p2_002_b3_runtime_binding_extension.py` collects and passes here (Run 1; it was also in Run 2). No `pyarrow` collection error was reproduced for it, so no new ENV row and no KR-01 file-list change is needed; KR-01 keeps covering the VPI modules that import `pyarrow`. Nothing in these runs is unclassified.

## 8. Known-red register rows added

KR-29..KR-33 were measured in the worktree at `7e9e036cc` (not at the register's `classified_at_sha` `4c9470ddc`); their `evidence_delta` states that SHA and the re-run at `9741004d7`.

This record adds KR-29..KR-33 to `known_red_register.v1.json` and `KNOWN_RED_REGISTER.md` (schema of PR #1414, which this branch is stacked on; `tests/unit/docs/test_known_red_classification.py` passes, row count in its first test updated 28 to 33). All non-closed rows map to AFS-W3-22 (AFS-W2-05 acceptance, spec line 246).

| Row | Red class | Nodes | Cause | Task |
|---|---|---|---|---|
| KR-29 | PENDING-ENV | 5 (`key_value_cache/test_redis.py`) | `redis` not installed (T-IGX-043-D, section 1) | AFS-W3-22 |
| KR-30 | PENDING-ENV | 5 (4 deploy-gate + `test_strict_product_package_closure_passes`) | `qdrant-client` not installed (T-IGX-051-I, section 6) | AFS-W3-22 |
| KR-31 | FIXED | 3 | 9 PDC-touched modules were unmapped (T-IGX-043-I, section 3.3) | AFS-W3-08, done (PR #1433) |
| KR-32 | FIX-OPEN | 2 | VPI bootstrap registers only `hf`: `ollama` and `openai` slugs unknown (section 7.1) | AFS-W3-22 |
| KR-33 | FIX-OPEN | 1 | test defect: the source scan misses the `_resolve_mcp_mount_path_env` helper (section 7.1; not an embedding failure) | AFS-W3-22 |

PENDING-ENV, not PROVEN-ENV: no run with the missing package installed was made here. No row for the 044-F symlink skip (a skip, not a red). The 051-I FIX residuals R-051-2 (pyright) and R-051-3 (RES-1..RES-5) and the 043-D FIX residual R-D4 are not failing tests; the owning AFS tasks named above track them.
