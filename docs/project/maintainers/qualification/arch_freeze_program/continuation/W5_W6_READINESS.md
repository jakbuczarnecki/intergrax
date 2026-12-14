# W5 and W6 readiness (AFS-PREP-E2)

**Status: PREPARED.** Nothing here is accepted, pinned or certified; no PASS is claimed without a measurement, and each measurement names its command. Specification: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (AFS-W5-01..12, AFS-W6-01..13).
**Measured at** `1725ee5aa6b26c6cc9599b192b163d16bdd6d131` (`development`, 2026-12-14), tree `df7c00fb01f6cc59215fb2447f6e4ee67f1aee2c`. Rungs G2, R, FCS, M3 are **NOT SET** in [`ARCH_FREEZE_SHA_LADDER.md`](../../ARCH_FREEZE_SHA_LADDER.md) (lines 26-29), so every W5/W6 task whose dependency path reaches AFS-W4-04 starts only after FCS.

**Supersedes (read these only for history, they are Polish pre-pin notes at `d043a21c6`/`e69e1ff58` and contain no measurement):** [`W5_PREP_DOSSIER`](W5_PREP_DOSSIER.md), [`W6_PREP_DOSSIER`](W6_PREP_DOSSIER.md), [`W6_CAMPAIGN_PREP_CHECKLIST`](W6_CAMPAIGN_PREP_CHECKLIST.md), [`W6_REQUAL_PREP_CHECKLIST`](W6_REQUAL_PREP_CHECKLIST.md), [`M3_PREP_CHECKLIST`](M3_PREP_CHECKLIST.md), [`w5/*_PREP.md`](w5/WP12_W5_PT_TICKETS_STATUS.md). Their node maps stay valid; their "state" columns are replaced by the table below.

## 0. Legend and common facts

- **CI** = must run on GitHub (`unit-tests.yml` profile or a workflow); heavy local runs are Operator-mode. **Ind.** = an independent role distinct from planner, implementer, executor and signer (AR-57; C-AUD).
- **State now:** `ready` = can start today without FCS; `gap` = start blocked by a missing input that can be built before G2 (owner in last column); `after FCS` = hard dependency on AFS-W4-04 or later; `after W5` / `after W6-x` = chain.
- Evidence paths are the target locations; a run record always carries SHA, command, exit code (V-RUN). Runs bound to a SHA use `igx_gov ci-run` (it dispatches `unit-tests.yml` and prints the wait to record).
- Common env (all rows): Windows host, `uv`, Python 3.12.11, `gh` logged in. Details in section 6.

## 1. Task table

| Task | Inputs | Exact command(s) | Evidence / output path | Env | Ind. role | State now | Gap, owner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W5-01 PT-Q04 | FCS; [`w5/PT-Q04_PREP`](w5/PT-Q04_PREP.md); `tests/qualification/{roadmap_replay_x,tenant_x,dup_x}` | CI profile `pt_b01` at the FCS SHA (tenant_x, dup_x, roadmap_replay_x R15 node, trace_x); local smoke: `uv run pytest --collect-only -q <dirs>` | gate + per-row disposition table under `arch_freeze_program/continuation/w5/` | CI; local collect only | no | after FCS | DP-59 carrier reclassification text unwritten; owner W5-01 implementer |
| W5-02 PT-PB | FCS; matrix Path-B cells (20 rows); OD-AF-18; X-1 | none (decision record); check `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` rows | per-row flag record next to `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` | docs | no (reserved decision, C-DEC: deciding authority) | after FCS | none known |
| W5-03 PT-D09 | roadmap `plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`; D03/D04 of W2-02; FRZ-DOC rows | edit roadmap, then F10 `--check` (section 5) | revised roadmap + hunk map | docs | reviewed by W5-05 | after FCS | no hunk map exists (section 5); owner W5-03 |
| W5-04 PT-D10 | checklist `qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`; matrix App. B; OD-AF-18 | recount command (section 2) before and after | split checklist; X-1/X-2 note | docs | reviewed by W5-05 | after FCS | split form undecided = ECAP gap G-01 (Operator) |
| W5-05 PT-AUD-DOC | W5-03, W5-04 hunks | none (review) | review report, verdict | docs | **yes** | after W5-03/04 | auditor session not allocated; owner orchestrator |
| W5-06 PT-D11 | W5-05 verdict | `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py` then `... --check` | `qualification/EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` | local (check took >120 s) | no | after W5-05 | `--check` is **STALE rc=1** today (measured); expected, re-render is the task |
| W5-07 PFP-ACTIVATE | FCS; W3G-01/02 guard matrix; [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](../../INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md) | none (docs) | active policy docs; N11 input list | docs | no (C-DEC) | after FCS | `T-B7-PFP-ACTIVATE` ticket unallocated; owner orchestrator |
| W5-08 manifests | G2 SHA; W3G-05 | `uv run python -m scripts.maintenance.check_arch_freeze_manifest_drift generate --root . --out <dir>`; `... check --root .` | `arch_freeze_program/manifests/{layer,contract,ownership,composition}_manifest.json`, `FINAL_SUMMARY.md`, `FINAL_INDEX.json` | local; CI `arch-freeze-manifest-drift.yml` | audit after | after FCS | section 3 |
| W5-09 ECAP | W5-08; [`ECAP_REVISION_DRAFT`](../ECAP_REVISION_DRAFT.md) | recount command (section 2); `scripts/qualification/ecap_section_2c_gate.py` for the executable (arguments not verified here) | revised `ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md`; recount record | local | audit before M3 | after W5-08 | section 2; G-01..G-10 |
| W5-10 VBN | FCS tree; [`ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md`](../../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md) | `uv run pytest tests/qualification/ebh_5 -q`; `uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_vbn_*.py -q` | dossier at FCS SHA | CI (ebh_5 is a whole directory) | acceptance is W7 | after FCS | section 4 |
| W5-11 ENT baseline | W4E-03, W2-05, W3G-08; OD-AF-16a delegation | `scripts/enterprise_audit/run_enterprise_audit.py --mode FULL` (modes as in `audit.sh`) via CI `enterprise` profile or `enterprise-audit.yml` | baseline record with SHA + digest; `iiac_evidence/ENT-AUDIT-X/` | CI | delegate session (OD-AF-06 A) | after W4E | depends on W3G-08 engine and W4E-03 (not verified here); owners those tasks |
| W5-12 decisions | decision register rows OD-AF-06, -16a, -18 | `grep -n "OD-AF-06\|OD-AF-16a\|OD-AF-18" qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | rows 37, 39, 40: all `DECIDED` 2026-11-16 | docs | no | **ready** (no deps) | confirm unchanged at pin; delegation file for 16a exists: `iiac_evidence/ENT-AUDIT-X/operator_decisions/DELEGATION_ENT_OD_ENT_01.md` |
| W6-01 B1W/B2W | FCS; W2-08, W2-09; W5-01 for B2W; `scripts/qualification/campaign_b_w2_manifest.v1.json` | alpha runner exists: `scripts/qualification/run_campaign_b_w2_alpha.py`; omega runs: CI `pt_b01`, `pt_b02` (SHA-bound) | `enterprise_quality_oversight/campaign_b/` (**absent**), run artifacts | CI | no (executor) | after FCS | omega run script/charter template absent; owner W6-01 + W6-10 |
| W6-02 BA | W6-01 run set | none (audit: preregistration, replay 11 cheap B-1 runs, NT-01..16 red-first) | audit report | CI replay | **yes** | after W6-01 | auditor session not allocated; orchestrator |
| W6-03 Q08/Q09 | FCS; W2-12 (DS-4); W2-08 | none (independent re-audit; DIST-SCALE-X without 14400 s soak); `tests/qualification/dist_scale_x` | two verdicts | CI | **yes** | after FCS | TOOL-LIFE-X test directory not identified here; owner W6-03 |
| W6-04 Q05 | W5-01, W5-02 | `scripts/qualification/generate_roadmap_replay_x_matrices.py`; counters in `tests/qualification/roadmap_replay_x/_closure_counters.py`; CI `pt_b01` | counter 0 record; DUP-X verdict | CI | **yes** | after W5 | baseline diagnostics showed counter > 0 (RM499-M17); owner W6-04 |
| W6-05 Q06 | W5-01 | CI `pt_b01` (trace_x); `tests/qualification/state_x` | STATE-X/TRACE-X verdicts | CI (`redis` importorskip in state_x) | **yes** | after W5-01 | none known |
| W6-06 Q07 | W5-01 | `tests/qualification/{tenant_x,mcp_server_x,prod_q}` on CI | TENANT/PROD-Q/MCP verdicts | CI | **yes** | after W5-01 | TEN-REVAL inputs: owner W6-06 |
| W6-07 Q12 | W4-04, W5-01 | CI `enterprise` / `full` profile at FCS SHA; Population E via ENT-AUDIT | suite results | CI | no | after W5-01 | none known |
| W6-08 ENT-AUDIT | W2-12 (DS-3), W3G-08 | `run_enterprise_audit.py` (as W5-11) | sample verdict + run record | CI | **yes** (re-judging) | after W3G-08 | HIST-85 sample frame unwritten; owner W6-08 |
| W6-09 identity probe | W5 complete | docs-only PR under `qualification/`; checks: `held-path-freeze.yml`, `scripts/governance/verify_held_path_freeze.py` | probe record | CI | no | after W5 | `held_path_freeze.v1.json` has `exceptions: 0`, `g2_sha` unset until G2 |
| W6-10 D13 | W6-02 | `scripts/qualification/render_ebh7_p03_artifact_digests.py`; `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` | `campaign_b/{CAMPAIGN_B_CHARTER.md,RUN_MANIFEST.json,RESULTS_B1.md}` | local | no | after W6-02 | directory absent (see W6-01) |
| W6-11 M3 | all of the spec's Depends list (W6-04, W5-01/03/04/06/12, W2-02 D01/D05/D07, W6-02/09/10, W2-03) | `gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3` (inputs `ebh7_test_execution_sha`, `ebh7_evidence_publication_sha`), then `scripts/qualification/attest_ebh7_f10_execution.py` runs inside the workflow | M3 pin record; B6 verdict; ladder row | CI | **yes** (B6) | after all | section 5b |
| W6-12 M3 confirm | W6-11 | none | decision row; ladder M3 | docs | deciding authority | after W6-11 | none |
| W6-13 N3 | W6-03/04/06/08/11 | none (table) | predecessor closure table | docs | **yes** per row | after W6-11 | section 5a |

## 2. ECAP revision and FRZ recount (W5-09)

Source of truth: `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (rows `| FRZ-<FAMILY>-<NN> |`) and ECAP lines `| **FRZ IDs (`. Recounted at `1725ee5aa` with a stdlib script (`python -I`, read only, same method as draft section 8):

| Measure | Value | Specification says | Result |
| --- | ---: | ---: | --- |
| Checklist FRZ rows (unique IDs) | 225 | 225 | equal |
| Families | 26 | 26 | equal |
| ECAP section 3 ID set vs checklist | 225 = 225, 0 missing each side | - | equal |
| Status cells | OPEN 109, PASS 108, other 8 (`PASS - SCOPED` 6, `PASS (EVOL-X SCOPED)` 1, `PASS - COMPENSATING (SCOPED)` 1) | draft: 109 / 108 / 8 | unchanged |

Differences to `ECAP_REVISION_DRAFT.md` (written at `a7f023615`): none in the numbers. The checklist file changed after `a7f023615` (132 insertions, 106 deletions) without changing any count; ECAP itself is unchanged since. What is stale in the draft is context, not counts: (a) known-red register at `a151486a9` is 46 rows by `red_class` (= `status` where set): FIXED 32, PROVEN-ENV 8, OUT 1, FIX-OPEN 4 (KR-09, KR-35, KR-43, KR-46), EXPECTED-RED-UNTIL 1 (KR-08, AFS-W4-02); the `disposition` field (37 FIX, 9 ENV) is the closing route, not openness. Draft gap G-06 ("7 UNKNOWN rows") is outdated; (b) manifest violation counts (draft cites the manifest at `332c5217c`: 92 edges) are now 6 (section 3); (c) companion paths of ECAP section 18 were checked at `a7f023615` only. Open drafting gaps G-01..G-10 stand; G-01 (A/B split form fixes the post-split totals) and G-08 (ECAP edit after PT-D11 stales the F10 matrix, so ECAP edits go before W5-06) are the ones that constrain order. The 225/26 target holds only if the A/B split stays inside rows.

## 3. Manifests (W5-08)

`manifests/README.md` still says the generator is a reference listing and the drift gate is awaiting an Operator decision. **That is outdated:** `scripts/maintenance/check_arch_freeze_manifest_drift.py` exists (commands `generate`, `check`), has a unit test (`tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py`) and a workflow `.github/workflows/arch-freeze-manifest-drift.yml`.

- **Works today:** yes. `generate --root . --out .tmp/session/e2/final` exited 0 and wrote the four `*_manifest.json` plus `FINAL_SUMMARY.md` (output only under `.tmp/`). `check --root .` printed `INACTIVE: G2 is NOT SET and no final manifests are published` (exit 0): the gate is inert until G2 is in the ladder and the finals plus `FINAL_INDEX.json` are committed.
- Reference listing also runs (`python -I gen_manifests.py --root . --out .tmp/session/e2/man`, exit 0, 7794 files parsed, 0 unparsable).
- **G2-tree dependent fields (everything):** `meta.baseline_commit`, `meta.baseline_tree` (the finals use a `provenance` block, ignored by `check`), `input_files_sha256`, and the counts and lists below, because the generator reads `git ls-files` at the checked-out HEAD:
  - layer: `units` (89 -> 91 now), `violations` (92 edges in 37 files at `332c5217c` -> 6 edges, all R4, now), `layer_gate_scan_roots`;
  - contract: `modules` (853 -> 868), `module_status_counts`, `planned_moves` (6);
  - composition: `composition_modules` (224 -> 227), `strict_production_roots` (7), `not_composed` (11, all gates still PENDING per README);
  - ownership: only 2 changed lines (inputs are registers, not the tree); two paths named by registers do not exist (`external_work/*`, `agents/persistence/*sqlite*`).
- **Not tree dependent:** `schema`, rules R1..R4, tier map, claim-exclusion vocabulary, `public_surface_rule`.
- **Gaps before G2:** the README text (owner W5-08), a reviewed public/internal contract split (ECAP G-03), owner names per artefact (Operator), non-composition gates (`scripts/gates/not_composed_closed_world.py` exists; whether it satisfies all 11 marks is unmeasured). Final generation must wait for the G2 SHA; running it now only produces a draft.

## 4. VBN dossier (W5-10)

Dossier: [`ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md`](../../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md), a W2 draft at `332c5217c` (4,371 commits behind this tree; `intergrax/` has 1,002 changed files since). Re-measured read-only with `uv run python` accessor calls:

| Section | Evidence that exists | State |
| --- | --- | --- |
| 2.1 inventory | SSOT `tests/qualification/ebh_5/_vendor_backend_inventory.py`; 69 records now (draft: 69; 48 / 17 / 4 by class, matches) | counts current; certifying run missing |
| 2.2 findings, 2.3 matrix, 2.4 fixed substrate | register modules under `tests/qualification/ebh_5/`; ebh_5 and ebh_6 mechanical tests | counts not re-measured; stale by tree age |
| 2.5 reachability, 2.6 behavioural proof | `_behavioral_proof_registry.py`, `test_ebh_5_behavioral_*`; ENT `test_ent_a_vbn_*` (9 modules) | last run `f7ce9dae` per `ARCH_FREEZE_B2_VBN_CURRENT_HEAD_EVIDENCE.md`: **stale** |
| 2.7 rollup | needs FREEZE_CERTIFICATION_SHA | only after M3 (PT-Q13) |
| SQLite annex | `_sqlite_touchpoint_registry.py`: register 53, discovery 53 (closed world holds) | dossier says **39**: **stale** (+14 touchpoints); the older annex `EBH_5_SQLITE_ANNEX.md` says 38 at `83a376b3` |

FIND-VBN-PARTIAL stays a blocker until independent acceptance (W7, PT-VBN). Gaps closable before G2: none for evidence (needs the G2 tree), but the touchpoint classification of the 14 new SQLite paths can be drafted now (owner W5-10).

## 5. M3 chain and protected files

### 5a. Predecessors and M3 pin (W6-04..13)

State of the 10 N3 predecessors per `RM499_ENTRY_MAP.md` (labels are quoted roadmap wording at `332c5217c`, not current proof): SKILL-X OPEN (no dedicated independent exact-SHA node; wording only); TOOL-LIFE-X OPEN (AUD CONDITIONAL / chain gate STOP; W6-03 re-audit); DIST-SCALE-X OPEN (operator scoped label; W6-03); ROADMAP-REPLAY-X OPEN (diagnostic counters 2 and 1; W6-04); DUP-X EVIDENCED label only (replay W6-04); EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X EVIDENCED labels (published closures; MCP residual and ENT re-judging in W6-06/08); EBH-7 OPEN (W6-11). 0 of 10 is accepted at this SHA. "EDER ready" (W2-03): [`EDER_CLOSURE_RECORD_AFS_W2_03_D.md`](../eder_triage/EDER_CLOSURE_RECORD_AFS_W2_03_D.md) closed no row; the register has 1,073 rows by `lifecycle_state` (CLOSED 78, TRIAGED 493, INGESTED 502), a reviewer other than the implementer is the missing input.

**EBH-7 final pin procedure** (from [`EBH_7_B6_EXTERNAL_AUDIT_HANDOFF.md`](../../EBH_7_B6_EXTERNAL_AUDIT_HANDOFF.md), whose SHAs are historical `dc18e36d9`): choose the pre-pin tip (product tree = G2, W6-09 passed); dispatch `unit-tests.yml` with `profile=ebh7_p3_l3`, `ebh7_test_execution_sha` = that tip and `ebh7_evidence_publication_sha` = the MANIFEST value; the run executes `attest_ebh7_f10_execution.py`; record the run id in `ebh_7_p03_independent_replay/EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`; verify `git merge-base --is-ancestor <TEST_EXECUTION_SHA> HEAD` and that `git diff --name-only` shows only docs/CI/allowlist paths; then set M3 = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA in the ladder (merge commit, not squash). The workflow input defaults to the historical EBH-7 baseline, so a W6 run must override it.
**Independent B6:** a session that is not planner, implementer, executor or signer of W6-01..10 reads the replay record, F10 matrix and blocker register ([`EBH_7_B6_BLOCKER_REGISTER.md`](../../EBH_7_B6_BLOCKER_REGISTER.md)) and records a verdict (C-AUD). No such session exists; allocation owner: orchestrator. **M3 rule** (specification line 1080, AFS-W6-11 Acceptance): "M3 pinned; product tree equals G2; independent B6 PASS; known-red set contains no FIX row and no EXPECTED-RED-UNTIL row." Stage exit (line 981): known-red at M3 only ENV/OUT. FIXED rows (32 at `a151486a9`) satisfy it because their class is FIXED; open by `red_class`: FIX-OPEN KR-09, KR-35, KR-43, KR-46 and EXPECTED-RED-UNTIL KR-08 (AFS-W4-02, line 781). `disposition` (37 FIX / 9 ENV) is not the test.

### 5b. Protected files (W5-03, W5-04)

| File | Path | Guard class | Held path | Hunk count |
| --- | --- | --- | --- | --- |
| Roadmap (DB-A) | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (2,465 lines; 592 lines mention PASS/CERTIF/QUALIFIED/CLOSED) | none matched in `governance/merge_policy/protected_paths.yaml`, so **ordinary** to the merge guard | no (`scripts/governance/held_paths.py`) | **36 not re-measurable** |
| FRZ checklist (DB-B) | `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (225 rows; rows to split: PRD-01/-02/-03/-08, SEC-04/-05/-06 = 7 rows present) | none matched; `policy-registry.yaml` lists it `advisory` ("statuses unchanged by DCP") | no | **20 not re-measurable** |

The 36 / 20 / 88 figures come from `WP12_DAG.md` and `WP12_TICKETS_DRAFT.md` (DB-A: 33 findings + 10 attached; DB-B: 13 + 7); the draft hunks they count are **not in the repository**, and no diff exists before W5 edits them (the 36 hunks in `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md` are the unrelated D07 batch). So 36 and 88 cannot be confirmed; they are plan figures until W5-03/04 produce diffs. The "protected" status is a delivery rule of the specification (changed only by the deciding authority's path, MEP-AF2 section K "Operator-only"), not a guard entry: publication is an ordinary PR whose description records the authority and the W5-05 review; an elevated review is not required by the guard. F10 consistency check meanwhile: matrix `--check` STALE (rc 1).

## 6. Environment on this machine (read only)

- Host: Windows 11, `uv` present, Python 3.12.11, `gh` authenticated, free RAM not measured by a reliable command here (apply the 3 GB rule before starting). Docker is installed but the Operator freeze forbids using it; no service was contacted. No secret was read or printed; connection variables (`DATABASE_URL`, `POSTGRES_DSN`, `REDIS_URL`, `QDRANT_URL`, `KAFKA_BOOTSTRAP_SERVERS`, LLM keys) are all **unset**; `IGX_OPERATOR_HEAVY_TESTS` unset.
- **Python extras** (`importlib.util.find_spec`, two environments, because a worktree `.venv` is built with default groups only):

| Module | Main checkout `.venv` | Fresh worktree `.venv` | Needed by |
| --- | --- | --- | --- |
| duckdb | yes | no | DIST-SCALE-X, storage families |
| redis | yes | no | state_x (importorskip) |
| qdrant_client | yes | no | vector families |
| pyarrow, psycopg, fastmcp, langchain_core, confluent_kafka | **no** | no | PROD-Q, MCP-SERVER-X, adapters, Kafka family |

  CI installs `uv sync --extra dev-ci --frozen`; anything needing the missing five runs in CI only. Collection smoke (no execution) of `tenant_x`, `dup_x`, `roadmap_replay_x`, `trace_x`, `state_x`: **1,903 tests collected, 0 errors, 93 s** in the fresh worktree venv.
- **CI profiles** (`unit-tests.yml` `workflow_dispatch`): `smoke, enterprise, full, diagnostics_full, pt_v03, pt_b01, pt_b02, ebh7_p3_l3, evol_x_p3_l3, sdd_correction`. `igx_gov ci-run` accepts HEAVY = enterprise, full, diagnostics_full, pt_v03, pt_b01, pt_b02 (SHA-bound ones need a 40-hex SHA; at most 2 heavy runs at once). `ebh7_p3_l3` is dispatched with `gh workflow run` as in the handoff. Other workflows: `enterprise-audit.yml`, `enterprise-audit-nightly.yml`, `held-path-freeze.yml`, `arch-freeze-manifest-drift.yml`, `boundary-gates.yml`.
- **Must run in CI:** W5-01, W5-10 (ebh_5), W5-11, W6-01..08 execution, W6-11. **Local is enough:** W5-06, W5-08, W5-09 recount, W5-12, document edits.
- **External services:** none of the families above needs a live Postgres/Redis/Kafka/Qdrant service in the Windows environment; PROD-Q live profile, live IdP and real sandbox providers (E2B, Modal, Daytona) are Path B / `NOT_CLAIMED` and out of scope (OD-AF-18, X-1). Per-family dependency is a file-level grep only; the authoritative check is collection in CI.

## 7. Gaps closable before G2 (worker-checkable), with files touched

"Held" = prefix in `scripts/governance/held_paths.py` (`intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock`). All items below are documentation under `docs/project/maintainers/qualification/` or `tests/`-read-only: **none touches a held path.** `qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` is `operator_reserved` in `protected_paths.yaml`.

| # | Gap (task) | Files it would touch | Held |
| --- | --- | --- | --- |
| 1 | W5-12 reconfirm OD-AF-06, -16a, -18 unchanged | new `arch_freeze_program/continuation/W5_12_DECISION_CHECK.md` only; reads `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (do not edit) | no |
| 2 | W5-08 outdated manifests README | `arch_freeze_program/manifests/README.md` | no |
| 3 | W5-10 classify the 14 SQLite touchpoints added since `332c5217c` (53 vs 39) | new `arch_freeze_program/continuation/W5_10_SQLITE_DELTA.md`; reads `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py` (not edited) | no |
| 4 | W5-09 refresh ECAP draft gap G-06 and manifest counts | `arch_freeze_program/ECAP_REVISION_DRAFT.md` (G-01 needs the Operator) | no |
| 5 | W6-01/10 Campaign B skeleton and charter template | new `enterprise_quality_oversight/campaign_b/CAMPAIGN_B_CHARTER.md` (tracked; no run artifacts) | no |
| 6 | Independent auditor allocation for W5-05, W6-02/04/05/06/08/11 | new `arch_freeze_program/continuation/AUDITOR_ALLOCATION.md` | no |
| 7 | W5-03/04 hunk maps (measure 36/20/88) | new `arch_freeze_program/continuation/W5_HUNK_MAPS.md`; reads `plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` and the FRZ checklist (not edited before FCS) | no |

Not closable before G2: measurements bound to the G2/FCS tree, M3, and the open known-red rows (KR-09, -35, -43, -46 are product fixes; KR-08 waits for AFS-W4-02), which touch held paths and belong to their own tasks.
