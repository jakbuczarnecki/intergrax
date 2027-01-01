# ECS-X-JOINTPLAN: what the one `full` + `enterprise` CI set covers (OPD-146)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
Read at `6580e658a9d35bc36ed73186837ac48d21b9bb2d`, by reading only: nothing was dispatched and no test was run.
Paths: `WF` = `.github/workflows/unit-tests.yml`; `GATE` = `scripts/ci/run_regression_gate_ci.py`; `Q` = `docs/project/maintainers/qualification`; `EC` = `Q/enterprise_campaign`.

**Headline: `full` + `enterprise` do not run `tests/qualification/**` (except as imported by unit tests) or `applications/**/tests`.** Most of the joint qualification and publication evidence has to come from targeted runs.

## 1. What the two profiles start

Dispatch: `igx_gov ci-run` runs `gh workflow run unit-tests.yml --ref <ref> -f profile=<p>`; for `enterprise`/`full` the remote head of `--ref` must equal `--sha` (`scripts/governance/igx_gov/ci_run.py:89-90,129-132`). At most 2 heavy runs at once (`:37,104`). `ec-integration` is a valid ref. The SHA-bound profiles (`diagnostics_full`, `pt_*`) run only from `development` (`:87-88`) and are outside OPD-146.

### 1.1 `enterprise`: one job

| Job | Content | OS / limit | Environment |
|---|---|---|---|
| `ci-enterprise` (WF:340) | smoke: environment conformance, `ci_smoke` pytest, getattr smoke, agents tier-3 imports; plus four governance scripts and the full getattr scan (GATE:149-176) | ubuntu-24.04 / 15 min | `--extra dev-ci` only |

Smoke selectors: `tests/unit/contracts/`, `tests/contract/core/plugins/`, the list `CI_SMOKE_FILES`, minus three excluded files and `no_ci` (`tests/unit/conftest.py:12-77`, `scripts/ci/run_ci_smoke_pytest.py`).

### 1.2 `full`

| Job (WF line) | Content | OS / limit | Environment |
|---|---|---|---|
| `platform-plugin-windows-e2e` (363) | 2 files: PLUGIN-8 e2e, plugin contract | windows / 10 | dev-ci |
| `gate-tests-shard` (394), 9 shards | `tests/unit`, `-m "gate and not no_ci"`, `-n auto` (488-493). Shards: runtime, 4 `runtime-qual-*`, governance-quality, applications, integrations, rest (405-443). Shard `rest` adds the HARDEN files, some under `tests/integration` (495-527) | ubuntu / 15 | PostgreSQL 16.6 on 5434 (448-461); extras dev-unit-cert, postgresql, vector-chroma, llm-ollama, langchain-ollama, parsing-web, group vpi (476-483) |
| `gate-tests` (529) | aggregate of the shards | / 5 | |
| `gate-governance-tier` (543) | boundary and registry scripts, no pytest (569-596) | ubuntu / 12 | dev-ci, dev-unit-cert, postgresql |
| `gate-governance-wiring` (598) | harness wiring scripts, `intergrax doctor --ci` | ubuntu / 12 | dev-ci |
| `gate-closeout` (637) | phase V / W closeout scripts, exports. **Skipped if any of the three gates above fails** | ubuntu / 12 | dev-ci |
| `diag-final-external-proof` (687) | external OTLP proof, skip = failure | ubuntu / 20 | dev-ci |
| `durable-diagnostics-external-proof` (726) | HARDEN-1C/2C/4F, skip = failure | ubuntu / 10 | MongoDB 7.0 container |

No Redis, no RabbitMQ, no Ollama server in any job. `no_ci` is dropped (`tests/conftest.py:153-171`).

**Not run on a dispatch from `ec-integration`:** `ci-smoke`, `adas-tests` (WF:1724-1736), `governance-changes`, `governance-fast`, `evol-x-b4-preflight`, `governance-policy-pin` (PR/push only), every other dispatch profile, and all other workflow files.

**Unit files without a `gate` mark are not collected by `full`.** Rough file count: 1820 of about 4006 files under `tests/unit` contain `mark.gate`.

### 1.3 Automatic on a pull request to `development`

`unit-tests.yml`: `ci-smoke`, `adas-tests`, `governance-policy-pin`, and `governance-fast` if `scripts/governance|scripts/hooks|tests/unit/governance` changed (all of `tests/unit/governance`, no marker filter). Also `boundary-gates`, `held-path-freeze`, `enterprise-debt-register`, `arch-freeze-manifest-drift`, `enterprise-audit` job `ent-audit-pr-gate` (2 files; `ent-audit-fast` only for base `main`, `enterprise-audit.yml:35,96`), and by path `llm-adapters-guard`, `rag-guard`, `file-exchange`. None of these runs on the dispatch.

## 2. Need against coverage

### 2.1 Joint manifest R01-R20 (`EC/ECS-S6-01/joint_qualification_manifest.json`; trace R20, `Q/ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:29`)

| Need | Tests | CI cover | Cheapest way if not covered |
|---|---|---|---|
| R01-R03, R05-R08, R10-R13, R15-R19 | files under `tests/qualification/` named per row in the manifest | **NOT COVERED** | manifest run, below |
| R04 | `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py` (no gate mark) | **NOT COVERED** | same |
| R09 | 3 files | only `test_prod_q_r1_r7_q_r3_ac3_...` (`full`, shard applications) | same |
| R14 | `EC/ECS-S3-15/derive_disposition.py --check` | **NOT COVERED** | same |
| R20 | consolidated record plus independent confirmation (specification line 1049 ff.) | **NOT COVERED** | `EC/ECS-S6-01/run_joint_qualification.py`, then `check_joint_qualification.py`, then V-AUD |

The manifest run is about 24 test files and one script; the recorded row times sum to about 6.5 min (`EC/ECS-S6-01/JOINT_QUALIFICATION_RECORD.md`). The runner sets `IGX_OPERATOR_HEAVY_TESTS=1` itself (`run_joint_qualification.py:32`), see Q1.

### 2.2 OPD-131 and OPD-132 (`EC/OPERATOR_DECISIONS_2026-12-26.md:84-85`)

Both say "through CI (`igx_gov ci-run`)". `ci-run` reaches only `unit-tests.yml`, and neither consented profile runs these sets.

| Need | Set | CI cover | Cheapest way |
|---|---|---|---|
| Joint R20 | section 2.1 | **NOT COVERED** | targeted local run |
| ENT-AUDIT, one run | `tests/qualification/ent_audit_x` (155 test files) | **NOT COVERED** | named job `enterprise-audit-nightly.yml`, mode FULL, dispatched on the ref (`:33` runs the whole directory plus the audit script). Semantic checks skip without `ENT_AUDIT_X_SEMANTIC=1`. `enterprise-audit.yml` dispatch omits `acceptance/` (`:49`). See Q1 |
| prod_q, one run | `tests/qualification/prod_q` (46 files) | **NOT COVERED** | one local run of that directory; no CI job exists |
| Broad LKW | `applications/local_workspace_application/tests` (220 files) | **NOT COVERED** | local, in batches by subdirectory; no CI job. Live files in `tests/e2e/*_live.py` need Ollama |
| DUP-X matrix | `tests/qualification/dup_x` (7 files) | **NOT COVERED** (`pt_b01` has it, WF:1440, but development only) | local, that directory. See Q2 |

### 2.3 ECS-S1-16, R19 elements (`EC/ECS-S1-16/INDEPENDENT_STATEMENT_V4.md:66-77`; verdict there: NOT ACCEPTED)

| El. | Need | CI cover | Way |
|---|---|---|---|
| 1 write set | replay-x gates (`tests/qualification/roadmap_replay_x`, 7 files) and ENT-AUDIT impact map (set G, `:30`) | **NOT COVERED** | local. `..._row_head_freshness.py` took 2973 s (`:31`): run it alone, in the background |
| 2 required gates | PR required checks; set Q green (S5-32 dossier, three PDC nodes, `:33,39-42`); the OPD-131 run | partly: the CI set is no substitute for PR checks | PR to `development` (1.3); `tests/qualification/enterprise_campaign/s5_32`; the KR-31 nodes need a ruling (section 4) |
| 5 code on `development`, 6 bound to published revision | merge-commit publication (OPD-133) | not a test | after publication, check the SHA on `origin/development` |
| 7 ancestry | `git merge-base --is-ancestor <evidence sha> <SHA>` | not a test | local, per evidence SHA |
| 9 no bypass | `EC/ECS-S1-16/audit_no_gate_bypass.py --head <SHA>` | **NOT COVERED** | local script (needs `gh`). "Not met as written" until the Operator rules (`:112`) |
| 10 independent statement | V-AUD on the final revision | **NOT COVERED** | new independent statement |

### 2.4 Publication: gate families, reopen drafts, exceptions

The ten reopen drafts name families 1-8 and 10-14 (line "Gate families ..." in each `EC/PUBLICATION/ARCHITECTURE_REOPEN_DRAFT_*.md`). HPX-0001..0013 (`EC/PUBLICATION/HELD_PATH_EXCEPTIONS_DRAFT.json`) carry only `id`, `paths`, `change_class`, `base_sha`; families per group are in `EC/PUBLICATION/PUBLICATION_CLASSIFICATION.md` ("Frozen gate families", lines 34-52).

| Need | CI cover | Way |
|---|---|---|
| Every family file of classification lines 40-52 (families 1-8, 10-14) | `full`: each file has a gate mark and lives under `tests/unit` | none extra |
| Family 3 file `tests/unit/contracts/test_decision_contract_architecture_gates.py` (`Q/INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md:61`) | file does not exist | deleted by `72e2c0512a`, which added `tests/unit/runtime/architecture/test_mp4r1_decision_authority_convergence_gates.py`; run that with `test_npsc42_h1_governance_boundary_freeze.py` (both under `full`). The matrix text is not changed here |
| Matrix families 9, 15-18 (not named by a draft) | 15-18 have gate marks; `test_tracing_public_contract.py` only via `enterprise` smoke | none extra |
| "The group's EC test files": changed against `development`, 138 test files | 27 unit files in `full`; 1 contracts file in smoke; 1 named in the workflow | see next rows |
| 62 changed unit files without a gate mark (queueing 18, runtime 16, applications 7, integrations 7, tools 7, scripts 3, agents 2, other 2) | **NOT COVERED** | local, one run per area |
| 23 changed application test files (LKW 20, legal 3) | **NOT COVERED** | local; the LKW 20 fall inside the OPD-132 run |
| 20 changed qualification files (dist_scale_x 10, enterprise_campaign 5, compat_x 2, control_planes 1, ent_audit_x 1, roadmap_replay_x 1) | **NOT COVERED** | local, per directory |
| 4 changed integration files (PostgreSQL document store, RabbitMQ settlement, two transport) | **NOT COVERED** (no RabbitMQ in CI) | local with the images of OPD-147, else recorded as not run |
| ruff, format, pyright (every draft) | not in either profile (not seen in the jobs read) | local on changed files |
| Independent audit of the published SHA | not a test | audit session |
| `Q/INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`: EBH-7 executable identity from `M3`, held-path guard | **NOT COVERED** on dispatch (`held-path-freeze.yml` is PR/push) | local guard; on the PR by workflow |

List for the local runs: `git diff --name-only --diff-filter=AMR origin/development...<SHA>`, filtered to `test_*.py`.

## 3. Checks bound to head, branch, SHA, held paths or fingerprints

| Check | On `ec-integration` | Before the dispatch |
|---|---|---|
| `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py::test_npsc5f_final_head_matches_origin_development` (:324, :285-321; in `full`) | candidate context: passes only if `origin/development` is an ancestor of HEAD; fails if `development` moves ahead | merge current `origin/development`; no publication to `development` while shards run |
| `ci-run` head check | refuses if the remote head is not `<SHA>` | push first, then no further push until both runs end |
| `verify_held_path_freeze` (`held-path-freeze.yml:45`) | **fails by construction**: phase `FREEZE_HOLD`, 181 DENIED at `d008cb682d` (classification "Guard result") | only in the publication PR: phase `POST_FREEZE` (OPD-143) and approved HPX records (not approved, OPD-145) |
| EBH-7 executable identity (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py:1686,1872`) | **fails by construction**: 342 paths on the candidate, 9 on `development` (classification "Missing evidence") | nothing makes it green before approved exceptions (OPD-144); not in CI |
| Replay-x row head freshness, RP pins (`tests/qualification/roadmap_replay_x/`) | fails after a product change without a new row | add the RP row for the final product diff |
| `.../s5_32/test_ecs_s5_32_campaign_c_dossier.py::test_committed_output_equals_builder_output` | red whenever the committed dossier lags a pin | rebuild the dossier after the last merge |
| `check_joint_qualification.py:12-54` | record must be at HEAD, or HEAD differs only under `ECS-S6-01/`, `ECS-S5-43/`, `ECS-S5-44/` | commit records only there afterwards |
| `arch-freeze-manifest-drift`, `enterprise-debt-register`, `ec_register_triage.py --check` | PR only | run all three locally on `<SHA>` |

No test in `full` that requires the branch name `development` was found beyond the first row. This was a text search, not proof.

## 4. Known red or environment-bound nodes

| Node | Where it shows | Record and class |
|---|---|---|
| `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check` | local only | KR-31; OUT by OD-AF-107 at M3 `af686cd497` until CLOSED (`Q/arch_freeze_program/operator_decisions/OD-AF-107-*.md:32`). The register still reads FIXED: do not cite as green. The ruling is bound to that revision; whether it applies to an EC candidate is open (Q3) |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check` | local only | same (:33) |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped` | local only | same (:34) |
| `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` | prod_q run; asserts the probe is not applicable, so expect red on Linux/ext4 | OD-AF-107 (:35) |
| `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py::test_b6_f10_normative_certification_computed` and `::test_b6_f10_matrix_markdown_matches_generated` | local only | `EC/ECS-S3-07/ECS-S3-07_EVIDENCE.md:20` (D-S3-07-A); `EC/ECS-S5-42/CROSS_CUTTING_REGISTER.json:6665` EXACT_BLOCKED, ARCH-FREEZE owns it |
| VPI modules with `pyarrow` | CI `full` syncs the group (WF:483); a local environment without it fails at collection | KR-01/02, environment |
| ENT-AUDIT Windows BAT and prequal/FREEZE cases | skip on Linux or without their variables | skips, not failures |
| LKW `tests/e2e/*_live.py` | need a live Ollama | environment; per-node ids not established |
| Windows path tests, LKW Ollama-embedding nodes, `.env` checks | not established by reading | class a red only with a record or a baseline run |

## 5. Preflight and execution

1. `git fetch origin development`; merge into `ec-integration` (level at reading time: `d500e99030` is an ancestor of `6580e658a9`).
2. Regenerate and `--check`: S3-15 disposition, S5-43 classification, S5-44 matrix, S5-32 dossier, triage and debt register, `EC/PUBLICATION/build_held_path_inventory.py --head <sha>`, arch-freeze manifest drift.
3. Add the replay-x RP row for the final product diff. Do not re-pin EBH-7: the F10 pair belongs to ARCH-FREEZE (section 4).
4. Check the manifest: every argv path exists; decide whether R01-R19 argv still match the accepted evidence files; keep `schema` v1 unless a row changes.
5. Ruff, format, pyright on changed files. Optional and cheap: run the family files and changed unit files locally first, so the single CI set is not spent on known breakage.
6. Update the state ledger and records; commit; push; freeze the branch. `<SHA>` = `git rev-parse origin/ec-integration`.
7. Dispatch (add `--dry-run` first):

```text
uv run python -m scripts.governance.igx_gov ci-run --profile full --sha <SHA> --ref ec-integration
uv run python -m scripts.governance.igx_gov ci-run --profile enterprise --sha <SHA> --ref ec-integration
python -m scripts.hooks.igx_goal wait <goal> --kind checks --arg ci:full@<SHA> --item <id> --session <owner> --epoch <epoch>
```

8. Targeted runs of section 2 at the same `<SHA>`, one directory per run, within the test budget.
9. Results: `gh run view <id> --json conclusion,jobs`, `gh run view <id> --log-failed`, `gh run download <id>`. Record run id, URL, SHA, job conclusions, failing node ids and digests under `EC/ECS-S6-01/`; the run on the SHA is the evidence (`ci_run.py` docstring).
10. Failures: wait for all jobs and all local sets; collect every node; class each (section 4, new defect, environment, timeout); repair in one batch; new SHA; rerun only affected tests, locally. No second `full`/`enterprise` and no `--again` without new consent (OPD-146). A skipped `gate-closeout` is then run as its local scripts (the `gate-closeout` job, WF:637).

Risk: shards have a 15 min limit; an earlier `full` run was cancelled at that limit (`Q/AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md:252`). A cancelled shard is not a result, and reading cannot predict it.

## 6. Open questions (Operator or orchestrator; not answered here)

- Q1. OPD-131/132 allow ENT-AUDIT, prod_q, broad LKW and DUP-X "through CI (`igx_gov ci-run`)", but no consented profile runs them. Are the local runs of section 2, and one dispatch of `enterprise-audit-nightly.yml`, within the consent? Who runs the sets that need Operator mode?
- Q2. "DUP-X semantic matrix": is it the 7 files of `tests/qualification/dup_x`, or something else? ENT-AUDIT semantic checks (`ENT_AUDIT_X_SEMANTIC=1`) have no CI job: are they part of the one ENT-AUDIT run?
- Q3. Do KR-31, the ext4 node and the F10 pair count against R19 element 2 at the EC candidate? The existing ruling is bound to another SHA.
- Q4. R19 element 9 (V4-3) and the HPX approvals remain Operator decisions.

## Limits of this reading

Marker coverage is counted per file by text search; a file with one `gate` mark may hold unmarked tests. No collection was run. File counts are against `origin/development` at `d500e99030`. Durations other than those cited are unknown.
