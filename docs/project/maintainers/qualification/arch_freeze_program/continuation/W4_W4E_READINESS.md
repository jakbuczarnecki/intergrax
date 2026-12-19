# W4 / W4E readiness (AFS-PREP-E1)

**Status: PREPARED.** Nothing here is accepted, audited or decided. G2, R, FCS and M3 are not set (ladder: `ARCH_FREEZE_SHA_LADDER.md`). This is not an audit verdict and not a PT-Q02 result. Supersedes as W4 input: [`G2_CHECKLIST_DRAFT.md`](G2_CHECKLIST_DRAFT.md) and [`G2_CANDIDATE_INVENTORY.md`](G2_CANDIDATE_INVENTORY.md) (train model, stale), the train SHAs in [`RB2_FCS_PREP.md`](RB2_FCS_PREP.md) (its OD-AF-12 and `Approved IIAC policy activation` line grammar still hold), [`PT_Q03_RESULT.md`](PT_Q03_RESULT.md). Spec: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (AFS-G2-01/02, W4-01..04, W4E-01..04).

Measured at `development` `1725ee5aa6b26c6cc9599b192b163d16bdd6d131` (2026-12-14), `uv sync --extra dev-ci --extra dev-unit-cert --frozen`, `PYTHONPATH=.`, one pytest per group, no `-n`. A result below is a measurement at that SHA only; the PT-Q02 audit pins its own SHA (G2).

## 1. PT-Q02 findings: status at the tip

Sources: [`PT_Q02_REAUDIT_RESULT_2026-12-05.md`](PT_Q02_REAUDIT_RESULT_2026-12-05.md) (FAIL at `7b31cddc0`, "R" below), [`PT_Q02_RESULT.md`](PT_Q02_RESULT.md) (CANDIDATE at `ea923cf03`, "C"). Run A = LKW bootstrap, hosted foreground, LKW environment profile, ACP session host wiring, environment LLM wiring (5 files): **39 passed**. Run B = four V2 files plus `test_pfp_post_freeze_policy_gate.py`: **98 passed** (220 s).

| # | Finding | Fixing change | Named tests now |
|---|---|---|---|
| R1 | MAJOR 043-H: 3 A5 V4 tests red (`qualification_evidence_missing`, explicit `None` evidence) | `d7c87f8c8`, PR 936 (merge `94f57c23e`), test support only | `test_run_reference_production_*` (2), `test_hosted_process_launcher_emits_safe_json`: pass (run A) |
| R2 | MAJOR 051-I: 16 V2 failures (`test_agent_runtime_governance_wiring` 7, `test_ac3_phase5_production_lifecycle_e2e` 5, `u3_agent_plugin_execution_closure` 3, `test_package_wiring` 1) | `6c66ac3fb` (#1589), `7109a4d73` (#1039), `212509be2` (#1196), `b44adc3b5` (#1153), `9f13088c5` (#1194), merged via #1204 | all four files pass (run B) |
| R3 | LKW closure `test_lkw_package_closure_accepts_pipeline_graph_trigger` (`vector_store 'inmemory' catalog status beta`) | `78e10d66a` (#1059) | pass (run A) |
| R4 | 043-H V2/V3 reds: env wiring without LLM selection (empty OTLP endpoint); two strict-tenant governance ACP tests (`ORG_STORE_NOT_DURABLE`) | not isolated per commit (many W3 repairs between `7b31cddc0` and tip, 1620 commits) | `test_environment_llm_wiring.py`, `test_acp_session_host_wiring.py`: pass (run A) |
| R5 | `test_pfp_post_freeze_policy_gate.py::test_git_failure_is_an_error` (governance-fast) | `f12bf52ac`, PR 908 | pass (run B) |
| R6 | `ENT-A-PRD-01` (`ent-audit-fast`) | none needed (green at the audited SHA already) | CI check `ent-audit-fast` success on the tip |
| R7 | 15 errors + 8 failures in `test_evol_x_real_repo_fresh_clone.py`, Windows `Filename too long` | no product cause; 13 of the 15 nodes of KR-08 are in this file | **not re-run** (about 25 min; needs a short `--basetemp`); **OPEN, unmeasured** |
| R8 | `verify_iiac_policy_activation.py` | rebind belongs to AFS-W4-02 (RB-2) | exit 0 plain and with `--require-in-force`; `IN_FORCE_PRODUCT_NOT_CERTIFIED`, **1217** product paths since `6d88e7e381` (stale until RB-2) |
| C1 | governance-fast: `test_iiac_activation_gate`, `test_iiac_negative_guards`, `test_evol_x_real_repo_fresh_clone`, `test_agent_env_sync` (2) | KR-08 (15 nodes, `EXPECTED-RED-UNTIL AFS-W4-02`) | KR-08 result: see below |
| C2 | RW negatives (109), CONFIG-X (77) | none needed | not re-run here (R re-audit: 341 passed at `7b31cddc0`); the audit replays them at G2 |

KR-08 and `test_agent_env_sync` (measured here, one run): the run hit its 550 s limit (exit 124): 21 tests passed, 1 failed (by file order the KR-08 node `test_canonical_policy_is_in_force_and_verifies`, expected-red until W4-02; not confirmed by name, the timeout cut the output), 1 node not reached. The outcome of `test_agent_env_sync` is not separately confirmed; rerun it alone with a longer limit.

**Still open (block PT-Q02 PASS):** none of R1-R6 is red at the tip. Open or unmeasured: **R7** (fresh-clone file, environment path length; KR-08 nodes stay expected-red until W4-02), **R8/KR-08** (IIAC rebind, W4-02, not W4-01). The R re-audit's section 6 demand 4 stands: the audit must pin one SHA (G2) and re-run R1-R6, because a later merge turned a verified fix red once (PR 907). Not re-audited by any PT-Q02 result: T-IGX-043-B/D/E/G, 044-F, 046-D; PROD-Q and pyright were not run.

## 2. Audit scope, sections, independence

Range `a73d15ab3..development`: **4465 commits** (2019 first-parent merges), **6989 files**; product paths (`intergrax/ agents/ applications/`) **1359 files, 761 commits**; governance/scripts/agent-env/`.github` 1718 commits. Files by area: docs/project/maintainers 2061, tests/unit 1305, governance 612, intergrax/runtime 455, tests/qualification 384, applications 316, intergrax/applications 163, agent-env 132, intergrax/integrations 99, docs/project/architecture 80, tests/integration 79, intergrax/contracts 50, scripts/governance 49, agents 40. Re-count at G2: `git diff --name-only a73d15ab3..<G2>`, `git rev-list --count a73d15ab3..<G2>`.

| Section | Entry (at pinned G2 worktree) |
|---|---|
| S-A product delta + fallback census | `git diff --name-only a73d15ab3..G2 -- intergrax agents applications`; census patterns of the R re-audit section 4 |
| S-B RW negatives + CONFIG-X | `uv run pytest tests/qualification/config_x/` and the `test_rw_tenant*` / `test_rw_supply*` files |
| S-C IIAC delta (ACT-N11) | `uv run python scripts/governance/verify_iiac_policy_activation.py`; `validate_policy_registry.py` |
| S-D named-test regression (R1-R6 above) | the files of runs A and B |
| S-E governance-fast | `tests/unit/governance/` (about 40 min; fresh-clone file with `--basetemp` short) |
| S-F G2 determinism (E-14) | `git log G2..development -- intergrax agents applications` empty; `igx_gov` freeze guard (section 3) |

Environment: extras `dev-ci`, `dev-unit-cert`; platform extras and PROD-Q are out of scope unless the auditor adds them (frozen environment, no new vendors). Missing for a full audit here: none measured as absent; the fresh-clone file needs a short temp path.

Required inputs from the Enterprise Campaign (`ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, section 10): **ECS-S3-09** W4 accounting closure, **ECS-S3-15** evidence-debt disposition closure, **ECS-S5-32** Campaign C closure, **ECS-S5-33** A4-003/A4-004 gate run. Their state is not measured here; read their records before the audit starts.

Independence (spec Q2; MEP §L): auditors of **AFS-W4-01 (PT-Q02), AFS-W7-03 (ECAP-2C), AFS-W7-04 (PT-VBN), AFS-W8-03** are four pairwise-distinct sessions; the ECAP-2C auditor is never the PT-Q02 auditor. The RB-2 certifier (did not author the validators it uses) and the activation delegate (W4-02) are distinct from each other and from every implementer session. Recorded: the IIAC-GOV-1 manifest fields `implementation_session_id`, `auditor_session_id`, `certifier_session_id` and the handoff record (checked by `iiac_activation_gate.py` ACT-N10/N17); each audit report names its own session id in its header. No machine check compares the four audit reports with each other: the orchestrator keeps the list of used session ids and the next audit brief carries it. This session (`local_a107a227-...`) wrote only prep and audits nothing.

## 3. G2: AFS-G2-01 checklist and AFS-G2-02 edits

| Condition (G2-01) | Measurement | Now |
|---|---|---|
| SCOPE predecessors (W2-12, PT-V04, PT-B01/B02 via W2-08) | records `AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md`, W2-12 record | not re-measured |
| Pre-G2 phase check 12/12 | `uv run python scripts/governance/verify_rw_plan_phase_check3.py --pre-g2` | exit 0, `PRE_G2_OP_B_SETTLEMENT=PASS`, `RED_FIRST_EVIDENCE=COMPLETE`, 39/39 |
| Every W3 task landed | node ledger `ARCH_FREEZE_NODE_LEDGER.md`, closure plan `agent-env/plans/ARCH_FREEZE_CLOSURE_2026-12-09.md` (C1-C4) | open: plan C8 says waiting on C1-C4 |
| Every W3G deliverable merged | workflows present: `held-path-freeze`, `boundary-gates`; guard script and schema | present on tip (both green on the tip's check runs) |
| Closed-world strict-certify exit 0 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/g2/b1` | not run (last recorded exit 0 in the W2-08 record) |
| PT-G01 gates green | the pytest list in `.github/workflows/boundary-gates.yml` and the five `scripts/maintenance/check_*` scripts | CI `boundary-gates` success on the tip |
| CI head run green except expected-red set | `gh api repos/jakbuczarnecki/intergrax/commits/<sha>/check-runs`; expected-red set = KR-08 nodes (`known_red_register.v1.json`, class `EXPECTED-RED-UNTIL`, 1 row, 15 nodes) | tip: required checks success; full set not compared |
| S1.6 dispositions, absorbed scope (W3-23) | W3-23 record | not re-measured |
| Known-red register classification | `uv run pytest tests/unit/docs/test_known_red_classification.py` | not run |

**G2-02 edits** (the freeze file and known-red register are protected paths (elevated change); G2 itself is a reserved ladder rung):
1. `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md`: replace the `| G2 | NOT SET | ... |` row so cell 2 is the 40-char SHA (guard reads `row[1] == "G2"`, `row[2]` stripped of backticks and `*`).
2. `arch_freeze_program/held_path_freeze.v1.json`: `status: "ACTIVE"`, `phase: "FREEZE_HOLD"`, `g2_sha: "<40 hex>"`, `history: [{"operator_decision": "<path containing operator_decisions/ that exists at head>"}]`, `exceptions: []`. G2 must be an ancestor of the checked head.
3. Operator decision file under `arch_freeze_program/operator_decisions/` named by the history entry.
Verifier: `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` (exit 0 allowed, 1 held change without exception, 2 error such as ladder mismatch or tamper). Tests: `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, `test_k3_held_path_freeze_workflow.py`, `test_held_paths.py`; CI job `held-path-freeze`.

Scratch check (no tracked file changed): an ACTIVE `FREEZE_HOLD` record at `.tmp/session/e1/rehearsal.json` passed schema validation and was evaluated by `--rehearsal-record`: with `g2_sha` = tip, exit **3** (rehearsal, no held change); with `g2_sha` = tip minus 5 commits, exit **1** with 22 held paths listed as `DENIED`. So the guard accepts an ACTIVE file of this form. The ladder row and history-file checks are skipped in rehearsal and are **not measured**; they run only on a committed record. Current record: `INACTIVE`, guard exit 0 ("not active").

## 4. W4-02..04 (after PT-Q02 PASS)

| Step | Requirement | Commands / artefacts |
|---|---|---|
| W4-02 RB-2 | OD-AF-12 decided; certifier session != activation delegate session; manifest `stage_id=IIAC-GOV-1`, verdict `PASS`, `audited_implementation_sha` = `corrective_implementation_sha` = G2; two-phase publication; operator file with `Approved IIAC policy activation IIAC-2026-11-05.1: operator @ <ts>` | `verify_iiac_audit_manifest.py --require-handoff-template`; `verify_iiac_role_separation.py --strict-product-diff`; `verify_iiac_policy_activation.py --require-in-force`; `validate_policy_registry.py` (field map: `MEP-AF2_v2.1.md` section L) |
| W4-02 KR-08 | the 15 nodes of row KR-08 FIXED and green at the post-rebind SHA: 13 in `test_evol_x_real_repo_fresh_clone.py`, `test_iiac_activation_gate.py::test_canonical_policy_is_in_force_and_verifies`, `test_iiac_negative_guards.py::test_n12_policy_is_in_force_only_with_valid_activation_evidence` | `uv run pytest <15 nodes>` (fresh-clone file with short `--basetemp`) |
| W4-03 R | `git diff G2 R` docs only | `git diff --name-only G2 R` has no path under `intergrax/ agents/ applications/` and no held path |
| W4-04 FCS predicate | IIAC validator exit 0 and IN_FORCE; checkpoint verification green with tested tree = FCS tree; held paths equal G2; no `EXPECTED-RED-UNTIL` row unfixed | `verify_iiac_policy_activation.py --require-in-force`; `verify_held_path_freeze` at FCS; `git diff --stat G2 FCS -- intergrax agents applications` empty; checkpoint verification per spec 1.8 (governance set plus full quality gate, Operator-tier run); `tests/unit/docs/test_known_red_classification.py` |

State now: the plain activation verifier and `--require-in-force` exit 0 at the tip, but product qualification is `IN_FORCE_PRODUCT_NOT_CERTIFIED`; the other two validators and the manifest were not run (no G2, no audit manifest).

## 5. W4E (after FCS)

Read-only `gh api` at 2026-12-14:

| Branch | Ruleset (id, enforcement, bypass actors) | Rules |
|---|---|---|
| `development` | Protect development (26771061), active, none | deletion, non_fast_forward; no required status check, no pull-request rule |
| `main` | Protect main (20844442), active, none | deletion, non_fast_forward, pull_request (0 approvals), required_status_checks `ci-smoke`, `governance-fast`, `governance-policy-pin` |
| tags | Protect release tags (26765454), active | not part of this spec |

Difference to the specification: none against AFS-W2-10 (matches exactly). Open by design: `boundary-gates` is not yet required on `main` (W4E-03); classic branch protection reports `enabled: false` on both branches (rulesets only). The three required contexts exist as jobs in `.github/workflows/unit-tests.yml`; `boundary-gates` reports on every `pull_request` (no branch filter) and on push to `main`/`development`, success on the tip; a result on a PR targeting `main` is **not measured** (W4E-03 requires it before the change).

- **W4E-01** (programmatic publication enforcement on `development`; no GitHub-required check there, AF-SPEC-C3): needs W4-02, W4-04, W2-10 (above), ENF12 PASS (W2-11, not measured). Stability record: each required check green in a run whose tree equals the FCS tree; every red between G2 and FCS classified. List reds: `gh api repos/jakbuczarnecki/intergrax/commits/<sha>/check-runs` per merge, or `gh run list --branch development --workflow unit-tests.yml`.
- **W4E-03**: first confirm a `boundary-gates` run on a PR to `main`. **Owner action (repository owner only, reserved):** GitHub > Settings > Rules > Rulesets > "Protect main" (20844442) > Require status checks to pass > add `boundary-gates` next to the existing three > Save; then run the negative trial (seeded violation PR to `main` blocked) and the positive trial (green docs-only PR accepted). No agent changes settings.
- **W4E-04 ENFA audit inputs:** settings snapshot (the table above, re-taken after the change: `gh api repos/jakbuczarnecki/intergrax/rulesets/<id>`), ENF12 and ENF1 probe records (W2-11), W4E-01 enforcement and stability record, W4E-03 trial record, proof that no gate requires a ticket reference (AFS-W6-09), per branch and per check a statement of programmatic, GitHub or both. Prep list: [`w5/PT-AUD-ENFA_PREP.md`](w5/PT-AUD-ENFA_PREP.md), [`w5/PT-S06_PREP.md`](w5/PT-S06_PREP.md), [`w5/PT-S05_PREP.md`](w5/PT-S05_PREP.md) (S05 WITHDRAWN by AF-SPEC-C1; those prep files are Polish and predate AF-SPEC-C3). FRZ-AUD-10 may be called LIVE only after ENFA PASS and trials on GitHub enforcement of `main`.
