# IIAC W3.3 Session B — Independent Governance Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| **Session Role** | Independent Quality Auditor — Session B (`independent-quality-auditor`) |
| **Stage ID** | `IIAC-GOV-1` |
| **Mandate** | Supplemental ACT-N11 scope correction (`T-IGX-100-A`, W3.3, Operator decisions E-1–E-4) |
| **Repository** | `jakbuczarnecki/intergrax` (`development`) |
| **Audited Commit** | `84a481e5bd995e4da8437a27c72934baa5c0866d` (`Merge W3.2 ACT-N11 scope correction into development.`) |
| **Audited Tree** | `8aa1e097b4306abfb8196e8d282e89fb7d982dc5` |
| **W3.2 Branch Commit** | `a9477144465eca6049eee5141330dce112bacfdd` (ancestor of audited commit) |
| **Design Memo** | `docs/project/maintainers/qualification/IIAC_ACT_N11_SCOPE_CORRECTION.md` |
| **Policy Version** | `IIAC-2026-11-05.1` |
| **Verdict** | **`PASS`** (scoped to `IIAC-GOV-1` / W3.2 ACT-N11 scope correction; policy remains `NOT_IN_FORCE` / `POLICY_INVALID` on `HEAD` until Operator-authorized two-phase activation) |

---

## 1. Authority and STOP Boundary

This independent Session B audit was executed read-only against the audited commit `84a481e5bd995e4da8437a27c72934baa5c0866d` (tree `8aa1e097b4306abfb8196e8d282e89fb7d982dc5`). The auditor did **not** modify any audited implementation file, did **not** edit `IIAC_POLICY_ACTIVATION_RECORD.json`, did **not** sign or authorize any Operator activation line, and did **not** commit or push.

---

## 2. Verification of the Seven Required Proofs

### Proof 1 — Product changes do not invalidate a properly activated governance policy
- **Code inspection:** `evaluate_activation` in `scripts/governance/iiac_activation_gate.py:723-725` now evaluates only `_material_changes(repo, audit_sha, head)` against `MATERIAL_GOVERNANCE_PATHS` (10 paths). The `product_paths_changed_between` check was removed from `evaluate_activation`.
- **Fixture & AST proof:** `test_w32_01_product_change_keeps_policy_valid_but_not_certified` (PASS) confirms `--require-in-force` exits `0` after a post-audit product commit without `ACT-N11`. `test_w32_12_gate_structure_policy_dominates_and_no_product_diff_in_policy` (PASS) proves via AST inspection that `evaluate_activation` never calls `product_paths_changed_between`, `changed_paths_strict`, or `product_qualification_state`.
- **Real-HEAD proof:** Running `verify_iiac_policy_activation.py --require-in-force` on `84a481e5bd995e4da8437a27c72934baa5c0866d` produced **zero** `ACT-N11 product path` errors despite 240+ product paths changed since `6d88e7e381a9254ba2290d228ff741745fff3fec`.

### Proof 2 — A changed product does not inherit unauthorized certification
- **Code inspection:** Product certification is isolated in `product_qualification_state` and `evaluate_candidate_qualification` (`scripts/governance/iiac_activation_gate.py:729-789`), exposed via `--require-product-certified [--candidate-sha SHA]` (`scripts/governance/verify_iiac_policy_activation.py:101-115`).
  - Absent or non-40-hex `product_qualification_sha` returns `IN_FORCE_PRODUCT_NOT_CERTIFIED` with `ACT-C02` (never falls back to `audit_execution_sha`).
  - Non-commit or non-descendant candidate returns `ACT-C03` (`NOT_CERTIFIED`).
  - Any product path delta (`intergrax/`, `agents/`, `applications/`) since `product_qualification_sha` via `changed_paths_strict` returns `ACT-C01` (`NOT_CERTIFIED`).
  - `--require-product-certified` exits `3` for `NOT_CERTIFIED`, `1` for `POLICY_INVALID`, and `0` only for `IN_FORCE_PRODUCT_CERTIFIED`.
  - `--require-in-force` always prints `IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_NOT_CERTIFIED (...)` when uncertified (never `CERTIFIED` without `NOT_`).
- **Fixture proof:** `test_w32_02`, `test_w32_03`, `test_w32_04`, `test_w32_06`, `test_w32_07`, `test_w32_09`, `test_w32_10` all **PASS**.

### Proof 3 — Material governance changes still invalidate prior qualification
- **Code inspection:** `_material_changes` (`scripts/governance/iiac_activation_gate.py:484-489`) calls `changed_paths_strict(audit_sha, head, repo=repo)` (`git -c core.autocrlf=false -c core.quotePath=false diff --no-renames --name-only -z`) against the unchanged 10-path `MATERIAL_GOVERNANCE_PATHS` set.
- **Real-HEAD proof:** Running both `--require-in-force` and `--require-product-certified` on `84a481e5bd995e4da8437a27c72934baa5c0866d` exits `1` (`POLICY_INVALID`) with:
  - `ACT-N11 stale audit after material governance change: scripts/governance/iiac_activation_gate.py`
  - `ACT-N11 stale audit after material governance change: scripts/governance/iiac_common.py`
  - `ACT-N11 stale audit after material governance change: scripts/governance/verify_iiac_policy_activation.py`
- **Fixture proof:** `test_w32_08_rename_of_a_material_file_names_the_old_path`, `test_w32_10_product_plus_material_change_is_policy_invalid`, and `test_w32_11_existing_act_n11_governance_guard_is_still_present` all **PASS**.

### Proof 4 — Role separation and tamper protections remain effective
- **Role separation N-03:** `git diff 868b0fe36..84a481e5bd995e4da8437a27c72934baa5c0866d -- scripts/governance/verify_iiac_role_separation.py` is empty; `product_paths_changed_between` in `scripts/governance/iiac_common.py` is preserved unchanged for N-03.
- **Phase-1 binding protection:** `product_qualification_sha` is included in `BINDING_KEYS` (`scripts/governance/iiac_activation_gate.py:78`). `test_w32_05_phase2_only_change_of_baseline_fields_fails` (**PASS**) confirms phase-2-only tampering of `product_qualification_sha` or `audit_execution_sha` fails with `phase-1 blob <key> does not match`.
- **Rename and non-ASCII hardening:** `changed_paths_strict` disables renames and path quoting; `test_w32_06` (rename out of product tree), `test_w32_07` (non-ASCII `intergrax/zż.py`), and `test_w32_08` (material rename) all **PASS**.
- **Activation record untouched:** `IIAC_POLICY_ACTIVATION_RECORD.json` has an empty diff in W3.2.

### Proof 5 — `product_qualification_sha` bound to `6d88e7e381a9254ba2290d228ff741745fff3fec` (E-1)
- `git merge-base --is-ancestor 6d88e7e381a9254ba2290d228ff741745fff3fec 84a481e5bd995e4da8437a27c72934baa5c0866d` exits `0`.
- `git merge-base --is-ancestor 2ae1014116d353bc7742985e62f2bccc2bfac798 84a481e5bd995e4da8437a27c72934baa5c0866d` exits `0`.
- Per Operator decision E-1 (option a), the new activation record sets `product_qualification_sha = "6d88e7e381a9254ba2290d228ff741745fff3fec"` (distinct from the new `audit_execution_sha`), ensuring `HEAD` reports `IN_FORCE_PRODUCT_NOT_CERTIFIED` until a separate product qualification audit is performed.

### Proof 6 — Accounting for W3.2 integration order deviation vs E-2
- **E-2 expectation:** `IIAC_ACT_N11_SCOPE_CORRECTION.md` §7 stated that W3.3 runs on the same wave branch before any PR.
- **Observed state:** W3.2 (`sdd/sdd-w3-actn11`, `a9477144465eca6049eee5141330dce112bacfdd`) was merged into `development` at `84a481e5bd995e4da8437a27c72934baa5c0866d` prior to W3.3 activation.
- **Accounting:** This deviation leaves `development` temporarily in `POLICY_INVALID` (solely due to `ACT-N11` on the 3 W3.2-modified material files) until W3.3 two-phase activation lands on `development`. No product-path ACT-N11 regression exists, no assertion was weakened, and `IIAC_POLICY_ACTIVATION_RECORD.json` was not prematurely edited. For W3.3, `corrective_implementation_sha` / `audited_implementation_sha` is pinned to the merged commit `84a481e5bd995e4da8437a27c72934baa5c0866d`.

### Proof 7 — Classification of remaining EVOL-X failures
- **Observed on pre-activation `HEAD` (`84a481e5bd995e4da8437a27c72934baa5c0866d`):** `evol_x_closure_publication_preflight.py --gate b6-readiness --json` exits `1` with `mode: "INVALID"`, `gate_a_errors` = **3× `A-01`** (`ACT-N11 stale audit after material governance change` on the 3 W3.2 material files), `gate_b_errors` = `["B-00 Gate A not satisfied"]`. Zero product-path ACT-N11 errors remain.
- **Unit test proof:** `test_evol_x_closure_preflight_b4.py` (`test_product_commit_after_audit_keeps_iiac_mode_while_evol_x_scope_change_still_yields_a11` and `test_w402_04_commit_graph_and_alternates_are_documented_as_residuals`) **2 passed** (`32.48s`): unrelated product commits keep `mode == "IIAC"` without `A-11`, whereas `EVOL_X_AUDITED_SCOPE` edits still yield `A-11`.
- **Post-activation expectation:** Once W3.3 two-phase activation clears `A-01`, `mode` returns to `"IIAC"`. Any remaining EVOL-X B4 failures are pre-existing EVOL-X certifier/scope residuals (`A-18` open certifier blockers such as `OD-EVOL-12`, and `A-19` scope-widening guards), unrelated to ACT-N11 product paths and out of W3.2/W3.3 scope.

---

## 3. Observed Command Evidence @ `84a481e5bd995e4da8437a27c72934baa5c0866d`

| Command | Exit | Observed Result |
|---|---|---|
| `verify_iiac_policy_activation.py --require-in-force` | `1` | `ACT-N11 stale audit after material governance change` on the 3 W3.2 material files only; zero product-path ACT-N11 errors |
| `verify_iiac_policy_activation.py --require-product-certified` | `1` | `IIAC product qualification @ HEAD: POLICY_INVALID` (same 3 material files; policy dominates) |
| `pytest tests/unit/governance/test_iiac_activation_gate.py -k "w32 or canonical or act_n11" -q --tb=short` | `1` | `16 passed, 1 failed` (`test_canonical_policy_is_in_force_and_verifies` fails solely on the 3 W3.2 material files) |
| `evol_x_closure_publication_preflight.py --gate b6-readiness --json` | `1` | `mode: "INVALID"`, `gate_a_errors`: 3× `A-01` (same 3 material files), `gate_b_errors`: `["B-00 Gate A not satisfied"]` |
| `pytest tests/unit/qualification/test_evol_x_closure_preflight_b4.py -k "product_commit_after_audit or w402_04" -q --tb=short` | `0` | `2 passed, 488 deselected` |

---

## 4. Independent Verdict and Two-Phase Activation Handoff

- **Verdict:** **`PASS`** (`stage_id=IIAC-GOV-1`, supplemental ACT-N11 scope correction under E-1–E-4).
- **Limitations:** Supplemental governance qualification only; does **not** certify current product `HEAD` (`product_qualification_sha` remains `6d88e7e381a9254ba2290d228ff741745fff3fec`, so `HEAD` is `IN_FORCE_PRODUCT_NOT_CERTIFIED`); does **not** set any ARCH-FREEZE ladder rung (`G2`/`R`/`FCS`/`M3`); does **not** close `EVOL-X`, `ENT-AUDIT-X`, or `ARCH-FREEZE`.
- **Next steps (Operator / Certifier only):**
  1. Commit Session B durable evidence under `docs/project/maintainers/qualification/iiac_evidence/T-IGX-100-A/act_n11_scope_correction/` and record that commit SHA in `audit_execution_sha`, `evidence_publication_sha`, and `certification_publication_sha` of `iiac_audit_session_manifest.T-IGX-100-A.w33.json` (plus `session_b_manifest_digest` in `IIAC_POLICY_ACTIVATION_RECORD.json`).
  2. Operator reviews and signs `docs/project/maintainers/qualification/IIAC_OD_ACTIVATION_T-IGX-100-A_ACT-N11-SCOPE_2026-12-02.md` (`Decision status: AUTHORIZED` + `Approved IIAC policy activation IIAC-2026-11-05.1: operator @ <ISO-8601>`).
  3. Execute **Phase 1** commit (`IIAC_POLICY_ACTIVATION_RECORD.json` with `IN_FORCE`, `effective_from_sha: ""`, `product_qualification_sha: "6d88e7e381a9254ba2290d228ff741745fff3fec"`).
  4. Execute **Phase 2** commit setting `effective_from_sha` and `policy_activation_sha` to the Phase-1 commit SHA.
  5. Verify `verify_iiac_policy_activation.py --require-in-force` exits `0` with `IN_FORCE_PRODUCT_NOT_CERTIFIED` and `--require-product-certified` exits `3`.
