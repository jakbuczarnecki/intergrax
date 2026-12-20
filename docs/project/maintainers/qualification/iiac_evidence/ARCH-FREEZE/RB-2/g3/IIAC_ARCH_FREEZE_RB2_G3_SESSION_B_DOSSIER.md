# IIAC ARCH-FREEZE RB-2 G3 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent IIAC Auditor, Session B (not implementer, certifier or activation delegate) |
| auditor_session_id | `a43f7903eb12d85d8` |
| Mandate | AFS-W4-02, RB-2 re-bind: G3 audit scope (`audit_scope.json`) |
| Audited commit | `eb81d8fd5a9b476288756109799cf27eb298e986` (G3, branch `afs-w7-final-pkg`) |
| Audited tree | `e304c3182c75a952232016278b9312ae7a717c1a` |
| Previous audited G2 | `bcb445293091656b47c22d6589b23398c0c23666` |
| Compare base | `6d88e7e381a9254ba2290d228ff741745fff3fec` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** |

## 1. Authority
Read-only audit in an own worktree on branch `rb2-audit-g3` at G3. Nothing committed or pushed; only files under `.tmp/` written.

## 2. Product paths (1303 files base..G3, intergrax/ agents/ applications/)
`git diff --stat bcb445293091656b47c22d6589b23398c0c23666 eb81d8fd5a9b476288756109799cf27eb298e986 -- intergrax agents applications`: 40 files, 629 insertions, 434 deletions. Nature: (i) typing/format modernisation (`Optional` to `| None`, `UTC`, `noqa: UP042`, line joins) in intergrax/contracts/*; (ii) bounded product-runtime changes: the accept follow-on gets its own deterministic run id (`follow_on_run_id`, governed_contractor_application host), tenant-match assertion for tool wiring (`assert_tool_wiring_tenant_matches_request`), embedding provider binding explicit and fail-closed in the package gate and in legal/dispute_sim manifests, `TypedDict` payloads for budget reaction hooks, `structured_data` JsonObject typing, impact-map data and `impact_map.py`.

IIAC impact assessment: IIAC authority is carried by `scripts/governance/iiac_*.py`, `verify_iiac_*.py`, `held_paths.py`, the activation gate and the activation record. No IIAC governance module imports `intergrax`, `agents` or `applications` (grep of import statements: none), so no changed product path can alter an IIAC verdict path. In `IIAC_GLOBAL_AUTHORITY_IMPACT_MATRIX.json` all 40 paths are inventoried and none is category 1 (CHANGE under IIAC): 32 category 2 (inventory/neutral), 3 category 3 (runtime auth, PRESERVE), 1 category 4 (PRESERVE), 4 category 5 (PRESERVE). `generate_iiac_authority_impact_matrix.py` is a G0 global enumeration, not a delta tool; it was not re-run (the committed matrix already covers all changed paths). The product semantics of group (ii) belong to product qualification (`verify_iiac_policy_activation` reports `IN_FORCE_PRODUCT_NOT_CERTIFIED`, 40 paths since G2) and are covered by the audit scope; they are not re-audited here as product behaviour.

## 3. IIAC material paths
`git diff --stat bcb445293091656b47c22d6589b23398c0c23666 eb81d8fd5a9b476288756109799cf27eb298e986 -- scripts`: 4 files: `scripts/governance/agent_merge.py` (debt-ruling reference rule of the guard; not an IIAC module), `scripts/hooks/igx_reconcile.py` (Cursor session env `UV_LOCKED`), `scripts/qualification/pdc_x_requirements.py` (matrix and gap note rendering), `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (3 exact layer-rule docs added to the identity allowlist, OD-AF-28 R4).

**No IIAC governance file changed**: `scripts/governance/iiac_*.py`, `verify_iiac_*.py`, `held_paths.py`, `iiac_activation_gate.py`, `iiac_common.py`, `verify_iiac_policy_activation.py` are identical between G2 and G3.

Other changes outside the IIAC material paths: `IIAC_POLICY_ACTIVATION_RECORD.json` (G2 activation recorded after G2, not by this auditor), `held_path_freeze.v1.json` and the OD-AF-29 record (R21 held-path fixpack), `governance/merge_policy/protected_paths.yaml` (operator decision records moved from operator_reserved to elevated; debt and decision register wording), `tests/unit/governance/` (5 guard and register test files; the five IIAC replay test files are unchanged). These sit outside the IIAC verifier chain; `protected_paths.yaml` is guard policy with its own independent review at merge.

## 4. Test matrix
See `test_matrix.txt`. (a) 117 passed, 1 skipped in 834.77s (0:13:54) (exit 0); (b) 82 passed in 327.64s (0:05:27) (exit 0). `verify_iiac_policy_activation`: exit 0, IN_FORCE.

## 5. Findings
None (0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR). Observation (not a finding): the manifest session ids of implementer and certifier and the publication SHAs are bound by the certifier at publication; see the handoff limits.
