# IIAC ACT-N11 scope correction - design memo (W3.1, T-IGX-100-A, D0-2)

Source tree: `D:/Projekty/_wt/intergrax/sdd-wave1` (branch `sdd/sdd-wave1`). All `file:line` refer to that tree. No git command was run (read-only tools); SHA deltas are taken from plan section 9 / caller, not re-measured.
Location: `docs/project/maintainers/qualification/IIAC_ACT_N11_SCOPE_CORRECTION.md` (plan W3.1 DoD, PLAN_T-IGX-100-A.md:97). Approved design record for W3.2; the Operator decisions are in section 7.

## 1. Current behavior and consumers

ACT-N11 is two checks at the end of `evaluate_activation` (scripts/governance/iiac_activation_gate.py:731-740), both against `audit_execution_sha` vs `HEAD`:
- (1) `_material_changes` (gate:482-497): `git diff --name-only audit HEAD`, exact match against `MATERIAL_GOVERNANCE_PATHS` (gate:54-68, 10 paths). A failing diff is returned as a fake "path" (gate:491) - fail closed.
- (2) `product_paths_changed_between` (scripts/governance/iiac_common.py:118-133), prefixes `intergrax/ agents/ applications/` (iiac_common.py:24). Every hit is a policy error (gate:739-740).
- A third, unrelated use of the code: "ACT-N11 audit report bytes differ from evidence publication SHA" (gate:618). Unchanged.
- Both diffs lack `--no-renames` and `core.quotePath=false`: a rename shows only the destination, a non-ASCII path is quoted and misses the prefix (latent bypass, gate:484, iiac_common.py:120).

Consumers:
| Consumer | Use | Effect today |
|---|---|---|
| scripts/governance/verify_iiac_policy_activation.py:21-23,82-93 | CLI; any error -> exit 1 | `--require-in-force`/default fail on any product change |
| scripts/qualification/evol_x_closure_publication_preflight.py:127-134,1073-1099 | `policy_mode`: activation errors -> mode `INVALID`, both gates fail (pf:2679-2680) | EVOL-X preflight INVALID on any product change |
| same, pf:198-205,1631-1638 | own per-scope stale check A-11 (`EVOL_X_AUDITED_SCOPE`, no product prefixes) | not ACT-N11; stays |
| scripts/governance/verify_iiac_role_separation.py:37,156-176 | `product_paths_changed_between(audited, audit_exec)` = auditor write surface N-03 | different range and meaning; must NOT change |
| scripts/governance/lint_iiac_closure_regex.py:31 | imports `_CLOSURE` only | unaffected; new record text must not match `_CLOSURE` (gate:49) |
| scripts/enterprise_audit/iiac_baseline_promotion.py:5-7 | docstring rationale cites ACT-N11 product rule | text becomes stale; outside section 6 |
| scripts/qualification/pdc_x_wbs.py:55,1259,1266,1325,1342 | WBS prose ("ACT-N11 activation", L1325 "writes a product path (ACT-N11)") | prose only; L1325 becomes stale; outside section 6 |
| scripts/governance/verify_arch_freeze_plan_traceability.py:966-978 | path existence only | unaffected |

Red tests caused by (2) (all run the real committed HEAD): tests/unit/governance/test_iiac_activation_gate.py:251-258; test_iiac_negative_guards.py:277-282; test_evol_x_real_repo_fresh_clone.py (clones HEAD, L51-58; asserts exit 0 L109-121, mode IIAC L155-161); test_evol_x_closure_preflight_b4.py canonical cases L1256-1270, L2273-2280, L3749-3770. Separate defect: test_w402_04 (b4:3876-3878) needs `alternates` and `core.commitGraph=false` in the module docstring; neither is in pf:4-61 (the flag exists only in code, pf:411-415).

No fixture test asserts check (2): grep of test_iiac_activation_gate.py finds no product path; the only ACT-N11 negative test is governance-path (L379-385). Removing (2) deletes no test.

## 2. Target behavior

Check (1) - policy validity, unchanged path set:
- `MATERIAL_GOVERNANCE_PATHS` stays exactly as is (pinned: test_e05_role_separation_identity.py:697-700 len 10; test_iiac_new_verifiers.py:344-395 literal shape). The activation record and its evidence are already bound by phase-1 binding and digests (gate:563-579, 611-618, 634-637, 663-675, 699-702), so no extra "activation path" is needed.
- Harden `_material_changes`: `git -c core.autocrlf=false -c core.quotePath=false diff --no-renames --name-only -z`.
- Delete check (2) from `evaluate_activation` (gate:734-740). ACT-N11 text = "stale audit after material governance change" only.

New per-candidate product qualification (computed in iiac_activation_gate.py, new function `evaluate_candidate_qualification(record, *, repo, record_path, evidence_root, candidate_sha) -> tuple[str, list[str]]`):
- Calls `evaluate_activation(..., require_in_force=True)` first. Any error -> state `POLICY_INVALID` (policy dominates).
- Baseline = new record field `product_qualification_sha` (NOT `audit_execution_sha`, see section 3 R-A). Added to `BINDING_KEYS` (gate:69-80; absent in both blobs compares equal, so the current record still verifies), not to `REQUIRED_IN_FORCE`.
- States: `IN_FORCE_PRODUCT_CERTIFIED` | `IN_FORCE_PRODUCT_NOT_CERTIFIED` | `POLICY_INVALID`. Codes (prefix `ACT-C`, unused in scripts/):
  - `ACT-C01 product path changed after product_qualification_sha: <rel>` (one per path)
  - `ACT-C02 product_qualification_sha missing or not a 40-hex commit` (absent field => NOT_CERTIFIED, never fallback)
  - `ACT-C03 candidate is not a commit or not a descendant of product_qualification_sha`
  - `ACT-C04 git diff failed` (=> NOT_CERTIFIED)
- Diff helper: new `changed_paths_strict(base, head, repo)` in iiac_common.py (no renames, `-z`, quotePath off); prefix filter reuses `PRODUCT_PATH_PREFIXES`. `product_paths_changed_between`/`paths_changed_between` stay byte-identical (role separation and historical manifests depend on them).
- CLI (verify_iiac_policy_activation.py): `--require-in-force`/default keep exit 0 = policy valid, but always print a second line `IIAC product qualification @ <sha>: IN_FORCE_PRODUCT_NOT_CERTIFIED (<n> product paths since <base>)`; the word PASS/CERTIFIED never appears for NOT_CERTIFIED. New mutually exclusive `--require-product-certified [--candidate-sha <sha>]` (default HEAD): exit 0 only for `IN_FORCE_PRODUCT_CERTIFIED`, exit 3 for NOT_CERTIFIED, exit 1 for POLICY_INVALID.

Consumer reactions:
| Consumer | Reaction | Fail closed? |
|---|---|---|
| verify_iiac_policy_activation default/`--require-in-force` | policy only + state line | yes for policy (ACT-N01..N17 unchanged) |
| `--require-product-certified` (new) | the only product-certification answer | yes: NOT_CERTIFIED and POLICY_INVALID are nonzero |
| EVOL-X preflight `policy_mode` | no code change; mode becomes IIAC when policy valid; EVOL-X currency stays guarded by A-11 scope (pf:1631-1638) and A-19 | yes for policy; product delta outside EVOL-X scope no longer blocks (D0-2 "historical certificates stay bound to their SHA") |
| verify_iiac_role_separation N-03 | none | yes (unchanged) |

## 3. Replacement protection

R-A (key finding): if the baseline were `audit_execution_sha`, W3.3 must re-pin it past W3.2 (corrective must be its ancestor, gate:547), so every product path changed since 6d88e7e would read as CERTIFIED by a governance-only audit - silent certification of the 240+ paths (plan:11). Hence a separate, Session-B-attested `product_qualification_sha`; missing = NOT_CERTIFIED.
Tests that must exist (fixture repos via `_build_repo`, test_iiac_activation_gate.py):
1. product commit after audit -> `--require-in-force` exit 0, stdout has `IN_FORCE_PRODUCT_NOT_CERTIFIED`, stderr/stdout has no `ACT-N11`.
2. same -> `--require-product-certified` exit 3 with `ACT-C01 ... intergrax/...`.
3. record without `product_qualification_sha` -> `--require-product-certified` exit 3, `ACT-C02`.
4. positive control: baseline set, no product delta -> exit 0; then one product commit -> exit 3.
5. tamper: `product_qualification_sha` or `audit_execution_sha` changed in phase 2 only -> fails "phase-1 blob ... does not match" (gate:577-579).
6. tamper: `git mv intergrax/x.py docs/x.py` -> ACT-C01 names `intergrax/x.py`.
7. tamper: non-ASCII product path (`intergrax/z\u017c.py`) -> ACT-C01.
8. tamper: rename of a material file -> ACT-N11 names the old path.
9. candidate not descendant / garbage SHA -> ACT-C03, nonzero.
10. product + material change -> `POLICY_INVALID`, exit 1 in both modes.
11. existing test_act_n11_stale_governance_change (L379-385) kept unchanged; all ACT-N01..N17 tests kept.
12. AST test: `evaluate_candidate_qualification` calls `evaluate_activation` exactly once; `evaluate_activation` no longer calls a product diff (pattern of test_e05:467-477).
b4 fixture: one test that a product commit after the fixture audit leaves `mode == "IIAC"` while an EVOL-X-scoped change still yields A-11.

## 4. W3.2 write set and test command

Edit (all in plan section 6, PLAN:129): scripts/governance/iiac_activation_gate.py, scripts/governance/iiac_common.py (new helper only), scripts/governance/verify_iiac_policy_activation.py, scripts/qualification/evol_x_closure_publication_preflight.py (docstring residuals paragraph only; restore original wording via `git log -S alternates` if it existed), tests/unit/governance/test_iiac_activation_gate.py, tests/unit/qualification/test_evol_x_closure_preflight_b4.py, docs/project/maintainers/qualification/IIAC_ACT_N11_SCOPE_CORRECTION.md (this memo). verify_iiac_role_separation.py: no change. Never: IIAC_POLICY_ACTIVATION_RECORD.json, protocol .md, MATERIAL set.
Constraint: gate code may name only `verify_iiac_manifest_corpus`/`verify_iiac_manifest_artifacts` of PT-E04 modules (test_iiac_new_verifiers.py:373-376).

```
uv run pytest tests/unit/governance/test_iiac_activation_gate.py tests/unit/governance/test_iiac_negative_guards.py tests/unit/governance/test_e05_role_separation_identity.py tests/unit/governance/test_iiac_new_verifiers.py tests/unit/governance/test_lint_iiac_closure_regex.py tests/unit/governance/test_evol_x_real_repo_fresh_clone.py tests/unit/qualification/test_evol_x_closure_preflight_b4.py -q
```
Expected after W3.2 commit: all fixture tests green; the real-HEAD tests of section 1 stay red with ONLY `ACT-N11 stale audit after material governance change: <the W3.2-edited material files>` (W3.2 edits 3 of the 10 material paths). They turn green only after W3.3 (see E-2).

## 5. Session B (W3.3) input

Re-auditor must verify: diff of W3.2 against this memo; ACT-N01..N17 semantics unchanged except removal of check (2); no edit to role separation N-03; tests of section 3 present and not weakened; `product_qualification_sha` cannot be set by an implementer (phase-1 binding + manifest + operator line); real-repo suite green at phase 2.
Record fields that change (new record, two-phase per protocol L125-131): `corrective_implementation_sha` (= W3.2 head = manifest `audited_implementation_sha`, gate:649), `governance_implementation_sha` (keep 2ae1014 or set; must be ancestor, gate:546), `audit_execution_sha`, `evidence_publication_sha`, `certification_publication_sha` (!= corrective, gate:551), `session_b_*` digests/manifest path (stage `IIAC-GOV-1`, verdict exactly PASS, gate:641-648), audit report/scope/matrix/findings/handoff paths+digest, operator decision path/id/line (delegate allowed with v2 + `operator_delegation_ref`, protocol L106-109), `effective_from_sha`=`policy_activation_sha`=phase-1 commit, `notes` (lint clean), NEW `product_qualification_sha` - recommended `6d88e7e381a9254ba2290d228ff741745fff3fec` (current audit pin, IIAC_POLICY_ACTIVATION_RECORD.json:9; last product-delta rebind per notes L26 and act_n11_recovery/audit_scope.json:13-14,45), so HEAD reports the same path list as today, now as NOT_CERTIFIED.
SHA ladder as found (docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md:26-31): G2, R (RB-2 phase-2), FCS, M3, AUDIT_EXECUTION_SHA, CERTIFICATION_PUBLICATION_SHA all NOT SET; held-path freeze starts only at G2 (L26), so not active. RB-2 audits G2 (arch_freeze_program/WP12_DAG.md:121). W3.3 sets no rung. Precedent for a supplemental, non-rung rebind: current record notes (IIAC_POLICY_ACTIVATION_RECORD.json:25-26).

## 6. Risks and ESCALATION candidates (not resolved here)

- E-1 (scope/architecture): `product_qualification_sha` is a new activation-record field and changes what Session B attests. D0-2 says "product change since the audit" without naming the baseline. Options: (a) new field, absent = NOT_CERTIFIED [recommended]; (b) baseline = `audit_execution_sha` - silently certifies 240+ paths after W3.3 (R-A); (c) no positive state at all. Needs Operator confirmation within D0-2.
- E-2 (plan contradiction): W3.2 DoD expects the T25 command green (PLAN:98), but W3.2 itself edits material paths, so the real-HEAD tests stay red until W3.3. Recommend: W3.2 DoD = fixture green + real-HEAD failures limited to ACT-N11 on W3.2 files; W3.3 runs on the same wave branch before any PR; no assertion skipped.
- E-3 (ladder): confirm W3.3 is a supplemental activation (no G2/R/FCS/M3 rung, not RB-2) and does not move the RB-2 delta base; ticket out-of-scope "rebinding historical audit SHAs" (T-IGX-100-A.md:47) read as "historical manifests untouched", the new record is authorized by PLAN:99.
- E-4 (scope, minor): stale prose outside section 6 - iiac_baseline_promotion.py:5-7, pdc_x_wbs.py:1325. Recommend leave (text only); fix in a later ticket.
- R-1: EVOL-X Gate A/B may now pass at a HEAD with product changes outside EVOL-X scope; intended by D0-2, bounded by A-11/A-19.
- R-2: plans that read `--require-in-force` exit 0 as "no product delta" (e.g. agent-env/plans/pasted-content-id-f281-integrax-lazy-mitten.md:309-312) must switch to `--require-product-certified`.
- R-3: material-path count drift since 6d88e7e not re-measured (no git here); W3.2 starts with `git diff --name-only 6d88e7e HEAD -- <10 material paths>` and must find it empty, else ESCALATION.
- R-4: protocol .md is material and silent on product checks (protocol L121-131); recommend no protocol edit in W3.2.

## 7. Operator decisions (2026-12-02, within D0-2)

Operator reply in chat (English rendering): "I accept all" - for the recommendations below.
- E-1: option (a) accepted - new record field `product_qualification_sha`, absent = NOT_CERTIFIED; Session B sets it to `6d88e7e381a9254ba2290d228ff741745fff3fec`.
- E-2: W3.2 DoD = fixture tests green + real-HEAD failures limited to `ACT-N11 stale audit after material governance change` on the W3.2-edited material files; W3.3 runs on the same wave branch before any PR; no assertion skipped.
- E-3: W3.3 is a supplemental activation: sets no ladder rung (G2/R/FCS/M3), is not RB-2, does not move the RB-2 delta base; historical manifests untouched.
- E-4: stale prose in `iiac_baseline_promotion.py:5-7` and `pdc_x_wbs.py:1325` left for a later ticket.
