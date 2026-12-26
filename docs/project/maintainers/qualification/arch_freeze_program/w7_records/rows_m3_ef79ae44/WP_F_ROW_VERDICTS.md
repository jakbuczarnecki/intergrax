# AFS-W7-05-P286 WP-F row verdicts at M3 (AUD, EVOL, FRZ)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05)

Independent row audit of package WP-F. M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`. Records read at `origin/development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`. Previous verdicts of the same auditor were written at `9d91c8120c83b6de36e1d7f164f78e351ee97002` ("NEW") and are cited, not taken as evidence on their own.

Paths below: Q = `docs/project/maintainers/qualification`, AF = `Q/arch_freeze_program`.

## Shared evidence and carry-forward proofs

| Key | Content |
| --- | --- |
| C0 | `git diff --stat 75879377930b61c29c420ae3ab7aad2db47abc4e ef79ae447d -- intergrax agents applications scripts .github pyproject.toml uv.lock` is empty. `git diff --stat ef79ae447d 524805e7c0 -- intergrax agents applications scripts tests .github pyproject.toml uv.lock` is empty. |
| C1 (audit inputs) | `git diff --stat 9d91c8120c ef79ae447d` is empty for `intergrax/platform/enterprise_audit`, `tests/qualification/ent_audit_x`, the `enterprise-audit*.yml` workflows, `governance/merge_policy`, `governance/agent-control-plane`, `testing_support/change_safety`. For `.github governance scripts/governance` the only changed file is `governance/qualification/typ_ratchet_baseline.v1.json`. |
| R1 | Enterprise audit nightly run 51926915465 at headSha M3, success. Artifact report: mode FULL, certifying run, status PASS, exit 0, 0 findings, 91 planned / 91 executed / 0 skipped, `current_sha` = `audit_execution_sha` = `qualification_sha` = M3, baseline `38db01540ecb797108ae6d9a054f23205f96f675`, check manifest digest `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`, 2 stated limitations; machine report, `report.md`, `outcomes.json`, `frz_coverage.v1.json`, `vbn_domains.v1.json` present. |
| R2 | Push runs at headSha M3, all success: 51926827203 (ci-smoke, governance-fast, governance-policy-pin, adas-tests, evol-x-b4-preflight), boundary-gates 51926827229, held-path-freeze 51926827108, arch-freeze-manifest-drift 51926827145, enterprise-debt-register 51926827208. |
| R3 | ci full run 51918289595 at `b7606d2721`, success (all gate-tests shards). `git diff --stat b7606d2721 ef79ae447d -- . ':(exclude)docs'` = one file, `tests/qualification/ebh_7/_constants.py` (a replay pin constant; not an input of any row below). |
| R4 | Local runs at a detached checkout of M3 (Windows, `uv sync --extra dev-ci --extra dev-unit-cert --frozen`, `-p no:randomly`, no xdist): (a) QUAL-X freeze selection, the 36 test modules of the mandatory selection, one invocation: 612 passed, 0 failed, 0 errors, 0 skipped; all 57 mandatory collectable node ids passed; JUnit sha256 `5d56ca8206d337dedc2d464010c63f3876f1fb8ff4064a2bb25d7a1cb88694e0`. (b) `tests/qualification/evol_x`: 292 passed, 0 failed, 0 errors, 0 skipped; JUnit sha256 `0b677c0d9fdfd893324e8683ebb1c49f4952ba2890b6ced0d4310bbfcf2b2843`. (c) `tests/qualification/compat_x` (supporting family, not part of the freeze selection): **418 passed, 17 failed**, 0 skipped; JUnit sha256 `bd6b25dd3759bd12ac721dbeff1c1e799cd353967d853557cee78dca5c37cbe0`. See "compat_x is red at M3" below. |
| R5 | Manifest drift: `scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` at `524805e7c0`: "OK: the final manifests of G2 75879377... match the HEAD tree", exit 0. `scripts/gates/check_not_composed_reachability.py --closed-world`: exit 0, 8 capabilities, 20 entry symbols. `AF/manifests/FINAL_INDEX.json` `g2_commit` = G2; the four final manifests have status FINAL at provenance G2. |
| R6 | `scripts/governance/arch_freeze_ladder_check.py --require G2,R,FCS,M3`: `violations: []`. |
| R7 | Live read of the repository rulesets on 2026-12-26 (read-only): "Protect main" 20844442 active, no bypass actors, rules deletion, non_fast_forward, pull_request, required_status_checks `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; `updated_at` 2026-12-16 (unchanged since the earlier verdict). "Protect development" 26771061 active: deletion and non_fast_forward only. |

## Verdicts

| Row | Verdict | Class | Evidence | Carry-forward proof | Closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-AUD-01 (runner exists) | PASS | - | R1 (runner executed 91 of 91 checks at M3) | direct at M3 | none |
| FRZ-AUD-02 (modular, contract driven) | PASS | - | R1 (check manifest with digest); `intergrax/platform/enterprise_audit` | C1 | none |
| FRZ-AUD-03 (coverage maps) | PASS | - | R1 (`frz_coverage.v1.json`, `vbn_domains.v1.json`, 31 domains accounted) | direct at M3 | none |
| FRZ-AUD-04 (machine and human reports) | PASS | - | R1 (json and md) | direct at M3 | none |
| FRZ-AUD-05 (exact SHA) | PASS | - | R1 (three SHA fields = M3) | direct at M3 | none |
| FRZ-AUD-06 (drift comparison) | PASS | - | R1 (run compares to baseline `38db0154`) | direct at M3 | none |
| FRZ-AUD-07 (new, resolved, regressed, unchanged) | PASS | - | REGRESSED and RESOLVED: `tests/qualification/ent_audit_x` (`test_drift_regressed.py`), a step of the workflow of R1. NEW and UNCHANGED: probe `p87_probe_apply_drift` at NEW (branch `afs-w7-05-p87-class-e-runs`, `05df2017`) | C1 (identical audit code and tests) | none; LOW: no repository test asserts NEW and UNCHANGED |
| FRZ-AUD-08 (deterministic exit status) | PASS | - | R1 (exit_code 0 in the report) | C1 for the non-zero paths | none |
| FRZ-AUD-09 (full, freeze, changed-since modes) | PASS | - | R1 (FULL at M3); FREEZE run 51549507150 at NEW; CHANGED-SINCE local run recorded in `AF/w7_records/AFS_W7_05_FRZ11_AUDIT_REISSUE_RECORD.md` (at `026479a8`); mode code at M3 | C1 (mode code identical NEW to M3) for existence of the modes. No FREEZE or CHANGED-SINCE audit was executed at M3 and none is claimed | none |
| FRZ-AUD-10 (post-freeze audit policy enforceable) | PASS | - | R7 (LIVE path: required checks on `main`); R2 (`boundary-gates` and the other required checks green at M3); `AF/w7_records/AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md` (verdict LIVE) | C1 (workflows and merge policy unchanged); R7 read at audit time. `development` has no required check, as stated in R7 | none |
| FRZ-EVOL-01 | PASS | - | R4; R2 (evol-x-b4-preflight); limitation LIM-03 | run at M3 | none |
| FRZ-EVOL-02 | PASS | - | R4 | run at M3 | none |
| FRZ-EVOL-03 | PASS | - | R4 | run at M3 | none |
| FRZ-EVOL-04 | PASS | - | R4 (b). The row is evidenced by the EVOL-X gates; COMPAT-X supplies the policy. The COMPAT-X inventory pin is stale at M3 (see below) and is not cited for this PASS | run at M3 | none for the row; the stale pin is in the findings |
| FRZ-EVOL-05 | PASS | - | R4 | run at M3 | none |
| FRZ-EVOL-06 | PASS | - | R4; limitations LIM-01, LIM-03, LIM-04 | run at M3 | none |
| FRZ-EVOL-07 | PASS (scoped, LIM-05) | - | R4. LIM-05 is recorded in checklist row FRZ-EVOL-07 (`Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:286`) and in `IIAC_EVOL_X_INDEPENDENT_AUDIT_DOSSIER.md:151`: qualification-layer deploy and rollback safety only; durable-state enforcement of production `ActivationService.rollback` is not claimed (finding F-C-06, dossier line 127) | run at M3 | none |
| FRZ-EVOL-08 | PASS | - | R4; limitation LIM-02 | run at M3 | none |
| FRZ-EVOL-09 | PASS | - | R4; limitation LIM-06 | run at M3 | none |
| FRZ-EVOL-10 | PASS | - | R4; limitation LIM-07 | run at M3 | none |
| FRZ-FRZ-01 | (W8 set) | - | listed only | - | - |
| FRZ-FRZ-02 | (W8 set) | - | listed only | - | - |
| FRZ-FRZ-03 (mandatory qualification suite green) | PASS | - | R3, R2, R4 (freeze selection modules, `tests/qualification/qual_x/_p5_freeze_selection_catalog.py`). `AF/known_red_register.v1.json`: 57 rows, 38 FIXED, 13 PROVEN-ENV, 6 OUT | R3 line; C0 | none |
| FRZ-FRZ-04 (exact freeze SHA recorded) | PASS | - | `Q/ARCH_FREEZE_SHA_LADDER.md` rows FREEZE_CERTIFICATION_SHA, FCS, M3 = M3 LOCKED; R6 | direct | none (the pin is by the delegate under OD-AF-51, not ratified by the Operator; recorded as such in the ladder) |
| FRZ-FRZ-05 (contract manifest frozen) | PASS | - | `AF/manifests/contract_manifest.json`; R5 | drift check against the tree | none; LOW: whole-directory claim exclusions are broader than the items they cite (EX-D2-04, EX-D5-04, EX-D4-02, EX-D5-01, noted at the previous audit) |
| FRZ-FRZ-06 (layer manifest frozen) | PASS | - | `AF/manifests/layer_manifest.json`; R5 | drift check | none |
| FRZ-FRZ-07 (ownership manifest frozen) | PASS | - | `AF/manifests/ownership_manifest.json`; R5 | drift check | none |
| FRZ-FRZ-08 (composition manifest frozen) | PASS | - | `AF/manifests/composition_manifest.json` (FINAL, 226 composition modules, 7 strict roots); R5. The false NOT_COMPOSED marks found at `14db7353` (EX-L-04, EX-L-14) are removed: both are listed in `non_composition_not_proven`, and the manifest states neither that they are composed nor that they are not. The false HITL answer is corrected (`AF/AFS_W5_08_MANIFEST_FREEZE_RECORD.md`, "Correction (2026-12-25)"), and the shipped application host factories hand a human decision store (search of `applications/**/host/*.py` for `disable_human_decision_persistence=True` at M3: none) | C0; drift check | none for the manifest; see "Owed" item 1 |
| FRZ-FRZ-09 | (W8 set) | - | listed only | - | - |
| FRZ-FRZ-10 | (W8 set) | - | listed only | - | - |
| FRZ-FRZ-11 (ENT-AUDIT-X independently CLOSED) | PASS (scoped, as recorded) | - | checklist line 320 (IIAC PASS_SCOPED, closure W3 and W4, OD-ENT-08); `AF/w7_records/AFS_W7_05_FRZ11_AUDIT_REISSUE_RECORD.md`; R1 | C1 (audit code and tests unchanged since NEW) | none |
| FRZ-FRZ-12 (full enterprise audit green on exact freeze SHA) | PASS | - | R1; R2 | direct at M3 | none |
| FRZ-FRZ-13 | (W8 set) | - | listed only | - | - |

## compat_x is red at M3

The 17 failures are in the COMPAT-X inventory and pin gates (`versioning_r1_r3`, `versioning_r1_r5`, `event_evolution_r3_r1`, `pdc_x_p7_repin_delta`, `rp4_pin_negatives`): the current inventory has 7640 raw candidates against the accepted 7643, pinned exclusions keyed by line number (for example in `intergrax/runtime/nexus/tools/tool_loop.py`) no longer match, and the remainder fingerprint differs. The last change under `tests/qualification/compat_x` is `67d5041eea` (2026-12-24); `088c969ddf` and `8d5b8a6c83` (2026-12-25, FRZ-DEBT-03) changed `intergrax/runtime/nexus/tools` after it. I infer that the pin was not moved with those changes; I did not attribute each of the 17 failures to a commit, and I did not run the family on Linux. I found no row of `AF/known_red_register.v1.json` that covers these failures at M3 (KR-15, "COMPAT-X inventory and repin gates", is recorded FIXED). The matrix defines the FRZ-FRZ-03 suite as the QUAL-X freeze selection, which does not include `compat_x`, so the FRZ-FRZ-03 verdict does not depend on it. A row auditor who relies on COMPAT-X at M3 (for example the contract rows) should take this into account.

## Family counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE | Listed without verdict |
| --- | --- | --- | --- | --- | --- | --- |
| AUD (10) | 10 | 0 | 0 | 0 | 0 | 0 |
| EVOL (10) | 10 | 0 | 0 | 0 | 0 | 0 |
| FRZ (13) | 8 | 0 | 0 | 0 | 0 | 5 (W8 set) |
| Total (33) | 28 | 0 | 0 | 0 | 0 | 5 |

## Owed by the Operator

1. Not a condition of a row above: EX-L-04 (`intergrax/integrations/providers/vector_store`) and EX-L-14 (`intergrax/rag/graph/providers/cypher_rag_graph_store.py`) have no fail-closed non-composition gate, which the composition manifest states plan section E requires for them; I found no Operator decision that names either. The row auditor of the exclusion rows decides whether this needs a decision.
2. Ratification of the M3 pin, if wanted (the ladder records it as not ratified).
3. A disposition for the red `compat_x` gates at M3, if any row relies on them (moving the pin changes test files, so the Operator's M3 pin rules apply).

## Findings for the deferred register

- MEDIUM: `tests/qualification/compat_x` is red at `ef79ae447d` (17 failed of 435), no known-red row covers it, and no workflow runs the family (same class as DF-198 and DF-202).
- LOW: no repository test asserts the NEW and UNCHANGED drift classes of the enterprise audit.
- LOW: the workflows of R2 and R3 run neither `tests/qualification/evol_x` as a whole nor the `tests/qualification` modules of the QUAL-X freeze selection, so their result at M3 rests on local runs.
- LOW: `AF/w7_records/AFS_W7_05_M3_RUN_INDEX.md` and the Phase B run manifest hold no ENT-AUDIT FULL or FREEZE record for `ef79ae447d`.
