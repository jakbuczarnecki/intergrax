# T-IGX-043-M — ARCH-FREEZE ENT-AUDIT-X Part E (manifest consumers and wave-diff completion)

## Scope

Delivery ticket for **Part E** of master-plan node **PT-WD** / **T-IGX-043-I** sibling work (EQO W2-05 recovery: artifact was **ABSENT** on `development`). Part E lands after Parts A–D of ENT-AUDIT-X engine fixes:

- Mapped ENT manifest checks for the six FRZ families declared stage-gate-only in Part D (ruling Q-RW-04 on `arch-freeze/rw-train`; carried as documentation intent on `development`).
- Consumers of manifest check ids updated so automation references canonical ids.
- Final CHANGED-SINCE wave-diff mapping at the integrated remediation wave head (development tor: map unmapped touched modules per plan; train parity optional, no `rw-train` merge).

**Tor:** `development` only in this batch; product paths under `intergrax/platform/enterprise_audit/` are ACT-N11 sensitive when touched.

**Serialization:** zero file overlap with **T-IGX-043-C** (FC-3), **T-IGX-043-J** (PT-WF), **T-IGX-051-C** (TRUST) — merges after FC-3 regression follow-up (fala 2).

Scaffold only — no PASS, FRZ promotion, or independent-verification claim.

## Plan digest

Plan digest: 3b6deaed2ee9c34588c8500f54a88ad849c6a194d4423fe8e4ddcc1e38d3f4ef

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-043-M.md`](plans/PLAN_T-IGX-043-M.md).

## Approved

Approved: operator @ 2026-11-23T07:30:00+01:00



## Test contract

Defined in the plan (ENT-AUDIT unit suite + regression node list). Not run at scaffold time.

## Out of scope

Train-only baseline promotion (`T-AF2-ENT-BASELINE-PREFREEZE`), merge to `arch-freeze/rw-train`, FRZ promotion, FCS, TENANT 051-A, RW-PLAN-AUDIT simulation.

## Implementation record (fala 5)

| Step | Evidence |
|------|----------|
| NT-043M-S1 smoke | `pytest tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py` — **3 passed** (2026-11-21, tor `af-dev-merge`) |
| NT-043M-S2 wave-diff slice 1 | development `WAVE_DIFF_FULL_IMPACT_PREFIXES` + SSOT regen; **4 passed** (fala 6, `af-dev-043m`) |
| NT-043M-S3 wave-diff slice 2 | train-parity + residual prefixes; **8 passed** (5 unit + 3 xd_12, fala B2) |
| NT-043M-S4 wave-diff slice 3 | PDC-range fail-closed closure; **9 passed** (6 unit + 3 xd_12, fala 5B, `af-dev-043m`) |
| Part E plan section 8.4 | Operator unblock 2026-11-21; phased E0–E3 in plan; product **not started** — 043-I Part C absent on development |
| Fala 5 close verification | plan §8.3 command replay @ `e61e5136a` — **9 passed** (no manifest; next slice n/a until Part E OD) |

Part E manifest / consumer write set: **UNBLOCKED** (operator D3); implementation **BLOCKED** on 043-I Part C port (plan section 8.4 E0).

## Implementation record (Wave 06 AUTH-01)

| Step | Evidence |
|------|----------|
| E0 engine reconcile | WD FRZ attribution suite green @ development HEAD |
| E1 manifest 85→91 | Six stage-gate ENT checks in manifest JSON |
| E2 impact map | slice 4 + SSOT regen; NT-043M-S1..S4 |
| E3 consumers / R4 | `test_r4` manifest count 91; annex C alignment green |

## Lifecycle state

quality_gate — Part E E0–E3 qualified on `development` @ AF-W3-BATCH-12-14 (stale manifest guards corrected; no independent PASS).

Part E E0–E3 authorized OD-W06-AUTH-01 @ 2026-11-23

## AF-W3-BATCH-12-14 — Part E qualification & stale manifest guards (2026-11-28)

Session: `INTEGRAX | ARCH-FREEZE | W3 | ENT-FC1-WF | AF-W3-BATCH-12-14`. Write set: two `p6_impact` manifest-count tests + this checkpoint (`PRODUCT_CODE_CHANGES: NONE`; manifest **91** unchanged).

| Slice | Qualification |
|-------|----------------|
| E0 | Parts A–D on `development`; FRZ attribution / stage_gate_only / FAST / CHANGED-SINCE via ENT unit suite |
| E1 | Manifest **91**; ENT-A-AUD-01, ENT-A-CTL-01, ENT-A-DEBT-01, ENT-A-FRZ-01, ENT-A-HRN-01, ENT-A-TRC-01 — wrappers `test_wd_mapped_stage_gate_check_attribution[…]` |
| E2 | PDC mapping **5/5** green + exact-file guard green |
| E3 | Consumers on `development`; bounded ENT unit regression (no acceptance cert) |

**Stale guards:** RED `91 == 85` (exit 1, 2 failed); GREEN after `_MANIFEST_SIZE=91` + `test_manifest_still_has_exactly_91_checks` (exit 0, 2 passed). Log sha256 red `274d925d72ef71a25a044505a9fcdfd4bf09a48da71302fd621151d49bfef5fb`; green `b2b9306dbe1c80fb53c80e95050e4d5b32c072c55e58d5b655381fd9332268b9`.

**ENT unit batch:** 305 collected, **304 passed**, 1 failed (`test_run_qual_wave.py::test_acceptance_tests_not_collected_as_ent_l2` — `uv` not on Windows subprocess PATH). **Residuals:** baseline digest 85-check window; `regression_nodes_split2.txt` absent (Q2 overlap inventory only).

## AF-W3-BATCH-15-19 — ENT environment residual (2026-11-28)

Only `tests/qualification/ent_audit_x/unit/test_run_qual_wave.py::test_acceptance_tests_not_collected_as_ent_l2` was replayed: **PASSED**, execution/end SHA `69815bdcf6382b9a1111125b19cbf9534a95dcda`. The corrected session PATH exposes the existing `C:/Users/XPS/.local/bin/uv.exe` to Python subprocess (`uv 0.13.4`, explicit subprocess exit 0). No global PATH or repository/dependency change was made for recovery, and the runner repeats the same PATH prefix for subsequent processes.

Mixed residual-batch exit **1** is caused by FC1/queue nodes, not this ENT control. Log `.tmp/session/codex/af-w3-15-19/residuals/pytest.log`, SHA256 `0e8517c4c26f231d3e516b21058b957d7736b30cfcf25ea5bd171439096ab9dd`; per-node result in `residuals/results.xml`. The other 304 green ENT nodes were not rerun. The historical split2 inventory is now located at `.tmp/session/arch-freeze/w3-packet-2/043-I/regression_nodes_split2.txt`; its presence does not establish 98/98 execution. No accepted baseline, plan digest, approval or lifecycle change. Actual executor: Codex under the Operator's batch-only commit/push exception.

## ENT-WAVE-DIFF-COMPLETION-01 — PDC wave-diff residual (2026-12-01)

**Session:** `INTEGRAX | ARCH-FREEZE | W3 | ENT-WAVE-DIFF-COMPLETION-01` · start **08:57** / end **~09:05** CET · operator interventions **0**.

**Root cause (3 RED @ `a38cb4405`):** prior Tier-1 log cited `intergrax/fastapi_core/app_factory.py`; reproduction on current HEAD showed **`intergrax/runtime/decision_exposure_mapping.py`** unmapped (T-078-C, exact-file only). `app_factory.py` already mapped — not touched.

**Fix (E2):** exact-file entry in `WAVE_DIFF_FULL_IMPACT_PREFIXES`; JSON regenerated via `build_impact_map.py --emit-ssot`. Witness samples in `test_development_wave_diff_residual_modules_map_to_manifest_ids`.

**Mandatory verify:** 24 passed (§8.4 slice + PDC trio + evol_x B01–B09 + exact-file guard + three `*_exactly_91_checks` successors). Manifest **91** unchanged. X-A6-003 green.

**Historical Tier-1 node successors (not executed as 85):** `test_manifest_still_has_exactly_85_checks` → `test_manifest_still_has_exactly_91_checks` (`p6_impact_map_coverage`, `p6_impact_tier3_root_rule`); `test_the_manifest_still_has_exactly_85_checks` → `test_the_manifest_still_has_exactly_91_checks` (`p8_repair/test_r4_impact_map_classification`).
