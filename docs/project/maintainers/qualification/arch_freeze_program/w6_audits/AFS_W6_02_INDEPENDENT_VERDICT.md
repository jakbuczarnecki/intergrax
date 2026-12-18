# AFS-W6-02 independent verdict: Campaign B independent audit (BA)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (Stage W6, AFS-W6-02)

| Field | Value |
| --- | --- |
| Item | AFS-W6-02 (legacy ref PT-BA), depends on AFS-W6-01 |
| Auditor session | `local_11da1461-1388-444e-977b-5f04f703d652` |
| Omega pin (replays) | `42c33f636371eb84c6ec15ae4e6c3a29d8505401` (product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`) |
| Read pin (documents, runner, sweeps) | origin/development `f9a7d0ac4a33abc709288cccd02518782d6e506f` |
| Inputs | `campaign_b/CAMPAIGN_B_OMEGA_CHARTER.md`, `campaign_b/campaign_b_omega_manifest.v1.json` (sha256 `266253dfbd7e3e339e69c2c47780ed976caaff2675af80266f9824416d02c178`), `campaign_b/RUN_SET_OMEGA_AFS_W6_01.md`, `campaign_b/RUN_SET_LIGHT_AFS_W6_01.md`, `campaign_b/omega_evidence/heavy/`, runner `tests/qualification/campaign_b_omega/run_campaign_b_omega.py` |
| **Verdict** | **PASS WITH CONDITIONS** |

All `campaign_b/` paths are under `docs/project/maintainers/qualification/enterprise_quality_oversight/`.

## 1. Independence

This session did not plan, implement, execute or sign AFS-W6-01 or any Campaign B run, manifest, charter or run set. It read them, re-ran commands in its own worktrees and wrote this verdict. Earlier in Stage W6 it audited other items (AFS-W6-03/04/05/06/08); none of them is an input here.

## 2. Audit preregistration (written before any audit run)

Session file `.tmp/session/audit-w6-02/PREREG.md`, sha256 `1998c15e2b129d2f97ac9ad78fa5ad9ecd5c1cd0c8693212a7b3aeb43f1f5870`, written 2026-12-18T12:31+01:00. Content in short:

- A. 11 cheap B-1 waves at the pin, expected as in the light record: W00, W01, W02, W04, W06 exit 0; W03 242 passed; W05 exit 0 with 14 skipped; W10 64; W12 48; W15 37 passed; W18 exit 1 STALE (DF-035).
- B. Heavy sample W13 (1 passed) and W08 (4 passed), plus a digest check of all six committed heavy logs.
- C. Red-first: count registry rows with `baseline_red`; replay two rows at the commit where the test landed alone (NT-06 at `1941a42c1`, NT-11 at `8bead01d02`); a row is confirmed when it is red there and green at the pin.
- D. Decision rule:
  - PASS: everything reproduced and red-first evidenced for all rows.
  - PASS WITH CONDITIONS: reproduced and preregistration order holds, but known open items remain.
  - FAIL: an unexplained reproduction mismatch, or a preregistration made after the runs it governs.

## 3. Preregistration check (scope 1)

| Commit | Time (+01:00) | Content |
| --- | --- | --- |
| `82beac0065` | 2026-12-17 22:12:50 | charter + manifest preregistered (manifest sha256 `bf4d42b2...01cc`) |
| `17cae05833` | 2026-12-17 22:16:16 | manifest change: ` -p no:cacheprovider` dropped from every pytest command (sha256 `7122f661...177a`); runner and tests added |
| `52eb717c69` | 2026-12-17 22:18:01 | first omega run set recorded (light + sweeps) |
| `a62e92ee6d` | 2026-12-17 22:33:13 | relocation of manifest and runner |
| `fb01d69800` (#2168) | 2026-12-17 22:41:25 | squash merge to development |
| `870bb4d30b` (#2176) | 2026-12-18 11:27:21 | heavy results W07/W08/W11/W13/W14/W25 |

Findings:

- Manifest and charter were committed before every omega run they govern. The prerequisite commits are kept on `origin/afs-w6-01/omega`; development holds only the squash merge.
- The two later manifest edits are mechanical, and the auditor checked both by diff:
  - The `82beac0065` manifest minus ` -p no:cacheprovider` is byte-equal to `17cae05833`.
  - The `17cae05833` manifest with the runner path rewritten is byte-equal to the development manifest.
  - The charter's stated digests match (`7122f661...` before, `266253df...` after relocation).
- The cacheprovider edit happened after preregistration but before any run. The charter mentions it ("plus the cacheprovider correction") without a digest of the original manifest. Observation, not a defect.
- The light results cited as `PASS@18f8c0f` (`RUN_SET_LIGHT_AFS_W6_01.md`, #2159, 16:44) were produced before the omega preregistration (22:12). They are therefore not omega runs governed by the manifest. Section 4 replays them at the pin after preregistration, which cures this for the B-1 light waves.
- Runner and manifest test at the read pin: `tests/unit/campaign_b/test_campaign_b_omega_manifest.py` 5 passed.

## 4. Full replay of the 11 cheap B-1 waves (scope 2)

Setup:

- Detached worktree `_wt/intergrax/audit-w6-02-omega` at the pin.
- `uv sync --frozen --extra dev-ci --extra dev-ci-rag --extra mcp`.
- Each manifest command ran once, sequentially, in its own process, with `uv run --no-sync python` and `--basetemp .tmp/pt/audit-w6-02/<case>`.
- The sha256 values are over the combined output.

| Wave | Case | Expected | Audit result | Log sha256 | Status |
| --- | --- | --- | --- | --- | --- |
| W00 | R00 | exit 0 | exit 0 | `9c974b84...39f4` | REPRODUCED |
| W01 | R01a | exit 0 | exit 0, `CHECK3_STRUCTURE_GREEN=YES` | `2b7a63bf...8e89` | REPRODUCED |
| W02 | R01b | exit 0 | exit 0, OK | `3f038c45...7e1d` | REPRODUCED |
| W03 | R02 | 242 passed | 242 passed | `994c7508...d734` | REPRODUCED |
| W04 | R03 | exit 0 | exit 0, `strict_pass: true`, `execution_sha` = pin | `08940fa3...ae28e` | REPRODUCED |
| W05 | R04 | exit 0, 14 skipped | exit 0, **14 passed**, 0 skipped | `80f3c6b0...c5a` | REPRODUCED, stronger (see below) |
| W06 | R05 | exit 0 | exit 0, 12 files, 0 matches | `3f741ffc...234e` | REPRODUCED |
| W10 | R09 | 64 passed | 64 passed | `128c80be...daa3` | REPRODUCED |
| W12 | R11 | 48 passed | 48 passed | `7ee34653...152c` | REPRODUCED |
| W15 | R14 | 37 passed | 37 passed | `0a999151...70f0` | REPRODUCED |
| W18 | R17 | exit 1 STALE | exit 1, `STALE` | `69869d5a...c434` | REPRODUCED (known FAIL, DF-035) |

W05 / R04: the probe pack `pp_ten.py` has an autouse fixture that skips every probe when `intergrax` is not imported from a `/_wt/` worktree. The 14 skips in the light record are explained by that guard. Run from a worktree, all 14 probes pass, so R04 is now certifying at the pin.

Result: 10 of 11 waves pass at the pin. W18 fails as known: the F10 normative matrix is STALE (DF-035, deferred, not repaired).

## 5. Sampled heavy replay (scope 3)

The sample was run in the same worktree and environment. Neither wave is gated by `IGX_OPERATOR_HEAVY_TESTS` or Docker.

| Wave | Case | Executor (#2176) | Audit | Audit log sha256 | Status |
| --- | --- | --- | --- | --- | --- |
| W13 | R12 | 1 passed | 1 passed | `005af673...aafc` | REPRODUCED |
| W08 | R07 | 4 passed | 4 passed | `af1ec6d4...2ce2c` | REPRODUCED |

Digests of the committed heavy logs were recomputed and are equal to `RUN_SET_OMEGA_AFS_W6_01.md` and `summary.txt`:

| Log | sha256 (16) | Last line |
| --- | --- | --- |
| W07 | `249bd1fb2f9e5609` | 92 passed |
| W08 | `2f66381226bb4ca5` | 4 passed |
| W11 | `329db2d22bf46130` | 58 passed |
| W13 | `f69c15645ccf3589` | 1 passed |
| W14 | `edea630ab609eac8` | 39 passed |
| W25 | `25c96721c0462b92` | `exit0=12 nonzero=0` |

The logs themselves carry no SHA. Their binding to the pin rests on the executor's statement, and the two replays above corroborate it.

NOT RUN by this audit (heavy or Operator-mode; commands as in the manifest, `python` → `uv run python`, at the pin):

- W07 R06, W11 R10, W14 R13: pytest commands of the manifest (local Operator-mode runs).
- W25 R25: `python -I scripts/qualification/campaign_b_w2_alpha/scripts/r25_impact12.py .tmp/pt/w601o/r25-out`.
- W09 R08, W16 R15, W17 R16: CI profile `pt_b01` at the pin; not run by anyone at the pin (executor: NOT RUN).
- W28 S03: CI profile `pt_b02` at the pin; not run by anyone at the pin.

## 6. W19: EBH-7 L3 replay (run 50285553151)

The runner precheck `run_campaign_b_omega.py --wave W19` at the read pin gave exit 0 (precheck only, no dispatch).

GitHub run 50285553151 (`ci ebh7_p3_l3 @ bcb445293091656b47c22d6589b23398c0c23666`, branch `qual/ebh7-replay-g2`, head `2624fcc056e7`):

- Completed with conclusion **failure**.
- Job `ebh7-p03-l3-qualification`: `8 failed, 749 passed, 9 skipped` in 240 s; JUnit summary 766 tests, errors 0.
- Every failure traces to the same cause: `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md is stale` / `B6-F10 BLOCKED ... C5-REPORT-COMPUTED`, and the closure-audit gates that consume it (G09 open findings B6-F09 / B6-F10, closure audit matrix out of sync).
- This is the same defect as W18 (DF-035).

W19 verdict: **FAIL**, attributed to DF-035. No new defect class.

## 7. Red-first check of NT-01..16 (scope 4)

The registry is `tests/unit/campaign_b/_pt_t01_matrix.py`: 18 rows (NT-01..NT-16 with NT-04a/b and NT-15e), 17 ACTIVE and 1 CONDITIONAL (NT-08, owned by PT-WD).

- C1, registry:
  - The field `baseline_red` exists but is empty in **18 of 18 rows**, so red-first is not recorded in the registry.
  - `continuation/W6_CAMPAIGN_PREP_CHECKLIST.md` row W6C-A3 ("NT-01..16 red-first") is still unchecked.
  - The specification's Q3 red-first contract applies to product remediation (AFS-W3-24 settled the 12 OP-B rows by RED_AT_PREFIX in `RW_PLAN.md`). Those rows use other NT ids and do not cover NT-01..16.
- C2, replay samples. Each sample ran in its own detached worktree at the commit where the test landed without a fix, with the same extras:

| Row | Node | Commit | Result there | At the pin | Status |
| --- | --- | --- | --- | --- | --- |
| NT-06 (A4-007) | `tests/unit/applications/test_a4007_caller_import_refusal.py` | `1941a42c1d89` (test-only) | **8 failed** by assertion (`assert ['zz_synth_t2.agent'] == []`), 5 passed; log sha256 `fae3a432...475c` | 13 passed | **RED-FIRST CONFIRMED** |
| NT-11 (A8-020) | `tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py` | `8bead01d02b2` (test-only) | 5 passed, 0 failed; log sha256 `972d3f47...6adb` | 7 passed | **NOT CONFIRMED**: green when it landed, so a guard test rather than red-first (later commits added 2 tests) |

- Executor's current state: the tracked-negative suite gave 3 failed / 115 passed at `18f8c0f` (DF-036, not repaired). It is heavy (about 16 min) and was not re-run here. Command:
  `uv run python -m pytest tests/unit/campaign_b/test_pt_t01_matrix_registry.py tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py tests/unit/campaign_b/test_pt_t01_tracked_negatives.py -q --tb=line`.

Red-first verdict: **NOT EVIDENCED for NT-01..16 as a set**.

- 1 of 2 sampled rows is confirmed red-first (NT-06).
- 1 sampled row was never red (NT-11).
- 16 rows are not verified, and the registry records no red baseline for any row.

## 8. Open W6-01 items

| Item | Audit check | Verdict |
| --- | --- | --- |
| A6-006 (W29) | Manifest `excluded` entry and charter both cite the Operator ruling of 2026-12-17 (delegated, vendor keys, R-W6-01-A6); the run set marks it EXCLUDED, not counted as PASS | **ACCEPTED AS EXCLUDED**: correctly scoped out; it is not evidence, and the semantic behaviour of A6-006 stays unqualified by Campaign B |
| FS-1..FS-6 (W30..W35) | Runner re-run at the read pin: all exit 0, rows 39/37/41/45/30/33, 0 problems. Independent count: 225 `\| FRZ-` rows in the specification, all with 6 cells, 26 families (sums equal the manifest), 225/225 with an AFS task, 225/225 FRZ ids present as exact tokens in `ARCH_FREEZE_REQUIREMENT_TRACE.md` | **PASS (structural only)**. Limits: the expected counts were set by the same parser; the runner's trace check is a substring match (the auditor's exact-token check closes that gap); a sweep says nothing about product behaviour (DC-1) |
| R04 (W05) skips | Replayed in a worktree: 14 passed, 0 skipped | **CLOSED**: certifying at the pin; the earlier skips were the worktree guard |
| R24 (W24) skips | B-2 wave, replayed as a check: exit 1, `2 failed, 6 passed, 2 skipped`, log sha256 `5c7aee05...a667`. Failures: `LangChainOllamaAdapter requires the optional extra 'llm-langchain-ollama'`; skips: `could not import 'google.genai'` | **NOT CERTIFYING**: the result depends on optional extras the preregistration does not fix. The executor (6 passed, 4 skipped) and the audit see different outcomes. Not a product defect |

## 9. Verdict

**PASS WITH CONDITIONS.**

- Preregistration order holds.
- 10 of 11 cheap B-1 waves reproduce at the pin, R04 now with certifying passes. The 11th (W18) reproduces its known FAIL.
- Both heavy samples reproduce, and all six committed heavy digests match.
- The family sweeps reproduce and survive an independent structural count.

Conditions (each blocks a full Campaign B PASS, none is new product breakage):

1. DF-035: W18 R17 and W19 (run 50285553151, 8 failed) fail on the stale EBH-7 F10 normative matrix.
2. DF-036: the tracked-negative suite has 3 red (executor record; not re-run).
3. Heavy waves W09, W16, W17 (`pt_b01`) and W28 (`pt_b02`) have no run at the pin. W07, W11, W14 and W25 rest on executor logs, not audit replays.
4. Red-first of NT-01..16 is not evidenced (section 7).
5. R24 is environment-dependent and not certifying.

## 10. DF candidates (not fixed; acceptance first)

- DFC-W6-02-1 (MEDIUM): NT-01..16 have no recorded red baseline (`baseline_red` empty in 18/18 rows; W6C-A3 open). The NT-11 sample was green when it landed. Red-first needs either per-row evidence or an explicit ruling.
- DFC-W6-02-2 (LOW): the manifest does not fix the optional extras per wave. R24 changes outcome with `llm-langchain-ollama` / `google-genai`, and R04 changes outcome with the checkout location (`/_wt/` guard). Executor and auditor results therefore differ for the same command at the same product tree.
- DFC-W6-02-3 (LOW): heavy evidence logs carry no SHA or environment header, so their pin binding is by statement only.
- DFC-W6-02-4 (LOW): the B-1 light results in `RUN_SET_OMEGA_AFS_W6_01.md` are cited from runs made before the omega preregistration, at `18f8c0f`. This audit's replay at the pin supersedes them for W00..W06, W10, W12, W15, W18.

## 11. Commands (reproduction)

```text
git worktree add --detach <wt> 42c33f636371eb84c6ec15ae4e6c3a29d8505401
uv sync --frozen --extra dev-ci --extra dev-ci-rag --extra mcp
uv run --no-sync python <manifest command> (basetemp .tmp/pt/audit-w6-02/<case>)   # W00..W06, W10, W12, W15, W18, W13, W08, W24
uv run --no-sync python tests/qualification/campaign_b_omega/run_campaign_b_omega.py --wave W30..W35|W19   # at the read pin
git worktree add --detach <wt> 1941a42c1d  ;  ... pytest tests/unit/applications/test_a4007_caller_import_refusal.py
git worktree add --detach <wt> 8bead01d02  ;  ... pytest tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py
gh run view 50285553151 --log
```
