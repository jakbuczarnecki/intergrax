# Preparation read at the candidate head of repair package 2 (not a verdict)

## 1. Header and status

- Item: AFS-W7-05-P174. Package WP-F (AUD, EVOL, FRZ).
- Head read: S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548`.
- Earlier result used for comparison: my verdict file and its Leg 2 section, at `9d91c8120c83b6de36e1d7f164f78e351ee97002` (N). I made no read at the G2 in force (`f8085e40f474460bf00fa8cc0357d539f4cecd53`), so "result at G2" below means the result at N.
- This read counts for nothing until a verdict at a pinned M3. No row status changes. Repair package 2 (PR 2317) is not merged or pinned, and a further repair set is expected to move the head again, so a fact named here can still join it.
- Not counted against S: generated manifests, their README, the held-path freeze file and the ladder state (the pin step regenerates them), and fingerprint pins that name old content of changed production files.

## 2. Rows not rated PASS earlier

| Row | Fact label | Still true at S | File and line | Closing action | Held path |
| --- | --- | --- | --- | --- | --- |
| FRZ-FRZ-04 | SHA ladder names an older candidate | yes | `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md:12-14,29` (`026479a835588a281517cf302e390e6770b725bc`) | The M3 pin step records M3, IMPLEMENTATION_SHA, FREEZE_CERTIFICATION_SHA and TEST_EXECUTION_SHA for the pinned SHA | no |

FRZ-FRZ-04 at S: NOT DETERMINABLE, class P (no M3 candidate exists to record). FRZ-AUD-07 was re-rated PASS in Leg 2 and its audit product and tests are unchanged.

## 3. Rows and the delta N..S

### 3.1 Untouched rows

| Row | Line |
| --- | --- |
| FRZ-AUD-01 to FRZ-AUD-10 (each) | untouched: `intergrax/platform/enterprise_audit`, `tests/qualification/ent_audit_x` and `.github` are unchanged; in `governance/` only the typing ratchet baseline counts moved down. The CI audit runs these rows cite must be repeated at M3 |
| FRZ-FRZ-11 | untouched: the closure records and the audit product are unchanged |
| FRZ-FRZ-01, 02, 09, 10, 13 | W8 set, no result |

### 3.2 Touched rows

| Row | At N | At S (preparation) | Places read | Reason | Confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-EVOL-01 to 03 (each) | PASS | WOULD PASS | `testing_support/change_safety`, `tests/qualification/evol_x` (both unchanged) | Only the product tree read by the real-inventory arms moved | needs run `evol_x` at M3 |
| FRZ-EVOL-04 | PASS | WOULD PASS | as above; `tests/qualification/compat_x` (two files changed) | `compat_x` at S: 435 tests, 0 failures, 0 errors, 0 skipped | needs run `evol_x` and `compat_x` at M3; depends on the open Operator point on `intergrax/integrations/contracts/document_parser.py` |
| FRZ-EVOL-05 to 10 (each) | PASS | WOULD PASS | as for EVOL-01 | as for EVOL-01; limitations LIM-01..07 as recorded before | needs run `evol_x` at M3 |
| FRZ-FRZ-03 | PASS | WOULD PASS | freeze selection, Dimension A catalog; own runs of section 5 | All 44 mandatory nodes under `tests/qualification` and the `ebh_2a` module passed by name. 13 mandatory `tests/unit` nodes were not run by me | all 57 nodes and the full gate green at M3 (see section 4, note 1) |
| FRZ-FRZ-05 | PASS | WOULD PASS | contract manifest generated at S (868 modules, 6 planned moves, 10 claim exclusions, 4 unmarked Operator decisions) | Generation succeeds with the changed drift script | regenerate at the pin, drift check green; depends on open Operator points on contracts (CTR-04) |
| FRZ-FRZ-06 | PASS | WOULD PASS | layer manifest generated at S (R1 0, R2 0, R4 0, open decision LAYER-OPEN-1) | R4 now excludes the `intergrax.integrations.contracts` leaves, which closes my earlier LOW note | regenerate at the pin, drift check and `boundary-gates` green |
| FRZ-FRZ-07 | PASS | WOULD PASS | ownership manifest generated at S | One path with `exists_at_baseline: false` remains (`intergrax/agents/persistence/*sqlite*`), now annotated | regenerate at the pin, drift check green |
| FRZ-FRZ-08 | PASS | WOULD FAIL, MEDIUM | composition manifest generated at S and the items below | A false composition mark (below) | - |
| FRZ-FRZ-12 | PASS | NOT DETERMINABLE, class E | no FULL or FREEZE audit run exists at S | needs run FULL and FREEZE enterprise audit and `boundary-gates` at M3 | as stated |

FRZ-FRZ-08, finding. Cause key: `composition-manifest-false-not-composed-mark`. This fact was already true at N; my earlier PASS missed it, and the delta does not change it.

- The generated composition manifest marks `intergrax/runtime/long_running/scheduler.py` `NOT_COMPOSED` (entry EX-L-10, gate PENDING).
- Shipped hosts compose that file. `intergrax/applications/_shared/harness_host_auxiliary_wiring.py:57,74` calls the wiring with `enabled` defaulting to true, `intergrax/runtime/long_running/wiring.py:121` constructs `LongRunningScheduler`, and `applications/dispute_sim_application/host/settings.py:58` and `applications/legal_application/host/settings.py:67` default `include_scheduler` to true.
- `docs/project/maintainers/qualification/PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:174` ("Facts at M3") says recurrence is composed opt-in in the canonical host and reachable by configuration. The generator takes the mark from the Table A row (line 48) and not from that section.
- The manifest's own definition also requires a fail-closed gate for a `NOT_COMPOSED` mark, or the word PENDING. EX-L-04, EX-L-10 and EX-L-14 are PENDING. PENDING alone is stated honestly and I do not fail the row on it; the failure rests on the EX-L-10 mark, which states a composition fact that is not so.
- Smallest closing action: the manifest stops marking `scheduler.py` `NOT_COMPOSED` and states the opt-in composition, through `scripts/maintenance/check_arch_freeze_manifest_drift.py` (held path: yes). Amending the Table A disposition instead is not a held path but changes a recorded disposition, which may need the Operator.
- Completeness: the list is not proven complete. I compared only EX-L-10 with host wiring; the truth of the other ten `NOT_COMPOSED` marks, including EX-L-04 and EX-L-14, was not verified, and I did not run `scripts/gates/check_not_composed_reachability.py`.

## 4. Pins the rows depend on, and notes

- Manifest binding to the G2 commit (FRZ-FRZ-05 to 08): moves at the pin.
- Accepted audit baseline `38db01540ecb797108ae6d9a054f23205f96f675` and the check manifest digest (FRZ-AUD-06, FRZ-FRZ-12): audit product unchanged.
- `compat_x` pins (FRZ-EVOL-04): green at S.
- `tests/qualification/roadmap_replay_x/_afs_w7_05_final_pkg_prod_delta.py:350` still names the renamed redrive contract path; no row of this package cites it.
- Note 1: CI `ci full` run 51717038298 at S is red in `gate-governance-tier` and `gate-governance-wiring` (all test shards succeeded). The known cause is the getattr gate `scripts/maintenance/check_harness_no_getattr.py` naming `tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py:390`; it is assigned to the further repair set. The gate script is not a node of the freeze selection, but M3 needs the full gate green.
- Rows outside this package that the delta is expected to disturb (inferred from the changed files, not read): the contract and layer families (new `intergrax/integrations` modules, the redrive binding move), rows resting on the typing ratchet baselines, on the observability tool package and on the `scripts/docs` generators.

## 5. Own runs at S

Detached temporary worktree at S, locked environment, no xdist, one process at a time.

| Run | Tests | Failures, errors, skipped | JUnit sha256 |
| --- | --- | --- | --- |
| Dimension A qualification directories and `ebh_2a` (9 runs: 13, 58, 41, 16, 78, 93, 32, 36, 19) | 386 | 0 | `f4fbd0b1...`, `50da9de5...`, `c6ae5e03...`, `6bd13f50...`, `06303f89...`, `bc86ae02...`, `a79833c3...`, `0f37ad32...`, `6c466ae3...` |
| `tests/qualification/compat_x` | 435 | 0 | `ad10c2913231d378ca3d35953d1a45d76dea34a82e2aade0f15300e58b92b5a8` |

`evol_x` was not run.

## 6. Limits

- No run of the drift check, the enterprise audit, the gates or `evol_x` at S; manifests were generated into a temporary directory and read in part.
- "Unchanged" rests on the path diff N..S, not on a re-read of every unchanged file.
- Nothing is rated around an unanswered Operator point; dependencies are named in the rows.
