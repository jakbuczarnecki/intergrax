# ECS-S5-18 (WB04) EXE, EVD and DIS record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-18 WB04 DES-EXE-EVD-DIS)

## Stage records
- DES: `PREREGISTRATION.md`, SHA256 `8b6efe9a4f4d2816e3b367b165d52d8594bc98bf56492f35fcd1325414ba3fc8` (`PREREGISTRATION.sha256`); committed and pushed as `4148f6b699de83fd2969cce46a72de814e1d4a7c` before any probe ran. The manifest digest equals this value.
- EXE: run revision `4148f6b699de83fd2969cce46a72de814e1d4a7c` (tree identical to `origin/development` `2409bd441f293d7c7a40f5885a7aee43c1597e66` plus the DES files only). `origin/development` moved to `edea0bf78cf44c6debd7a3cf5b716fca0181c7bf` during the run; the audited revision is the run revision above, and a pin move is handled by DRV.
- EVD: `EVD_MANIFEST.json` (commands, exit codes, output SHA256) and `logs/`.
- AUD, COR, DRV, CLS: see "Pending stubs" below.

## Deviations from the preregistration (recorded, not hidden)
1. P1 attempt 1 used the preregistered `-p no:cacheprovider`; pytest exited 4 (`Unknown config option: cache_dir`), no tests ran. Attempt 2 dropped that flag only. Oracle and file set unchanged.
2. P2a attempt 1 (preregistered flags) exited 2: `fastmcp` absent from the worktree venv, collection errors in the two security modules (oracle: `INCONCLUSIVE`, input missing). The venv was completed with `uv sync --extra dev --extra dev-ci --extra dev-unit-cert` (extras already in the lock; same environment note as the earlier WB04 run) and P2a attempt 2 ran with otherwise identical flags. The verdict uses attempt 2; attempt 1 is preserved.
3. P1-collect (`--collect-only`) was added after the fact to check the oracle clause "at least one test per file"; it changes no verdict.

## Dispositions
| Finding | Verdict | Disposition | Evidence |
|---|---|---|---|
| EQOA-A2-047 | REFUTED at the run revision | The 3 CTRL-X files (13 tests: 5 batch, 7 r1 security composition, 1 r2 security baseline) pass, exit 0, 0 failed. The hypothesis "15 Security tests fail at HEAD" does not hold at this revision. No product defect. Open item for the record owner (QUAL-X / ARCH-FREEZE): the FRZ-CTL-01 PASS wording and the historic count of 15 are not reconciled in this probe, because the original 15 tests were not enumerated from the 2026-11 recertification record. | P1-attempt2, P1-collect |
| EQOA-A7-013 | Executing evidence present; ownership record still open | Both MCP security modules plus the P5 batch run with `fastmcp` present: 42 passed, 0 skipped, exit 0. No product defect. The register rows (EDER-F-0192, EDER-D-0111) and the FRZ matrix still carry R017 as an open or deferred obligation (owner stage not closed); closing or re-wording that record is an owner action (PDC-X D6 / Operator) and is not decided here. | P2a-attempt2, P2b |
| EQOA-A5-015 | BLOCKED_EXACT | The only ENT-AUDIT run output for the PDC-X global audit (`54f1d21d5`, committed 2026-11-15T14:28) predates `584c84168` (16:20, T-IGX-041-M) and does not contain it (not an ancestor). No later run record exists. `build_impact_map --since-sha cba32d247` exits 0 and escalates to FULL (21 changed product paths map to no manifest check), so the proof needs a FULL ENT-AUDIT run, a broad Operator-mode run. Blocker: an Operator-mode FULL ENT-AUDIT run pinned to a freeze-candidate SHA; owner: ARCH-FREEZE (Operator starts it). No defect is claimed; the finding stays unproven. | P3a, P3b, P3c |

Confirmed product defects for COR: none.

## Pending stubs
- AUD: pending. An independent verifier must bind the verdict to run revision `4148f6b699de83fd2969cce46a72de814e1d4a7c`. This producer did not self-audit.
- COR: pending AUD. No confirmed defect, so no correction and no negative test is expected; N/A requires AUD concurrence. A5-015 correction = the blocked FULL run.
- DRV: pending AUD. Pin already moved (`2409bd441` -> `edea0bf78`); revalidation (re-run P1 and P2a) is due if AUD requires the current pin.
- CLS: pending AUD; area not closed.
