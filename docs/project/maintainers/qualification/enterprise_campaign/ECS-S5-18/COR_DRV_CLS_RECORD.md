# ECS-S5-18 (WB04) COR, DRV and CLS record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-18 WB04 COR-DRV-CLS)

Run revision: `4148f6b699de83fd2969cce46a72de814e1d4a7c`. Independent verdict: [`V_AUD_INDEPENDENT_VERIFICATION.md`](V_AUD_INDEPENDENT_VERIFICATION.md), overall CONFIRMED_SCOPED. Producer record: [`DISPOSITION_RECORD.md`](DISPOSITION_RECORD.md). `PREREGISTRATION.md` is unchanged.

## COR
Confirmed product defects: none. No product change was made.

| Finding | Correction | Status |
|---|---|---|
| EQOA-A2-047 | Record-level only. The verifier's probe X1 (four files holding the 15 historic failures: 46 passed, exit 0, 15 node ids present) refutes "15 Security tests still fail". The producer's REFUTED stands on X1, not on P1. | Basis corrected here. Residual edits are BLOCKED_EXACT (below). |
| EQOA-A7-013 | Execution half closed by the 42-passed, 0-skipped run (P2a-attempt2, P2b). The ownership records are not decided here. | BLOCKED_EXACT (owner PDC-X D6 / Operator). |
| EQOA-A5-015 | Needs a FULL ENT-AUDIT run; not run (Operator-mode). | BLOCKED_EXACT (owner ARCH-FREEZE). |

### Exact blockers (not edited by this instance)
1. A2-047, stale assertion. Location: `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py` (`CTRL_X_SECURITY_FAILURE_MATRIX`, 15 rows with status `FAIL` / classification `PRE-EXISTING TEST DEBT`; test `test_r2_sec_baseline_matrix_covers_fifteen_failures`). It is a test file under `tests/`, not a campaign qualification record, and the instance scope is record-level only, so it was not edited. Owner: QUAL-X / ARCH-FREEZE. Change needed: reword the matrix status to "historic failures, now passing (X1: 46 passed at `4148f6b69`)" or retire the all-FAIL assertion, as its own change with a test run.
2. A2-047, FRZ-CTL-01 wording. Locations: `docs/project/maintainers/qualification/CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md` (Q1-B "HEAD re-run 15/15 fail ... remaining security-test CTRL-X blockers = 0"; row "15 stale Security qualification tests | QUAL-X") and the FRZ-CTL-01 PASS rows in `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, `ARCH_FREEZE_REQUIREMENT_TRACE.md`. These are ARCH-FREEZE-owned, frozen acceptance records, not records of this campaign. Owner: ARCH-FREEZE. Change needed: add an update note that the 15 tests pass at `4148f6b69` (X1) and that the "15 failing" statement is historic. Whether the historic PASS was justified is not re-judged.
3. A7-013. Owner PDC-X D6 / Operator: close or reword EDER-F-0192 (VERIFICATION_PENDING) and EDER-D-0111 ("await MCP-SERVER-X P8") using the 42-pass run, and state the FRZ-SEC-04 / FRZ-TEN-11 impact. Scope limit: the modules passing does not show they cover every R017 exposure aspect.
4. A5-015. Missing input: an Operator-mode FULL ENT-AUDIT run pinned to a freeze-candidate SHA. Owner: ARCH-FREEZE (Operator starts it). Not run here.

Negative tests: no corrected product defect, so none is due.

## DRV
Command: `git diff --stat 4148f6b69 origin/development -- tests/qualification/control_planes/ctrl_x tests/qualification/mcp_server_x tests/unit/runtime/security intergrax/runtime/security intergrax/applications/_shared/application_security_wiring.py intergrax/mcp`, with `origin/development` = `207f7bf2e`. Result: empty, exit 0. No drift over the probed paths; probes P1, P2a and X1 were not re-run.

Limit: four other product files changed since the run revision (`intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/runtime/architecture/golden_dataset_admission.py`, `intergrax/runtime/events/schema_guard.py`). A grep found no direct reference to them in the probed paths or test dirs. Transitive imports were not traced. A5-015 needs a fresh FULL run at its own pin regardless.

## CLS
### Per-finding final disposition
| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A2-047 | REFUTED at the run revision on X1 evidence. No product defect. Record corrections are BLOCKED_EXACT (blockers 1, 2). | [verifier section 3](V_AUD_INDEPENDENT_VERIFICATION.md), [producer](DISPOSITION_RECORD.md) |
| EQOA-A7-013 | Executing evidence present (42 passed). Ownership close or reword is BLOCKED_EXACT (blocker 3). | [verifier](V_AUD_INDEPENDENT_VERIFICATION.md), [producer](DISPOSITION_RECORD.md) |
| EQOA-A5-015 | BLOCKED_EXACT, upheld (blocker 4). No defect claimed. | [verifier](V_AUD_INDEPENDENT_VERIFICATION.md), [producer](DISPOSITION_RECORD.md) |

### Eight stages
| Stage | Status | Record |
|---|---|---|
| DES | done | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, commit `4148f6b69` before any probe |
| EXE | done | `DISPOSITION_RECORD.md`, `logs/` |
| EVD | done | `EVD_MANIFEST.json` |
| DIS | done | `DISPOSITION_RECORD.md` |
| AUD | done, CONFIRMED_SCOPED, bound to `4148f6b69` | `V_AUD_INDEPENDENT_VERIFICATION.md` |
| COR | done at record level; owner edits BLOCKED_EXACT | this file |
| DRV | done, no drift over probed paths | this file |
| CLS | done | this file |

### Instance acceptance
Criteria: eight stages recorded (met); preregistration hash predates the run (met); every routed finding has a disposition or an exact blocker (met: A2-047 refuted, A7-013 and A5-015 with exact blockers); independent verdict bound to the run revision (met); negative tests for each corrected defect (met, none due).

Acceptance of this instance is met. The WB04 area is not fully closed: A5-015 waits on the FULL ENT-AUDIT run, and the record edits in blockers 1 to 3 wait on their owners.
