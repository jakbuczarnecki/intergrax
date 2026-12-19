# ECS-S5-18 (WB04) V-AUD independent verification

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15..26, ECS-S5-18 = WB04, stage AUD)
Findings: EQOA-A2-047, EQOA-A7-013, EQOA-A5-015. Auditor did not produce the run.

## Revision and inputs
- Producer PR 1492 (open at audit time), head `1881af6941171f0b1313f2964fed7e15b7eba6ff`; two commits: DES `4148f6b69...` (2026-12-10T18:37:51+01:00), EXE/EVD/DIS `1881af694...` (18:50:06 UTC+0 per GitHub).
- Audited run revision: `4148f6b699de83fd2969cce46a72de814e1d4a7c` (detached checkout in the auditor's own worktree).
- Environment: `uv sync --extra dev --extra dev-ci --extra dev-unit-cert` (same extras as the producer's valid run).
- `origin/development` at audit time: `33233cce4966b0cc3253c9a223339a72c51981ed`.

## 1. Preregistration integrity
- `sha256(PREREGISTRATION.md)` recomputed at `4148f6b69` (raw and CR-stripped) and at `1881af694`: `8b6efe9a4f4d2816e3b367b165d52d8594bc98bf56492f35fcd1325414ba3fc8`. Equals `PREREGISTRATION.sha256` and the manifest digest.
- The DES commit contains only `PREREGISTRATION.md` and `PREREGISTRATION.sha256`; the logs and manifest first appear in the later commit. Ordering holds (limit: commit timestamps are author-controlled, not independently notarised).

## 2. Re-run of preregistered probes (single run each, targeted, one pytest at a time, no `-n`)
| Probe | Command (flags as the producer's valid run) | Exit | Result | Producer |
|---|---|---|---|---|
| P1 | pytest ctrl_x batch + r1_security_composition + r2_security_baseline `-q --tb=line` | 0 | 13 passed | 13 passed, exit 0: match |
| P2a | pytest mcp_server_x p5 batch + p7_l2_security_trace + p7_l3_invoke_security `-q --tb=line -rs` | 0 | 42 passed, 0 skipped | 42 passed: match |
| P2b | `git grep -n PDC-D6-R017` over register.jsonl and FRZ matrix | 0 | EDER-F-0192 (VERIFICATION_PENDING), EDER-D-0111 (STALE_SNAPSHOT_REVERIFY, "await MCP-SERVER-X P8"), FRZ-SEC-04 and FRZ-TEN-11 | match |
| P3a | `git show --name-only --format= 584c84168` | 0 | 16 lines of output | match (16 paths) |
| P3c | `git log --oneline cba32d247..HEAD -- .../PDC-X/global/ecap` | 0 | only `54f1d21d5` | match |
| P3b | not re-run (heavy impact map; result is escalation to FULL, which is Operator-mode) | n/a | producer exit 0 accepted as recorded | not independently reproduced |
| Extra X1 | pytest the four `tests/unit/runtime/security` files that hold the 15 historic failures `-q --tb=line -p no:xdist` | 0 | 46 passed (all 15 named node ids exist and are inside) | not in producer's run |

P1 dropped `-p no:cacheprovider` (deviation 1): benign. The flag was an invalid invocation (exit 4, no tests ran); the oracle and file set were unchanged and attempt 1 is preserved. P2a re-run after `uv sync` (deviation 2): benign and recorded. The first attempt gave `INCONCLUSIVE` by the preregistered rule (fastmcp missing = missing input), the extras are in the lock, the flags are otherwise identical, and the auditor reproduced 42 passed / 0 skipped in the same environment. The pre-registered rule still gives `INCONCLUSIVE` for attempt 1; the verdict correctly rests on attempt 2.

## 3. Per-finding verdict

### EQOA-A2-047 - verdict: CONFIRMED_SCOPED (the producer's REFUTED needs a corrected basis)
- Original text: "CTRL-X FRZ-CTL-01 is PASS while 15 Security qualification tests fail at HEAD and are deferred to QUAL-X" (FINDINGS_REGISTER.md line 75; FINDINGS.jsonl).
- Source of the 15: `CTRL_X_RECERTIFICATION` (R2-D, Q1-B, "15 stale Security qualification tests = QUAL-X") and `test_ctrl_x_r2_security_baseline.py::CTRL_X_SECURITY_FAILURE_MATRIX`, which lists 15 node ids in `tests/unit/runtime/security/` (test_p0_safety_7 x1, test_p0_safety_8 x6, test_sec_ent x6, test_sec_planes_evol x2).
- The producer's P1 does not test them. The only r2 test in P1 (`test_r2_sec_baseline_matrix_covers_fifteen_failures`) is a static assertion on a literal table (`len == 15`, all rows "FAIL"); it never executes the 15 tests. So the producer's statement that "the hypothesis does not hold" rests on a probe that cannot detect the defect, and the producer's own note that the 15 were not enumerated is correct. P1 alone is not a valid refutation.
- Auditor's reconciliation (extra probe X1): the four files holding the 15 historic failures run green at the run revision (46 passed, exit 0); all 15 node ids are present (grep of the 15 function names: 15 matches in the 4 files). The hypothesis "the 15 security tests still fail" is therefore refuted at the run revision, by evidence the producer did not collect.
- Residual: `test_r2_sec_baseline_matrix_covers_fifteen_failures` still asserts every row is `FAIL` / `PRE-EXISTING TEST DEBT`, which is now stale against reality, and the recertification text (Q1-B "remaining blockers = 0 with 15 failing owned by QUAL-X") has no update record. That is a documentation and stale-assertion item for QUAL-X / ARCH-FREEZE, not a product defect. No negative test is required; COR is a record fix (N/A with this evidence plus a note on the stale baseline matrix). Whether FRZ-CTL-01 "PASS" was justified at the historic time is not re-judged here.

### EQOA-A7-013 - verdict: CONFIRMED_SCOPED
- Original closure condition (register EDER-F-0192): R017 "assigned to a named audit step (bounded run of the two MCP security modules with fastmcp present) or recorded as accepted scoped limitation under MCP-SERVER-X; FRZ-SEC-04 / FRZ-TEN-11 impact stated".
- Executing evidence: reproduced, 42 passed, 0 skipped, exit 0 with fastmcp present, at the run revision. The "no executing owner" part of the finding is closed as to execution (the unbroken green run satisfies the bounded-run half of the closure condition).
- Still open (owner action, not decided here): EDER-F-0192 stays VERIFICATION_PENDING, EDER-D-0111 still says "await MCP-SERVER-X P8", and the FRZ-SEC-04 / FRZ-TEN-11 impact statement is not made. This matches the producer. Scope limit: the 3 files prove those test modules pass; the auditor did not re-assess whether the modules cover every R017 exposure aspect.

### EQOA-A5-015 - verdict: CONFIRMED_SCOPED (BLOCKED_EXACT, upheld)
- Original text: "ENT-AUDIT FULL certifying run predates 14 security-adjacent product paths merged by T-IGX-041-M; no later run record found".
- Auditor facts: `584c84168` committed 2026-11-15T16:20:45+01:00; the only run output in `.../PDC-X/global/ecap` since `cba32d247` is `54f1d21d5` (2026-11-15T14:28:56+01:00); `git merge-base --is-ancestor 584c84168 54f1d21d5` exits 1 (not an ancestor), so the run does not contain that commit. A search of `origin/development` log for "ent-audit" since 2026-11-15 finds tooling commits only (impact map, wrapper gates, ECAP executable), no run record (limit: searched the ecap path and commit subjects, not every directory).
- Blocker names exact missing input and owner: an Operator-mode FULL ENT-AUDIT run pinned to a freeze-candidate SHA; owner ARCH-FREEZE (Operator starts it). Producer's escalation of `build_impact_map --since-sha` to FULL is plausible but not re-run. The FULL audit was not run by the auditor (Operator-mode). No defect claimed; finding stays unproven.

## 4. Overall verdict: CONFIRMED_SCOPED
- Producer dispositions stand as to results (exit codes and counts reproduce exactly), with one correction: A2-047 REFUTED is valid only on the auditor's X1 evidence, not on P1.
- Confirmed product defects: none.

## 5. Needs by stage
- COR: A2-047: record correction (QUAL-X / ARCH-FREEZE): cite X1, reconcile the stale `FAIL` baseline matrix assertion and the FRZ-CTL-01 wording; N/A for code. A7-013: owner (PDC-X D6 / Operator) to close or reword EDER-F-0192 / EDER-D-0111 using the 42-pass run, and state FRZ-SEC-04 / FRZ-TEN-11 impact. A5-015: remains blocked on the Operator-mode FULL ENT-AUDIT run; fold X1 into the producer's manifest as an addendum when PR 1492 merges.
- DRV: `git diff --stat 4148f6b69 origin/development (33233cce4)` over `tests/qualification/control_planes/ctrl_x`, `tests/qualification/mcp_server_x`, `tests/unit/runtime/security`, `intergrax/runtime/security`, `intergrax/applications/_shared/application_security_wiring.py`, `intergrax/mcp` is empty (no change). Transitive import changes were not diffed, so DRV re-runs P1, P2a and X1 only if the pin moves again in other product paths. A5-015 needs a fresh FULL run at the new pin anyway.
- CLS: area WB04 can close for A2-047 and A7-013 once the record fixes land; A5-015 blocks full closure until the FULL run exists (or the Operator accepts a scoped limitation).
