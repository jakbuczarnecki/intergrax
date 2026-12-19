# AF-0006 — Execution Report

Template version: 1.4.2.

## 1. Identity & Result
- Task / session: AF-0006 / ARCH-FREEZE / INTEGRAX | ARCH-FREEZE | AF-0006 | DURABLE-EXECUTION-IDENTITY-BINDING / Cursor Composer executor
- SPEC commit: `d75c104311f9ebf37a8986ac5e21c490214f5b4d` (SDD File Exchange v1.4.2)
- Starting SHA / tree: `4c57a3930adb92f19070c5e65acbbc6272c7b019` / `aa170a62ccbf2a0577e4923c3df087202c7a5e99`
- Status: PARTIAL
- Outcome: Celery durable wake and DocumentStore colocated worker now seed and compare transport bootstrap identity against the row’s full `TaskExecutionIdentity`, refuse conflicting or tampered claims before reentry/handler, and honor lifecycle active attempt A2 while preserving bootstrap A1 mapping.

## 2. Verification
| R/CP | Status | Witness |
| --- | --- | --- |
| R01 | PASS | `test_durable_wake_preserves_carried_canonical_identity` — handler ids match row; duplicate wake does not re-invoke |
| R02 | PASS | Parameterized conflict refusal Celery + doc worker; exact pre-seeded mapping control |
| R03 | PASS | Claim tamper overlays (incl. missing full identity on carried row) — no handler / no success |
| R04 | PASS | `test_*_uses_active_attempt_for_carried_identity` — handler sees A2; persisted bootstrap A1 unchanged |
| R05 | PASS | `test_document_worker_preserves_carried_canonical_identity` |
| CP01 | NOT_RUN | Formal RED witness on pre-fix product not captured in this session (verifier) |
| CP02 | PASS | Implementation + pytest groups 1–3 (136 tests) |
| CP03 | PASS | Product commit `e169e7d815270e39e64cd550de7a599a3298e25a` tree `9b19e3d628c21c8c0e790bae25f5eaa3e5f558a5` |
| CP04 | PARTIAL | Product pushed to `origin/development`; remote governance-fast / evol-x not asserted PASS (expected-red residuals per SPEC) |

**Tests (executor, published candidate tree):**
1. Group 1 — exit 0, 87 passed
2. Group 2 — exit 0, 39 passed
3. Group 3 — exit 0, 10 passed
4. `ruff check` (scoped), `git diff --check`, `uv run python -m scripts.governance.igx_gov ticket` — PASS

**Mandatory separate verification agent:** launched via `cursor-agent.cmd` (composer-2.5). Session `58b3aa3e-0eb7-4b89-86bb-5a56b8268f17`, request `f7e9d213-e20d-42d4-8076-458baa49d185`. **Overall PARTIAL** (R01–R05 PASS; CP01 NOT_RUN; CP04 PARTIAL). Local stdout: `.tmp/session/af-0006/verifier-agent.json` (worktree checkout).

| R/CP ID | Verifier result | Observation |
| --- | --- | --- |
| R01–R05 | PASS | Independent pytest groups 1–3 + targeted tests on candidate tree |
| CP01 | NOT_RUN | No RED artifact |
| CP02–CP03 | PASS | Groups + candidate helper consistency |
| CP04 | PARTIAL | No REPORT at verify time; remote CI not observed |

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "d75c104311f9ebf37a8986ac5e21c490214f5b4d",
  "candidate": "e169e7d815270e39e64cd550de7a599a3298e25a",
  "tree": "9b19e3d628c21c8c0e790bae25f5eaa3e5f558a5",
  "executor_session": "cursor-composer-af-0006",
  "product_commits": ["e169e7d815270e39e64cd550de7a599a3298e25a"],
  "witnesses": {
    "R01": {"status": "PASS", "exit_code": 0, "observed": "carried identity preserved on Celery wake"},
    "R02": {"status": "PASS", "exit_code": 0, "observed": "conflicting bootstrap refused both adapters"},
    "R03": {"status": "PASS", "exit_code": 0, "observed": "tampered claim refused"},
    "R04": {"status": "PASS", "exit_code": 0, "observed": "active attempt A2 with A1 mapping"},
    "R05": {"status": "PASS", "exit_code": 0, "observed": "document worker carried contract"},
    "CP01": {"status": "NOT_RUN", "observed": "RED witness not recorded"},
    "CP02": {"status": "PASS", "exit_code": 0},
    "CP03": {"status": "PASS", "exit_code": 0},
    "CP04": {"status": "PARTIAL", "observed": "product published; CI reds out of scope"}
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "pre-push push-fast PASS"},
    "ruff-scoped": {"status": "PASS", "exit_code": 0},
    "environment-conformance": {"status": "PASS"},
    "ci-smoke": {"status": "PASS", "evidence": "push-fast smoke"},
    "governance-fast": {"status": "NOT_RUN", "observed": "expected-red ACT-N11 per SPEC"},
    "evol-x-b4-preflight": {"status": "NOT_RUN", "observed": "out of scope residual"}
  },
  "verifier": {
    "session_id": "58b3aa3e-0eb7-4b89-86bb-5a56b8268f17",
    "request_id": "f7e9d213-e20d-42d4-8076-458baa49d185",
    "result": {
      "verdict": "PARTIAL",
      "candidate": "d284fe34072ddeef37ed985c4e1c22384be1baa4",
      "tree": "9b19e3d628c21c8c0e790bae25f5eaa3e5f558a5"
    }
  }
}
```

Additional formal independent review/certification: N/A (scoped Package B slice).

Definition of Done: **PARTIAL** — product and R01–R05 evidence on published tree; verifier PARTIAL blocks COMPLETE; no FRZ/G2 claim.

## 3. Publication
- Product: `e169e7d815270e39e64cd550de7a599a3298e25a` / tree `9b19e3d628c21c8c0e790bae25f5eaa3e5f558a5` on `origin/development` (Ref: `governance/tickets/T-IGX-076-A.md`)
- Report path: `coordination/arch-freeze/0006-durable-execution-identity-binding/REPORT.md` (this file, report-only follow-up commit)

## 4. Remaining Work & Metrics
- **Owner / resume:** Operator or Architect — capture CP01 RED artifact if COMPLETE closure required; monitor remote CI (governance-fast, evol-x) without waiving SPEC residuals.
- Formal roadmap (G2, FRZ, RB-2): OPEN.
- Elapsed: single executor session (implementation + gates + publish).