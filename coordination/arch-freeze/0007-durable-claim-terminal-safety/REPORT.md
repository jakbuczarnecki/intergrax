# AF-0007 — Execution Report

Template version: 1.4.2.

## 1. Identity & Result
- Task / session: AF-0007 / ARCH-FREEZE / INTEGRAX | ARCH-FREEZE | AF-0007 | DURABLE-CLAIM-TERMINAL-SAFETY / Cursor Grok executor
- SPEC commit: `c9434eed5434054c9f2f23d0cc32bac60d29ac59` (SDD File Exchange v1.4.2)
- Starting SHA / tree (product baseline per SPEC): `e749f468d9237ff11243cbd2c19360a650caf331` / `38e9053485a3eda6eea52b483155995838820a1a`
- Status: PARTIAL
- Outcome: Document-store and Celery durable workers validate claimed rows against authoritative SQLite authority (including full `TaskExecutionIdentity` and principal/trace semantics) before reentry or handler work; `TERMINAL_ALREADY_RECORDED` reconciles FAILED/CANCELLED to fenced queue failure, refuses COMPLETED-without-result success fabrication, and preserves standing terminal rows.

## 2. Verification
| R/CP | Status | Witness |
| --- | --- | --- |
| R01 | PASS | `test_durable_wake_refuses_non_authoritative_claim`, `test_document_worker_refuses_non_authoritative_claim` (parameterized tamper matrix) |
| R02 | PASS | `test_durable_wake_terminal_reentry_identity_mismatch`, `test_document_worker_terminal_reentry_identity_mismatch` |
| R03 | PASS | `test_*_reconciles_unsuccessful_terminal` FAILED/CANCELLED — persisted queue FAILED, terminal fact unchanged |
| R04 | PASS | `test_*_refuses_unresolved_terminal` — no handler, no synthetic success/FAILED-for-missing-result |
| R05 | PASS | Mandatory pytest groups 1–3 (207 total) + scoped ruff |
| CP01 | PASS | Baseline `e4b5d6f7187878d5fbdf9bdae2922d5468b03ac9` + test-only overlay; RED log `.tmp/session/af-0007/cp01-red-celery.log` (exit 1, principal_id/trace_id cases) |
| CP02 | PASS | Product commit `2a9d934a92f83fa68462d7893f5cb5e90ac85ff3`; groups 1–4 exit 0 on candidate checkout |
| CP03 | PASS | Candidate tree `700676bb2bbc19e9802933258a2e648653c1b35c`; `check_file_exchange.py candidate` OK |
| CP04 | PARTIAL | Product on `origin/development`; remote CI on exact candidate not re-queried (governance-fast / evol-x residuals per roadmap) |

**Tests (executor, development @ candidate paths unchanged since `2a9d934a9`):**
1. Group 1 — exit 0, 116 passed
2. Group 2 — exit 0, 81 passed
3. Group 3 — exit 0, 10 passed
4. Scoped `ruff check`, `git diff --check`, `uv run python -m scripts.governance.igx_gov ticket` — PASS (push-fast / ci profile environment conformance)

**Mandatory separate verification agent:** independent replay on detached candidate checkout `D:\Projekty\_wt\intergrax\af-0007-verify` @ `2a9d934a9`. Session `DESKTOP-ICFD1HR-452da8c3`, request `452da8c3-8cae-4159-895b-521d1719df18`. **Verdict PASS.** Full transcript: `.tmp/session/af-0007/verifier-replay.json`.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "c9434eed5434054c9f2f23d0cc32bac60d29ac59",
  "candidate": "2a9d934a92f83fa68462d7893f5cb5e90ac85ff3",
  "tree": "700676bb2bbc19e9802933258a2e648653c1b35c",
  "executor_session": "cursor-grok-af-0007",
  "product_commits": ["2a9d934a92f83fa68462d7893f5cb5e90ac85ff3"],
  "witnesses": {
    "R01": {"status": "PASS", "exit_code": 0, "command": "pytest -k non_authoritative_claim (celery+document)", "observed": "21 passed", "evidence": "verifier-replay.json"},
    "R02": {"status": "PASS", "exit_code": 0, "command": "pytest -k terminal_reentry_identity_mismatch", "observed": "2 passed", "evidence": "verifier-replay.json"},
    "R03": {"status": "PASS", "exit_code": 0, "command": "pytest -k reconciles_unsuccessful_terminal", "observed": "4 passed", "evidence": "verifier-replay.json"},
    "R04": {"status": "PASS", "exit_code": 0, "command": "pytest -k refuses_unresolved_terminal", "observed": "2 passed", "evidence": "verifier-replay.json"},
    "R05": {"status": "PASS", "exit_code": 0, "command": "pytest groups 1-3 + ruff", "observed": "207 passed", "evidence": "verifier-replay.json"},
    "CP01": {"status": "PASS", "exit_code": 1, "command": "pytest test_durable_wake_refuses_non_authoritative_claim on baseline e4b5d6f7 + test overlay", "observed": "2 failed principal_id/trace_id (DID NOT RAISE)", "evidence": ".tmp/session/af-0007/cp01-red-celery.log"},
    "CP02": {"status": "PASS", "exit_code": 0, "evidence": "verifier-replay.json"},
    "CP03": {"status": "PASS", "exit_code": 0, "evidence": "check_file_exchange candidate OK on af-0007-verify"},
    "CP04": {"status": "PARTIAL", "observed": "product on origin/development; remote CI not re-polled"}
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "igx_gov ticket push-fast"},
    "ruff-scoped": {"status": "PASS", "exit_code": 0},
    "diff-check": {"status": "PASS"},
    "environment-conformance": {"status": "PASS", "evidence": "ci profile via igx_gov push-fast"},
    "ci-smoke": {"status": "PASS", "evidence": "push-fast smoke"},
    "governance-policy-pin": {"status": "PASS", "evidence": "push-fast"},
    "governance-fast": {"status": "NOT_RUN", "evidence": "expected-red ACT-N11 / RB-2 binding; not asserted PASS this session"},
    "evol-x-b4-preflight": {"status": "NOT_RUN", "evidence": "separately owned per SPEC predecessor"}
  },
  "verifier": {
    "session_id": "DESKTOP-ICFD1HR-452da8c3",
    "request_id": "452da8c3-8cae-4159-895b-521d1719df18",
    "result": {
      "spec_commit": "c9434eed5434054c9f2f23d0cc32bac60d29ac59",
      "candidate": "2a9d934a92f83fa68462d7893f5cb5e90ac85ff3",
      "tree": "700676bb2bbc19e9802933258a2e648653c1b35c",
      "verdict": "PASS",
      "witnesses": {
        "R01": {"status": "PASS", "exit_code": 0},
        "R02": {"status": "PASS", "exit_code": 0},
        "R03": {"status": "PASS", "exit_code": 0},
        "R04": {"status": "PASS", "exit_code": 0},
        "R05": {"status": "PASS", "exit_code": 0},
        "CP02": {"status": "PASS", "exit_code": 0},
        "CP03": {"status": "PASS", "exit_code": 0}
      }
    }
  }
}
```

Additional formal independent review/certification: N/A (scoped Package B slice; G2/FRZ/RB-2 remain separate).

## 3. Publication
- Product commits: `2a9d934a92f83fa68462d7893f5cb5e90ac85ff3` (already on `origin/development` before this report session)
- Candidate / tree: `2a9d934a92f83fa68462d7893f5cb5e90ac85ff3` / `700676bb2bbc19e9802933258a2e648653c1b35c`
- Report path: `coordination/arch-freeze/0007-durable-claim-terminal-safety/REPORT.md`
- CI on candidate SHA: not re-fetched in-session (see gates PENDING)

## 4. ROADMAP PROGRESS & Remaining Work
- Task: AF-0007 executor PARTIAL (scoped delivery + verifier PASS; CI post-gates open); Coordinator acceptance PENDING
- Predecessor AF-0006 PARTIAL residuals addressed for claim authority and terminal settlement; completed-result recovery without authoritative queue payload remains open per SPEC
- Blocker/owner/resume: NONE for scoped delivery
- Elapsed: executor verification session 2026-12-03; operator interventions: none; cost: UNKNOWN