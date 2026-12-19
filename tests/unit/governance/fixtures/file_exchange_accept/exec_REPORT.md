# X-0001 - Execution Report

Template version: 1.5.

## 1. Identity & Result
- Status: {STATUS}

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "{SPEC_COMMIT}",
  "candidate": "{CAND}",
  "tree": "{TREE}",
  "executor_session": "test",
  "product_commits": [],
  "witnesses": {
    "R01": {"status": "PASS", "command": "pytest -q", "exit_code": 0, "observed": "3 passed", "evidence": "local run"}
  },
  "verifier": {
    "session_id": "verifier-test",
    "request_id": "req-test",
    "result": {
      "verdict": "PASS",
      "spec_commit": "{SPEC_COMMIT}",
      "candidate": "{CAND}",
      "tree": "{TREE}",
      "witnesses": {
        "R01": {"status": "PASS", "command": "pytest -q", "exit_code": 0, "observed": "3 passed", "evidence": "verifier replay"}
      }
    }
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "igx_gov ticket exit 0"},
    "file-exchange-ci": {"status": "PENDING"}
  }
}
```
