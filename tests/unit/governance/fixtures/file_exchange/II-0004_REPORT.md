# II-0004 — Execution Report

Template version: 1.4.2.

## 1. Identity & Result
- Task / session: II-0004 / INTEGRAX | INTELLIGENCE | II-0004 | MEMORY-DURABILITY-VERSION-BINDING / composer executor.
- Specification commit: fb52be2fdbe0467761b9d505bf4e58c708982be7.
- Starting SHA / tree (product baseline per SPEC): c9434eed5434054c9f2f23d0cc32bac60d29ac59 / (pre-package-C version-binding parent).
- Status: PARTIAL
- Functional outcome: Session and organization admission now reject restart-reopen durability evidence when the returned record’s `provider_version` does not exactly match the resolved built-in identity (including None semantics), even if a test registry returns FOUND. Existing provider ID, capability, backing, topology, and refusal reason codes preserved.

## 2. Verification
- R01: PASS — `test_sqlite_session_rejects_mismatched_returned_durability_version` raises `SESSION_STORAGE_NOT_DURABLE`; candidate `c53e535535ffe48f0611bc574399e93844371b55` / tree `6fa3a4a91bc89ac368b7cea721a5a54ff3c7abd4`; RED replay DID NOT RAISE (see CP01).
- R02: PASS — `test_sqlite_organization_rejects_mismatched_returned_durability_version` raises `ORG_STORE_NOT_DURABLE`; same candidate.
- R03: PASS — parametrized helper + backing mismatch nodes (7); focused selection 9 passed; RED had 3 version-binding failures + 2 integration refusals missing.
- R04: PASS — adjacent bundle 64 passed (executor + check_file_exchange focused run).
- R05: PARTIAL — local gates mostly PASS on candidate; independent verifier shell FAIL; remote Regression gate on product commit in_progress at report write.
- CP01: PASS — RED replay commit `e01b909a9b5e41e5d2e9bd7b30e216ac7253cf67` / tree `042749e7abb16b4fde70595c7976299eb74f0ea1` (parent + tests-only); `5 failed, 4 passed, exit 1` — evidence `.tmp/session/II-0004/red-focused-pytest.log`.
- CP02: PASS — production fix in `_durability_evidence_identity_matches`; GREEN witnesses; single product commit on development (no duplicate edit).
- CP03: PARTIAL — product already on `origin/development` (`c53e53553`); `igx_gov ticket` smoke PASS at candidate; GitHub Regression gate run `46818098802` `in_progress` on `c53e53553`; `git diff --check` locally reports CRLF trailing-whitespace noise on Windows (not re-checked on CI).

| R/CP ID | Verifier result | Independent command/observation | Finding |
| --- | --- | --- | --- |
| R01 | PARTIAL | Static test review; GREEN NOT_RUN in verifier session | Executor GREEN PASS |
| R02 | PARTIAL | Same | Executor GREEN PASS |
| R03 | PARTIAL | Param table reviewed | Executor 9/9 PASS |
| R04 | NOT_RUN | 64-bundle not run in verifier | Executor 64 PASS |
| R05 | FAIL | Shell rejected; candidate HEAD not confirmed | Executor evidence recorded |
| CP01 | PASS | RED log read | Consistent with SPEC |
| CP02 | PARTIAL | Code review PASS; pytest NOT_RUN | Executor GREEN PASS |
| CP03 | NOT_RUN | Remote CI | Pending run 46818098802 |

- Mandatory separate verification agent: independent-quality-auditor / composer-2.5 / cursor-agent; session_id `259623f0-a513-40e0-bb96-423304785d90`; request_id `465923f3-de2c-4993-b4a3-c99663d333c7`; SPEC `fb52be2f…`; candidate `c53e53553` / `6fa3a4a9…`; overall verdict **FAIL** (shell capability); static version-semantics **PASS**. Full envelope: `.tmp/session/II-0004/verifier-agent.json` + executor-captured cursor-agent stdout.
- Verifier receipt provenance: handoff `.tmp/session/II-0004/verifier-handoff.md` (local-only).
- Definition of Done: implementation and publication on development PASS; mandatory independent PASS on scoped commands NOT met; mandatory candidate CI not complete → **PARTIAL**.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "fb52be2fdbe0467761b9d505bf4e58c708982be7",
  "candidate": "c53e535535ffe48f0611bc574399e93844371b55",
  "tree": "6fa3a4a91bc89ac368b7cea721a5a54ff3c7abd4",
  "executor_session": "composer-II-0004-executor",
  "product_commits": ["c53e535535ffe48f0611bc574399e93844371b55"],
  "witnesses": {
    "R01": {"status": "PASS", "command": "check_file_exchange run + focused pytest -k rejects_mismatched_returned_durability_version", "exit_code": 0, "observed": "SESSION_STORAGE_NOT_DURABLE on version skew", "evidence": "executor GREEN"},
    "R02": {"status": "PASS", "command": "same bundle org node", "exit_code": 0, "observed": "ORG_STORE_NOT_DURABLE", "evidence": "executor GREEN"},
    "R03": {"status": "PASS", "command": "focused pytest 9 nodes", "exit_code": 0, "observed": "9 passed", "evidence": "executor + candidate helper"},
    "R04": {"status": "PASS", "command": "6-file pytest bundle", "exit_code": 0, "observed": "64 passed", "evidence": "executor"},
    "CP01": {"status": "PASS", "command": "RED replay e01b909a9 pytest selection", "exit_code": 1, "observed": "5 failed 4 passed", "evidence": ".tmp/session/II-0004/red-focused-pytest.log"}
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "igx_gov ticket smoke exit 0 at c53e53553"},
    "ci-smoke": {"status": "PASS", "evidence": "local igx_gov ci-smoke job"},
    "regression-remote": {"status": "PENDING", "evidence": "GitHub run 46818098802 in_progress on c53e53553"}
  },
  "verifier": {
    "session_id": "259623f0-a513-40e0-bb96-423304785d90",
    "request_id": "465923f3-de2c-4993-b4a3-c99663d333c7",
    "result": {"verdict": "FAIL", "candidate": "c53e535535ffe48f0611bc574399e93844371b55", "tree": "6fa3a4a91bc89ac368b7cea721a5a54ff3c7abd4", "resume_predicate": "re-run handoff commands 1-5 with shell access"}
  }
}
```

## 3. Publication
- Product commit: `c53e535535ffe48f0611bc574399e93844371b55` / tree `6fa3a4a91bc89ac368b7cea721a5a54ff3c7abd4`; target `development`; verified present on `origin/development` (prior push; no new product commit in this session).
- Report target: `development` / `coordination/intelligence/0004-memory-durability-version-binding/REPORT.md`

## 4. Remaining Work & Metrics
- Blocker/owner/resume: (1) Re-dispatch independent verifier with working shell on pinned `c53e53553`; (2) Regression gate run `46818098802` must complete green for COMPLETE closeout; owner CI/oversight.
- Preserve II-0003 PARTIAL posture on external CI; no gate waiver.
- Formal Foundation G / W1 remain NOT_AUTHORIZED per SPEC.
- Elapsed: ~2h wall including ci-smoke; operator interventions: none (path-only handoff).