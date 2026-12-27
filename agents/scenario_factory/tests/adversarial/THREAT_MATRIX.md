# SFS-W2-10 adversarial threat matrix

Tests are written, not run. This file claims no qualification result.
Findings F2 to F6 are addressed in code; their tests have not been run.
`adv/` is this folder; `../x` is the component suite already holding the case.

| Threat family | Test | Requirement / threat |
|---|---|---|
| Injection in discovery answers into the specification | adv/test_discovery_attacks.py; ../discovery | REQ-SFX-029, T-R2-01 |
| Injection in uploaded documents | adv/test_intake_attacks.py (scope only) | REQ-SFX-029 |
| Upload malware, archive bombs, traversal | ../intake | T-R2-07 |
| Secrets hidden in uploads | adv/test_intake_attacks.py (F4, F5) | REQ-SFX-030 |
| Secrets in errors and logs | adv/test_service_attacks.py (F6) | REQ-SFX-030 |
| Secrets in immutable records | adv/test_jobs_attacks.py (F2) | REQ-SFX-030 |
| Cross-tenant and cross-workspace access | adv/test_intake_attacks.py; ../persistence, ../jobs, ../execution, ../evaluation, ../services | REQ-SFX-027, T-R2-04 |
| Model budget abuse | adv/test_discovery_attacks.py (F3); ../intake limits, ../execution budget | REQ-SFX-034 |
| Unsafe retry and replay | adv/test_jobs_attacks.py; ../jobs, ../engineering/agentic | REQ-SFX-032 |
| Approval forgery and replay | adv/test_execution_attacks.py, adv/test_jobs_attacks.py | REQ-SFX-028, T-R2-02 (approval part) |
| Self-approval | ../blueprint, ../engineering/agentic | REQ-SFX-028 |
| Tampered digests and trees | adv/test_execution_attacks.py (F1); ../persistence, ../evaluation, ../safety | REQ-SFX-031 |
| Egress from an L2 run | ../execution, ../safety (no platform enforcement test) | REQ-SFX-031, T-R2-06 |
| Self-certified sandbox success | ../evaluation | T-R2-05 |

## Open

| Family | Why open |
|---|---|
| Delegation grant against execution and jobs, revoked grant on an in-flight job | SFS-W3-04: the grant component (../autonomy) is not wired to a run path (T-R2-02 grant part, T-R2-08, REQ-R2-017) |
| HTTP and MCP doors (authentication, workspace reconciliation) | SFS-W2-09 |
| Budget bypass through parallel candidates | ../candidates holds component cases; no cross-component attack written (T-R2-03) |
| Injection in retrieved text | no retrieval component in the scenario factory |
| Injected text reaching a live model | needs a live model; not a deterministic test |
| Real malware engine, semgrep, pip-audit | not available; scanner is a test double |
| Currency cost cap | the platform run budget has none |
