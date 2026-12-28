# IIAC Session Handoff Record - ARCH-FREEZE RB-2 at G9 round

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) | Certifier, then Operator / activation delegate |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** FAIL (no PASS: replay incomplete, one unidentified failure; see the findings JSON)
- **Policy Version:** `IIAC-2026-11-05.1`
- **Date (ISO8601):** 2026-12-28
- **Audited Implementation SHA:** `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (tree `94974dc4f2505c42326b859f217c6225c450f12a`)
- **Pin state:** G2 pinned by the delegate under OD-AF-51 (record OD-AF-99); not ratified
- **Previous audited G:** `75879377930b61c29c420ae3ab7aad2db47abc4e`
- **auditor_session_id:** `a72fedbe2adc2de34` (sub-agent; differs from the implementation session)
- **implementation_session_id:** `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` (recorded in the descriptions of PR 2357 and PR 2361)
- **certifier_session_id:** ________
- **activation delegate:** to be named in the OD record; must differ from the certifier and every implementer session

## Operator attestation

- [ ] New chat opened for the independent auditor (not a continuation of the implementer chat)
- [ ] Roles loaded from `governance/agent-control-plane/role_registry.yaml`
- [ ] Scoped read/write surfaces: `audit_scope.json`

## Session links

| Role | Chat / worktree ID | Agent ID |
|------|-------------------|----------|
| Implementer | `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` | not recorded |
| Independent auditor | worktree `agent-a72fedbe2adc2de34` | `a72fedbe2adc2de34` |
| Certification agent | not assigned | |

## Limitations

- The replay did not complete (exit 124 at 2400 s) and one test failed without being identified. A certifier cannot rely on this round for a green replay; a new run needs a longer limit and new authority.
- The auditor was launched by the orchestrator session. Commits carry no session ids, so which session produced which commit cannot be verified from the repository; assurance level `process_enforced`.
- The Operator's consent to the replay is relayed by the launching brief; OD-AF-100 is not in the repository at the replay head.
- PT-Q02 for this G2 is a draft without a verdict; the runbook order (step 10 before 11) was not met.
- Section 9 of the dossier lists what was not verified.

## Operator signature line

`Approved handoff: operator @ ________________`

## Second replay 2026-12-28 (AFS-W4-02-P381)

- **Verdict:** FAIL. The text above records the first replay and stays as history.
- Replay head `886c25762a32ae13bf083ad886615fc153e47075` (`docs/` only after G2); exit 124 at 7200 s; 661 of 1124 reported: 658 passed, 0 failed, 3 skipped; 463 not reported; no JUnit.
- Consent relayed by the orchestrator (OD-AF-101, not in the repository at the replay head).
- The first replay's failed result 222 passed after `ollama` was installed (environment miss by inference).
- A certifier cannot rely on either replay for a complete green run. Details: dossier section 11.
