# IIAC Session Handoff Record - ARCH-FREEZE RB-2 at G9 round

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) | Certifier, then Operator / activation delegate |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** PASS (current, Session B only; see the last section). Earlier: FAIL after the first and second replays, CONDITIONAL after the segments.
- **Policy Version:** `IIAC-2026-11-05.1`
- **Date (ISO8601):** 2026-12-28
- **Audited Implementation SHA:** `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (tree `94974dc4f2505c42326b859f217c6225c450f12a`)
- **Pin state:** G2 pinned by the delegate under OD-AF-51 (record OD-AF-99); not ratified
- **Previous audited G:** `75879377930b61c29c420ae3ab7aad2db47abc4e`
- **auditor_session_id:** `a72fedbe2adc2de34` (sub-agent; differs from the implementation session)
- **implementation_session_id:** `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` (recorded in the descriptions of PR 2357 and PR 2361)
- **certifier_session_id:** `a54e70f22dfe60e47` (sub-agent; bound by the certifier, AFS-W4-02-P389)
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
| Certification agent | worktree `agent-a54e70f22dfe60e47` | `a54e70f22dfe60e47` |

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

## Segments A and B 2026-12-28 (AFS-W4-02-P383)

- **Verdict:** CONDITIONAL. Not a PASS and not activation authority.
- Head `fc9519902616f9195cc7382af756571713f06754` (`docs/` only after G2). Segment A: 460 passed. Segment B: 3 passed. With replay 2: 1124 of 1124 reported, 1121 passed, 3 skipped, 0 failed.
- Segmented evidence, not one complete replay; runbook step 11 is not satisfied as written.
- Condition: the Operator records, naming G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, that the segmented evidence satisfies step 11, or one complete run of the single command is green.
- Consent relayed by the orchestrator (OD-AF-102, not in the repository at this head). Details: dossier section 12.

## Final verdict 2026-12-28 (AFS-W4-02-P387)

- **Verdict:** PASS on G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. It replaces the CONDITIONAL above; the earlier sections stay as history.
- Basis: the condition of F-G9-01 is met by OD-AF-103 (Operator statement naming G2, transcribed by an agent; transcript not seen by the auditor). No new test or CI run.
- Open: BLOCKER 0, CRITICAL 0, MAJOR 0, MINOR 3 (F-G9-03, F-G9-04, F-G9-06), INFO 1 (F-G9-05).
- For the certifier: segmented evidence, not one complete replay; reading limits of dossier section 9; PT-Q02 for this G2 reads NOT PASS (evidence incomplete) and AFS-W4-02 names AFS-W4-01 PASS as an input.
- Not certification and not activation authority by itself. Details: dossier section 13.
