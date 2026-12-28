# IIAC certifier record - ARCH-FREEZE RB-2 at G9 round (AFS-W4-02-P389, runbook step 12)

| Field | Value |
| --- | --- |
| Role | certification-governance-agent |
| certifier_session_id | `a54e70f22dfe60e47` (sub-agent, worktree `agent-a54e70f22dfe60e47`) |
| Specification | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8a, 1.8b phase C, AFS-W4-02) |
| Stage, policy | IIAC-GOV-1, IIAC-2026-11-05.1 |
| Audited G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (tree `94974dc4f2505c42326b859f217c6225c450f12a`) |
| Prior audited G | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Head read | `14172bf64cfb24a3e7c6005d33649a62a9f47800` (differs from G2 under `docs/` only) |
| Verdict certified | entry 1: CONDITIONAL; **current: PASS** (entry 2 at the end) |

Entry 1 below is kept as written; its COND-1 is closed and its manifest is superseded by entry 2.

This certifier authored none of the audited changes and is not the Session B auditor, the PT-Q02 auditor or the activation delegate. This record activates nothing and states no OD-AF-12 decision.

## Ruling

The Session B round holds: nothing found in it prevents certification of the audit itself. The RB-2 certification cannot be a PASS yet, because one required input is missing.

**COND-1 (open).** AFS-W4-01 (PT-Q02) must read PASS for this G2. It reads **NOT PASS** (`arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md`, section 12: R17 and PT-V04 red without an Operator disposition).

### Why PT-Q02 blocks this certification and is not only a later gate

- Specification 1.8b phase C gives the binding sequence G2, then PT-Q02, then RB-2 (which names the certifier and the activation delegate), then R.
- AFS-W4-02 names `AFS-W4-01 PASS` as an evidence input. The dependency is `soft:`, so preparation and the Session B audit were lawful before it. Final acceptance still needs the evidence (specification, task block fields).
- Runbook g9 orders step 10 before steps 11 and 12 and names PT-Q02 as the AFS-W4-02 evidence input. OD-AF-103 disposes of step 11 only; no decision disposes of this order.
- The g8 certifier checked PT-Q02 PASS before certifying.
- `iiac_activation_gate.py` does not read PT-Q02. A PASS manifest would therefore be enough at the gate while the input is open. A CONDITIONAL manifest is refused (ACT-N05).

What COND-1 does not mean: it is no finding against the product or the Session B round. PT-Q02 reports 0 blocking findings.

### What closes it

PT-Q02 is re-ruled PASS for this G2 by its auditor (section 12.4 of that report gives the two paths; the recommended one is an Operator decision naming G2 that accepts R17 and PT-V04 as red until the M3 re-pin), or the Operator records, naming G2, that RB-2 may proceed without it. Then a certifier records a new dated entry and issues the manifest with verdict PASS. No new audit and no new replay are needed for this condition while G2 and the tree outside `docs/` are unchanged.

## Checks

1. Binding: OK. The G2 tree equals the value above; the prior G is an ancestor of G2; G2 is an ancestor of the head read; `git diff` G2..head outside `docs/` is empty.
2. Scope: OK. Own recomputation over `intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml`, `uv.lock`: 55 files, +957/-140 (50 modified, 5 added), equal to `audited_write_set` in both directions; 14 non-merge commits.
3. Authority paths: OK. No change since the prior G under `scripts`, `agents`, `.github`, `pyproject.toml`, `uv.lock` or `intergrax/core/plugins`. A pattern search of added lines in `intergrax` and `applications` (lint and type suppressions, `verify=False`, `shell=True`, broad except, tier imports) found 12 `noqa` lines and nothing else, as the dossier states.
4. Test matrix: OK. 41 files; 36 are exactly the `test_*.py` files added or modified since the prior G under `tests` and `applications/*/tests`, 5 are the IIAC replay.
5. Replay evidence: agrees with the dossier. Read in the auditor's worktree (`.tmp/proof/`, not committed):

| Run | Task record | Result checked | Log sha256 |
| --- | --- | --- | --- |
| replay 1 | timeout, exit 124, 2400.5 s | 658 progress marks, one F at 222, skips 69, 267, 271 | `c1c5ea4c6dc14689ebd495ded11c8c54e68ad015b472fbf5b2df81b806c3fd95` |
| replay 2 | timeout, exit 124, 7201.0 s | 661 marks, 0 F, 0 E, skips 69, 267, 271 | `8bba11abe9a4261328a5f70e1f44c26c9e0c5658e6d4d5d04b101a6a6e61c546` |
| segment A | success, exit 0, 543.5 s | 460 passed | `fe135119fa742bc041bdf7419c36d5abb9f1ec4dc424ac138ad75dd609f3f21b` |
| segment B | success, exit 0, 1387.0 s | 3 passed | `124a9a154461b5daa727d369118d504b458327f8b5791c903ae2a4ec39076d30` |

JUnit of A (460 cases, sha256 `e2e8f6d42f1e1e32378ae2c3e2a50a8fb71bfe18d32ce32e63c8bcce0b5f8434`) and B (3 cases, sha256 `6ab630c5165faee7ccf8305a9909b438a8ef44143e5702702232edaaaadb4ba4`) equal collected nodes 665-1124 and 662-664 by class and name, in order (collection: 1124 distinct nodes). The union is 1124 nodes: 1121 passed, 3 skipped. Both replay heads differ from G2 under `docs/` only. The task records hold no head SHA; the heads are the auditor's statement.

6. Step 11: not met as written. Accepted by the Operator for this G2 in OD-AF-103, which names the SHA. Read in the repository; transcript not seen.
7. Findings: OK. Final counts 0 BLOCKER, 0 CRITICAL, 0 MAJOR, 3 MINOR (F-G9-03, F-G9-04, F-G9-06), 1 INFO (F-G9-05). The dossier, the handoff record and the `final_ruling` block agree. The top-level `counts` (MAJOR 2) and proof P3 (FAIL) of the findings JSON record the first replay and were not updated; the file is taken as it is.
8. `audit_scope.json` still carries a `DRAFT` notice. Its content was checked under points 2 and 4; the file is not edited.
9. Known-red register: no row of class EXPECTED-RED-UNTIL, hence none for AFS-W4-02. Green KR-08 nodes at a post-rebind SHA are not verified: no rebind exists.
10. Role separation: distinct identifiers, see the limits below.

## Independence limits

- The auditor `a72fedbe2adc2de34` and this certifier are separate sub-agents with separate contexts. Both were launched by one desktop session.
- In this certifier's environment the host session id is `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`, the value recorded as `implementation_session_id`. The CLI session id is `c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, the value that pin and decision records name as campaign orchestrator session and pin delegate (`local_c1bf33ea-...`). The two recorded identifiers therefore belong to one session. Earlier rounds disclosed the launcher as pin delegate, not this equality.
- The separation that holds is between sub-agent identities, at the `process_enforced` level. The activation delegate must not be that session under either identifier.
- Commits carry no session ids.

## Auditor artifacts taken over (in place, sha256)

- Dossier `c31376717e7b95020d81ced5229e208f02c079cd9fafed7196e72b9ee11036da`
- Findings `d0b72970206b9ebff7c0ae5d1684c011523ea82cb9478a346e32cb5d57693967`
- audit_scope.json `8ce2b387cb996d3aafc7c310f27bdab6d1621c829a8b9277c8c114321d6434de`
- test_matrix.txt `21a17eb05fb3f82c9117ad8c300a93b779f1eeec178a066b0a095304d7d88c96`
- Handoff record `36fa5205ad7f86747dfbbe2f47821a69e55471f3812de31cfd9ad64d71efedce` as taken over. The certifier bound its own id in two lines (`certifier_session_id` and the session table). After: `e11a8653b81ef5bef1abedd90c5b3df54077cd5afaa51bf0ad36e3c14923da76`.

The evidence tree is `-text` in `.gitattributes`; these files hold no CR bytes.

## Manifest and verifiers (own runs)

`<M>` = `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g9/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G9.json`, sha256 `0bece9c7daaf8754affe43f95eeacd8ab506d9c03f89ec6b47c009338dcd8505`.

- `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo .` : exit 0, `verify_iiac_audit_manifest: PASS`.
- `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo .` : exit 0, `verify_iiac_role_separation: PASS`.
- A validator PASS means the manifest is well formed and the identifiers differ. It does not turn the CONDITIONAL verdict into a PASS. Audited and audit execution SHAs are equal, so the product write-surface diff was not exercised; neither validator binds digests to file bytes.
- `verify_iiac_manifest_artifacts.py` and the activation gate were not run; nothing is claimed for them.

## Limits

- The certifier ran no tests, dispatched no CI and did not re-audit the product.
- G2 is not ratified by the Operator (OD-AF-99; runbook step 13 is optional).
- Steps 13 to 18 are not performed. The record sets no ARCH-FREEZE ladder rung.

## Entry 2, 2026-12-28 (AFS-W4-02-P392): PASS

Same certifier (`a54e70f22dfe60e47`). Head read: `c28f5bfeeb88a0712cf6e643e621bbcddf7e3047`. **Verdict certified: PASS.** COND-1 is closed. This replaces the verdict of entry 1; it activates nothing and states no OD-AF-12 decision.

### COND-1, checked

| Test | Result |
| --- | --- |
| PT-Q02 verdict for this G2 | PASS, not conditional, 0 blocking findings (`PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md`, section 13; PR 2380) |
| By its auditor | section 13.5: same auditor as sections 1 to 12, a sub-agent other than this certifier |
| Operator disposition | OD-AF-104 (PR 2379) names the full G2 SHA and covers R17 and PT-V04. Own check of session transcript `c1bf33ea`: the closing question with that SHA at 2026-12-28T19:51:07Z, then a human-origin message `Opcja A` at 19:51:12Z |
| Tree | `git diff --name-only <G2> <head> -- . ':!docs'` empty |

This is the first path named under "What closes it" in entry 1.

### What the PASS rests on, and what it does not say

- R17 and PT-V04 are **not green**. They are accepted red for PT-Q02 only, for this G2 only; OD-AF-104 gives no tolerance at M3. Seven more PT-Q02 rows are accepted by OD-AF-101 without a run or demonstration.
- The KR-09 row and its JSON twin still say FIXED; section 2c of `KNOWN_RED_REGISTER.md` records the recurrence. KR-09 is no row of class EXPECTED-RED-UNTIL for AFS-W4-02.
- Order: runbook g9 puts step 10 before step 11. PT-Q02 reads PASS only after the replay and after entry 1. It is in place before this certification. The replay does not consume the PT-Q02 verdict and the tree is unchanged, so no replay or audit is repeated.

### Checks carried and repeated

Entry 1 checks 1 to 10 are carried: G2 and the tree outside `docs/` are unchanged, and the auditor artifacts have the sha256 values listed above (handoff record at its "after" value; recomputed). No new audit, replay, test or CI run. In the manifest LIM-operator-statement, LIM-launcher and LIM-publication are updated, LIM-accepted-red and LIM-order added, COND-1 removed.

The independence limits of entry 1 stand. The same desktop session also launched the PT-Q02 auditor and put the OD-AF-104 question.

### Manifest and verifiers (own runs)

`<M>` as above, re-issued, sha256 `87e5b5a982378f4f5e76a9f030ecd916f750969220d00d09a647eb2a13c8cbf3` (entry 1 value `0bece9c7...` is superseded).

- `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo .` : exit 0, `verify_iiac_audit_manifest: PASS`.
- `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo .` : exit 0, `verify_iiac_role_separation: PASS`.
- `verify_iiac_manifest_artifacts.py` and the activation gate were not run; nothing is claimed for them.

### Next, not performed here

- Operator: the OD-AF-12 statement of `continuation/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_DRAFT.md` (step 14). Step 13 (ratify the G2 pin) is optional.
- Activation delegate (not this certifier, not the auditor, not an implementer, not the launching session under either id): steps 15 to 17, including the rebind of `evidence_publication_sha` and `certification_publication_sha` in the manifest to the commit that publishes this evidence. The rebind changes the manifest sha256; the activation record takes the new value.
