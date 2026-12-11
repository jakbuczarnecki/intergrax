# ECS-S5-34: L499 evidence currency (EQOA-A2-001, EQOA-A2-002)

Specification: `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-34 (G-IQ / G-DEC; C-AUD, C-DEC).
Scope: locate and bind existing evidence only. No qualification suite was run. No qualification status, matrix row or register row was changed.
Ancestry reference: `origin/development` @ `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d`. The joint qualification revision (ECS-S6-01) does not exist yet. ECS-S6-01 must re-check every ancestry line below against its own revision.

## Evidence per program

| Program | Independent-evidence claim (file) | Bound revision(s) | Ancestor of development HEAD |
|---|---|---|---|
| TOOL-LIFE-X | `TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` section 0: "External independent review (ChatGPT)", parent `CLOSED - INDEPENDENTLY ACCEPTED`, scope section 3.0.5 (TL1-TL15) | `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` = `IMPLEMENTATION_AND_TEST_SHA` = `1548640708c850b3fbfca3f2db0e5ecfee4274dd` (67 passed, historical) | yes (`git merge-base --is-ancestor`, exit 0) |
| SKILL-X | `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` section 0: "External independent review", parent `CLOSED - INDEPENDENTLY ACCEPTED`, scope section 3.0.4 (EC1-EC11) | acceptance baseline `552e379845a9512c275f3ebe520ac51767c97cf8`; implementation and test SHA `e00a0aab20d98a7050dc26a0e46324f635afe798` | both yes (exit 0) |
| DIST-SCALE-X | `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` rows 10-12 and G-06 line: `CLOSED - OPERATOR SCOPED ACCEPTANCE`; `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` = N/A | execution `9ac74ca3849013e729dbc8c893f64427ef588f94`; WL-7 1 h `9a062322826de8444d430eed1556d7463a2cd2bf`; L9 audit baseline `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327` | all three yes (exit 0). `df485a962688c4fdc4c4e95fea4005d614578c2d` (operator acceptance baseline) is also an ancestor. |

Ancestry only shows the pins are in the history of development. It does not show that the code at the pin equals the code at the joint revision.

## Assessment against "independent" and "exact revision"

The campaign criteria define independence as "a property of the evidence" (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`). The three programs differ.

- **TOOL-LIFE-X: exact revision yes; independence not demonstrable from the repository.** The reviewer is named only as "ChatGPT" in the reconciliation. No review report, transcript, reviewer identity or prompt is in the repository. The independence rests on the reconciliation's own statement. Further, the acceptance predates the later HIST-01 audit: `EC25_BLOCKS_EVIDENCE_RECEIPT.md` (EQOA-A1-017) records that the roadmap label is still `CLOSED - INDEPENDENTLY ACCEPTED`, that a product defect was found after it, and that the later run "is not independent exact-SHA evidence". The pinned 67-test inventory was not re-run at any later revision.
- **SKILL-X: exact revision yes; independence not demonstrable.** Same pattern ("External independent review", no named reviewer, no report in the repository). The record itself lists non-claims (registry-less `recover_*` structural only, no signing infrastructure).
- **DIST-SCALE-X: exact revisions yes; not independent.** The program's own record states that no external Protocol 03 audit is on file and that "Cursor/agent reports are not independent acceptance". The state is operator scoped acceptance. The 14400 s WL-7 soak is not proven (1 h substitute, 4 h deferred by the Operator).

## Dispositions

| Finding | Matrix state (unchanged) | Disposition recorded here |
|---|---|---|
| `EQOA-A2-001` (HIGH, EVIDENCE_DEFICIENCY, owner TOOL-LIFE-X / Operator, EDER-F-001) | BLOCKED | **Not closed. Exact-revision evidence located and bound; independence not established.** Remaining for the TOOL-LIFE-X part: see blockers B1 and B3. The SKILL-X and DIST-SCALE-X conditions named by the EC-25 criterion: B2, B3 and B4. |
| `EQOA-A2-002` (BLOCKER, CONFIRMED_DEFECT, owner ARCH-FREEZE / Operator, EDER-F-002; `EQOA-A2-025` merged into it) | BLOCKED | **Not closed.** It follows the same condition (EC25 receipt). It stays BLOCKED until B1-B4 are met for all three programs. |

Neither finding can reach `CLOSED_WITH_EVIDENCE` from this record, and no part of this record claims it.

## Exact blockers

- **B1 (TOOL-LIFE-X, independence).** Needed: an independent reviewer who did not produce the code or the evidence (a person or a separate review run recorded with identity) examines `1548640708c850b3fbfca3f2db0e5ecfee4274dd`, or the joint qualification revision if that differs in the TOOL-LIFE-X delta, and files the written verdict in the repository. Alternative: an Operator decision that names which existing review is accepted as independent. Who: the Operator decides; the reviewer is assigned by the ECS-S6 orchestrator, not by this task.
- **B2 (SKILL-X, independence).** Same as B1 for `552e379845a9512c275f3ebe520ac51767c97cf8`, scope section 3.0.4.
- **B3 (currency, TOOL-LIFE-X and SKILL-X).** The pinned scoped test inventories (TOOL-LIFE-X F8 67 tests; SKILL-X batch E integrated inventory) were run at the pins only. Needed: the same files run once at the joint qualification revision (ECS-S6-01), after `igx_goal test-claim`, by the ECS-S6-01 executor, with the result recorded against that revision. This task did not run them (instruction: no qualification suites). The later product defect `H01-F015` (A1-017) means the delta between the pin and development touches this area, so a pin-only claim is not enough.
- **B4 (DIST-SCALE-X, independence and proof).** Needed: the external Protocol 03 audit named as G-06 in the program record (`DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md`, audit baseline `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327`) performed by a reviewer other than the implementer, and its verdict filed. Or an Operator decision that operator scoped acceptance satisfies the L499 condition. The WL-7 14400 s run stays `NOT PROVEN`; its closure is an Operator decision (accept the 1 h substitute) or a physical run on the joint revision.
- **B5 (ECS-S6-01).** After B1-B4, ECS-S6-01 must record ancestry of each bound revision against the joint revision and re-check this file.

## Verification

- `git merge-base --is-ancestor <rev> origin/development` for the seven revisions in the table (`1548640708c8`, `552e379845a9`, `e00a0aab20d9`, `9ac74ca3849`, `9a062322826`, `1786a7fc762`, `df485a962688`): all exit 0. Tool: git in this worktree.
- Files read: the three parent reconciliation records, `EC25_EVIDENCE_RECEIPT.md`, `EC25_BLOCKS_EVIDENCE_RECEIPT.md`, `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`, matrix rows 3-4 of `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`.
- Not done: no test or qualification run; the pinned test results are the programs' own historical claims, not re-verified here. The independent verification of this record (V-AUD) is a separate step by a different verifier.

## Correction (SKILL-X, review finding R3)

The SKILL-X statement above that there is no named reviewer and no report in the repository is wrong. [`AUD-SKILLX`](../../iiac_evidence/SKILL-X/audit/AUD-SKILLX/AUDIT_REPORT.md) (report, findings and log for `552e37984`) and [`SIGN-2_SKILLX`](../../iiac_evidence/CERT-CAMPAIGN-2026-11-07/signing/SIGN-2_SKILLX/SIGNED_DECISIONS.md) (`OD-SKILLX-ACCEPT-2026-11-07`) exist. The text above is kept as written; finding states are unchanged by this correction.
