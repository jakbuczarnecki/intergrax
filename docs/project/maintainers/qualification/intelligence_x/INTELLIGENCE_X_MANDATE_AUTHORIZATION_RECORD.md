# INTELLIGENCE-X mandate M-005: authorization record

**Status: D1-D10 APPROVED IN SUBSTANCE, NOT IN FORCE.** The Operator approved the substance of D1-D10 in chat on
2026-12-07 15:56:08 +01:00 and gave D11 and D12 in the same order. Every decision below is effective only by the
Operator's personal merge of the pull request that publishes this record together with
[`governance/mandates/M-005.yaml`](../../../../../governance/mandates/M-005.yaml) and
[`governance/mandates/M-006.yaml`](../../../../../governance/mandates/M-006.yaml). Before that merge nothing is
authorized. Publication does not start the campaign: starting
execution is a separate Operator instruction.

Numbering: M-004 was taken by Adaptive Harness Evolution (AHE, #1060) while this proposal was open, so the next free
id is used. The proposal was re-checked against `origin/development` at `784eaef8d`.

The Operator ordered the preparation of this package in chat on 2026-12-07 15:17:41 +01:00; the approval of 15:56:08
above came later. Both orders were given in Polish and are rendered here in English.

Product requirements stay in the pinned sources listed in the mandate. This record grants authorization boundaries and
settles the named open items; it changes no requirement, gate predicate, digest or historical approval.

Sources: MP = [Master Roadmap](../../../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md);
RECON = [source reconciliation](INTELLIGENCE_X_SOURCE_RECONCILIATION.md).

## Decisions (in force only by the Operator's merge, as one package)

| # | Decision | Source and reason |
| --- | --- | --- |
| D1 | One mandate (M-005) covers the whole INTELLIGENCE-X roadmap: IX-R01..IX-R11, 69 packages, 85 atomic obligations, acceptance and qualification, until formal closure. No separate mandate per result or per routine product package in scope. | Roadmap, requirement trace, acceptance criteria; same shape as M-002 and M-003. |
| D2 | Operations `implement, test, push, open_pr, guarded_merge`: routine implementation, bug fixing, tests, documentation, qualification evidence and publication through the existing gates. No opening of Operator-reserved gates, no self-certification, no publication of Operator-reserved paths. | `governance/mandates/README.md`; `governance/merge_policy/protected_paths.yaml`. |
| D3 | Budget as in M-002/M-003: policy `agent-env/rules/intergrax-core.md`; no separate money cap; existing plan, environment, test and concurrency limits; no paid overage, new plan, provider or extra service without a separate decision. Independent of the executing tool and model. | M-002, M-003. |
| D4 | Valid from 2026-12-07 to 2027-06-30; effective only once published on `origin/development`. | Mandate canon. |
| D5 | U-01 is resolved per MP section 4.1 (binding below). | RECON U-01 and its Architect recommendation; MP section 4.1. |
| D6 | II-W0-05 is authorized at the current scope of `PLAN_T-IGX-079-E.md`, except changes of the one file pinned by M-004 (AHE) (binding below). | RECON U-03; `T-IGX-079-E`. |
| D7 | U-10: the future FOUNDATION-ACCEPTED record is a dedicated checkpoint in `T-IGX-079-F`, recorded by the Operator only after formal ARCH-FREEZE closure and independent confirmation of all evidence. It is not created now. | RECON U-10; DEC-12 (`T-IGX-079-G`). |
| D8 | U-11: one minimal future header and navigation correction of the Intelligence architecture document is approved, limited to the scope of RECON "U-11: proposed correction scope": current entry point to the product roadmap, MP named as the source catalogue of the 69 packages, ratification OD-INTELLIGENCE-01 stated as done. No change of requirements, sections 1-17, historical digests or accepted contracts. It stays a separate bounded documentation change merged by the Operator; M-005 excludes the file and nothing changes now. | RECON U-11. |
| D9 | Cross-roadmap boundaries (below). | MP sections 4.2 and 6; `PLAN_T-IGX-079-E.md`, `PLAN_T-IGX-079-F.md`; RECON U-09. |
| D10 | The Execution Environment is unchanged. DEC-03 and DEC-07 stand: ENV-QUALIFIED is a separate requirement before W2; closing the shared Execution Environment is not ENV-QUALIFIED; distributed infrastructure requirements are defined in II-W1-07; any change of the environment freeze is an Operator decision. | `T-IGX-079-G` DEC-03, DEC-07. |
| D11 | Separate limited authorization of the repair task `T-IGX-150-A`, through its own mandate M-006; not part of M-005 (binding below). | Operator order of 15:56:08; `PLAN_T-IGX-150-A.md`. |
| D12 | One-time limited authorization for the ADAS architecture file in the candidate commits R and C; not part of M-005 (binding below). | Operator order of 15:56:08; `PLAN_T-IGX-079-E.md` A1.3. |

### D5: U-01 binding for `T-IGX-079-F` (plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`)

Four things stay separate: **S1**, the accepted definition of Foundation Acceptance; **formal documentary adoption** by
II-W0-06; **S2**, actual satisfaction of the Foundation Acceptance criteria; **S3**, readiness for the authorized
`GATE-II-ENTRY` decision.

- Documentary execution and formal closure of II-W0-06 do not require prior S2 or S3 and do not require an open
  `GATE-II-ENTRY`. Where `T-IGX-079-F` says execution stays blocked while S2, the gate or FOUNDATION-ACCEPTED are
  open, this reading applies.
- Every other real II-W0-06 dependency stands: II-W0-05, the required owner agreements, formal adoption, independent
  qualification and the II-FIND-11 / II-FIND-12 duties (each under the separate authority the plan names).
- `GATE-II-ENTRY` is not opened. Executable W1 still requires formal ARCH-FREEZE closure and satisfaction of the
  accepted Foundation criteria.
- No historical approval or digest is rewritten.

### D6: II-W0-05 binding for `T-IGX-079-E`

- Scope: the enumerated write set of `PLAN_T-IGX-079-E.md` at digest
  `dc782b4e15613ff8b9f37ae751ddbb2f2ad989408b6c2472d8cef3ff38528002` (verified equal to the file on 2026-12-07), plus
  the required qualification of a new candidate.
- One-file exception: `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` is in that write set and is a pinned
  requirement document of mandate M-004 (AHE), so M-005 excludes it and does not authorize changing it, also not in the
  candidate commits R and C (plan A1.3). Its adopted wording is already on `development` (`8c6ebf4a4`).
- The separate authorization for that file in R and C is D12, outside M-005.
- The plan's write set W and digest stay unchanged (Q01 still compares W over R..C). The migrated ticket's
  `## Write set` omits this one file and cites the plan. Any merged change to the file needs the Operator.
- Path: the existing migration of a ticket to a mandate (`governance/mandates/README.md`). The old approval block is
  not recreated and no approval is invented; historical records stay.
- Unchanged: all historical evidence, owner conditions, annex R2 limitations, independent baseline acceptance and
  formal G6. No PASS from an earlier commit transfers. II-W0-05 is not closed.

### D9: cross-roadmap boundaries

- INTELLIGENCE-X uses existing functionality of ARCH-FREEZE, Enterprise Campaign, Adaptive Harness and other domains
  according to semantic ownership and does not reimplement it.
- Adaptive Harness Evolution is owned by mandate M-004 (AHE); its requirement documents, execution register and
  qualification paths are excluded from M-005. In `intergrax/runtime/adaptive/` M-005 covers only integration points
  that an INTELLIGENCE-X result needs; AHE work stays with M-004.
- II-W0-05 keeps its enumerated documentary adoption scope; M-005 does not authorize changing
  `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md`, also not in R and C (D6).
- II-W0-06 keeps exactly the approved cross-program dependency overlays. Preparing agreed changes, publishing them and
  the owner decisions are separate things; the protected targets keep the owner acceptances the plan requires.
- M-005 does not replace the separate competence to change protected documents of ARCH-FREEZE, Enterprise Campaign,
  SFX, SEF, Adaptive Harness or the global roadmap.
- U-09 (missing CI dependency for ENT-A-PRD-01) stays outside M-005; its repair is authorized by M-006 (D11).

### D11: separate authorization of `T-IGX-150-A` (M-006)

- Scope: `PLAN_T-IGX-150-A.md` at digest `467c8093e4521bfd57af93bb4e42f480b8d838e942d0ef9573db7962a161e846`, exactly
  the Windows long-path fix and installing the existing `vector-qdrant` extra in the CI job (with its local mirror and
  the plan's tests).
- All RED/GREEN, acceptance, independent review and qualification criteria stay; no control is weakened. M-005 is not
  extended. M-006 has no `guarded_merge`: the Operator merges the pull request.
- Path: once M-006 is on `origin/development`, the executor migrates `T-IGX-150-A` per the migration rule of
  `governance/mandates/README.md`: `Mandate:`, `Implementer session:`, `## Write set` without the plan file,
  `## Review`, `## Lifecycle state`. No `Approved:` line is created.
- Nothing is implemented now.

### D12: one-time use of the ADAS architecture file in R and C

- Authorized: one-time use of the historical and current content of
  `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md`, only to create the qualification candidates R and C
  of `PLAN_T-IGX-079-E.md` A1.3.
- Conditions: the final tree of C is identical to the tree of T; R and C are never merged into `development`; no change
  of Adaptive Harness requirements or of M-004; the file stays excluded from M-005; no hook or authorization mechanism
  is bypassed.
- No mandate: R and C are never merged, so this recorded decision is the authorization. No commit-time or push-time
  mandate path check was found in `.githooks`, `scripts/hooks` or the commit and push gates (that check runs at guarded
  merge), so no Operator commits are expected. If any control rejects R or C, work stops and returns to the Operator,
  with exact instructions for any Operator commits; no bypass.

## Reserved to the Operator or an independent role

Opening `GATE-II-*` (Operator only); `GATE-INTELLIGENCE-CONSUME` (Operator or authorized certifier); independent
qualification and formal G6; required owner acceptances; approval of FOUNDATION-ACCEPTED; acceptance of ENV-QUALIFIED;
changes of frozen contracts; new providers, dependencies or environments; live provider admission and PROD-Q;
changes of requirements or of the mandate. Routine technical decisions inside the scope need no further Operator input.

## Open items not resolved by M-005

Publication does not resolve them. This does not exclude routine work within the mandate that is needed for their
technical settlement; it authorizes no decision reserved to the Operator or another owner.

| Item | Affects | What settles it |
| --- | --- | --- |
| U-02 | Recorded state of II-W0-06 (IX-R02) | Record reconciliation in the II-W0-06 package |
| U-03 | Formal closure of II-W0-05 (IX-R01) | D6 settles authorization only; the state conflict and the annex R2 digest difference are reconciled with the new candidate, under its independent review |
| U-04 | Authority state of II-W1-01 (IX-R03) | Reconciliation before executable W1 |
| U-05 | Custody of sealed benchmark data (IX-R03..IX-R11) | Operator decision on independent custody |
| U-06 | II-W1-07 and `GATE-II-ARCH` | Decisions DEC-13 and DEC-04, 05, 06, 15, 18 |
| U-07 | KPI thresholds (IX-R03 onwards) | Calibration and lock as an II-W1 output |
| U-08 | Distributed qualification (IX-R10) | Operator decision before `GATE-II-ADAPTIVE` |
| U-09 | CI evidence of II-W0-05 (IX-R01) | `T-IGX-150-A` under M-006 (D11), outside M-005 |

## Known blockers of the first results

1. **The new II-W0-05 candidate has an unmet precondition.** `PLAN_T-IGX-079-E.md` A1.2 requires `T-IGX-150-A` merged.
   It is `plan_pending` and not implemented (digest
   `467c8093e4521bfd57af93bb4e42f480b8d838e942d0ef9573db7962a161e846`). Its CI part is U-09 and its write set includes
   `.github/` and `scripts/ci/`, which M-005 does not cover. D11 (M-006) authorizes it; the candidate still waits until it
   is merged.
2. II-W0-06 depends on II-W0-05.
3. Executable W1 additionally needs formal ARCH-FREEZE closure and `GATE-II-ENTRY`.
4. Mandate coverage does not make a path agent-mergeable. `README.md`, `testing_support/`, `pyproject.toml`,
   `uv.lock` and `governance/tickets/plans/SFX-MASTER-PLAN.md` / `ASF-SEF-MASTER-PLAN.md` (II-W0-06 rows 3-4) stay
   default-deny in `governance/merge_policy/protected_paths.yaml`: a pull request touching them needs an Operator merge.

## What can start after activation

- Migration of `T-IGX-079-E` and `T-IGX-079-F` to the mandate (`Mandate:`, `Implementer session:`, `## Write set`,
  `## Review`; history stays recorded), and independent documentation preparation (MP section 4.2).
- Migration and implementation of `T-IGX-150-A` under M-006 (D11), on a separate instruction.
- The read-only II-W1-01 baseline candidate (DEC-21, `T-IGX-079-G`); its recorded authority state (U-04) is still to
  be reconciled.
