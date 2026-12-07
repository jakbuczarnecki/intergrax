# INTELLIGENCE-X mandate M-005: authorization record

**Status: PROPOSED.** The decisions below are accepted only by the Operator's personal merge of the pull request that
publishes this record together with [`governance/mandates/M-005.yaml`](../../../../../governance/mandates/M-005.yaml).
Before that merge nothing here is decided and nothing is authorized. Publication does not start the campaign: starting
execution is a separate Operator instruction.

Numbering: M-004 was taken by Adaptive Harness Evolution (AHE, #1060) while this proposal was open, so the next free
id is used. The proposal was re-checked against `origin/development` at `784eaef8d`.

The Operator ordered the preparation of this package in chat on 2026-12-07 15:17:41 +01:00. That order is not an
acceptance of D1-D10.

Product requirements stay in the pinned sources listed in the mandate. This record grants authorization boundaries and
settles the named open items; it changes no requirement, gate predicate, digest or historical approval.

Sources: MP = [Master Roadmap](../../../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md);
RECON = [source reconciliation](INTELLIGENCE_X_SOURCE_RECONCILIATION.md).

## Decisions proposed to the Operator (accepted or rejected as one package)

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
- Before the candidate is frozen the Operator gives a separate authorization for that file in R and C, recorded in
  `T-IGX-079-E`, or makes those commits personally; it can be given together with the `T-IGX-150-A` authorization.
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
- U-09 (missing CI dependency for ENT-A-PRD-01) stays with its owner, outside M-005.

## Reserved to the Operator or an independent role

Opening `GATE-II-*` (Operator only); `GATE-INTELLIGENCE-CONSUME` (Operator or authorized certifier); independent
qualification and formal G6; required owner acceptances; approval of FOUNDATION-ACCEPTED; acceptance of ENV-QUALIFIED;
changes of frozen contracts; new providers, dependencies or environments; live provider admission and PROD-Q;
changes of requirements or of the mandate. Routine technical decisions inside the scope need no further Operator input.

## Open items not resolved by M-005

| Item | Affects | What settles it |
| --- | --- | --- |
| U-02 | Recorded state of II-W0-06 (IX-R02) | Record reconciliation in the II-W0-06 package |
| U-03 | Formal closure of II-W0-05 (IX-R01) | D6 settles authorization only; the state conflict and the annex R2 digest difference are reconciled with the new candidate, under its independent review |
| U-04 | Authority state of II-W1-01 (IX-R03) | Reconciliation before executable W1 |
| U-05 | Custody of sealed benchmark data (IX-R03..IX-R11) | Operator decision on independent custody |
| U-06 | II-W1-07 and `GATE-II-ARCH` | Decisions DEC-13 and DEC-04, 05, 06, 15, 18 |
| U-07 | KPI thresholds (IX-R03 onwards) | Calibration and lock as an II-W1 output |
| U-08 | Distributed qualification (IX-R10) | Operator decision before `GATE-II-ADAPTIVE` |
| U-09 | CI evidence of II-W0-05 (IX-R01) | Separate change outside this program |

## Known blockers of the first results

1. **The new II-W0-05 candidate has an unmet precondition.** `PLAN_T-IGX-079-E.md` A1.2 requires `T-IGX-150-A` merged.
   It is `plan_pending` and not implemented (digest
   `467c8093e4521bfd57af93bb4e42f480b8d838e942d0ef9573db7962a161e846`). Its CI part is U-09 and its write set includes
   `.github/` and `scripts/ci/`, which M-005 does not cover. It needs its own Operator authorization.
2. **Candidate commits R and C change an excluded file.** Before the candidate is frozen the Operator authorizes
   `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` (pinned by M-004, AHE) in R and C, recorded in
   `T-IGX-079-E`, or makes those commits personally (D6).
3. II-W0-06 depends on II-W0-05.
4. Executable W1 additionally needs formal ARCH-FREEZE closure and `GATE-II-ENTRY`.
5. Mandate coverage does not make a path agent-mergeable. `README.md`, `testing_support/`, `pyproject.toml`,
   `uv.lock` and `governance/tickets/plans/SFX-MASTER-PLAN.md` / `ASF-SEF-MASTER-PLAN.md` (II-W0-06 rows 3-4) stay
   default-deny in `governance/merge_policy/protected_paths.yaml`: a pull request touching them needs an Operator merge.

## What can start after activation

- Migration of `T-IGX-079-E` and `T-IGX-079-F` to the mandate (`Mandate:`, `Implementer session:`, `## Write set`,
  `## Review`; history stays recorded), and independent documentation preparation (MP section 4.2).
- The read-only II-W1-01 baseline candidate (DEC-21, `T-IGX-079-G`); its recorded authority state (U-04) is still to
  be reconciled.
