# Operator delegated rulings on the enterprise debt register, 2026-12-15

Item: AFS-W2-03-P80 (ARCH-FREEZE delivery specification, AFS-W2-03). Register: `register.jsonl` in this directory.

## Delegation

Verbatim Operator chat, 2026-12-15: "Rozstrzygnij za mnie, wybierając najlepsze rekomendowane opcje."

English gloss: "Decide for me, choosing the best recommended options."

## Accepting authority

The Operator, by delegation (IIAC Amendment 01; README section 6, action `EXCEPTION_ACCEPTED`), signed by the Operator's merge of the PR that adds this record. Until that merge no row in it is accepted. The rulings were drafted by read-only agent sessions (drafts A, B, C) under the AFS-W2-03 ruling brief and applied mechanically by the AFS-W2-03-P80 session. Existing `EXCEPTION_ACCEPTED` rows that cite earlier signature records are unchanged, except that their partial marker is cleared where draft C says so.

## Counts per ruling (distinct rows applied)

| Ruling | Rows |
|---|---|
| PLANNED (canonical_refs to an AFS task) | 194 |
| WITHDRAWN (evidenced N/A) | 70 |
| SUPERSEDED (surviving row named) | 19 |
| EXCEPTION_ACCEPTED (new, scoped) | 72 |
| Partial marker cleared on an already accepted exception | 6 |
| KEEP_BLOCKS (no field change) | 8 |
| CONDITIONS (impact BLOCKS to CONDITIONS) | 1 |
| OWNER (owner_ref from the vocabulary) | 4 |
| **Applied total** | **374** |
| HOLD | 91 |
| OPERATOR_ONLY | 12 |

Duplicated ids across the drafts were applied once. Where drafts differed only by `canonical_refs`, the union of the AFS ids is recorded. A row on which the drafts contradict each other is in HOLD; a ruling that would contradict an earlier register record that tests pin (P18, P27, P28, P30) is also in HOLD.

Severity changes applied: none (each is justified in `severity_rating_log.jsonl`).

## OPERATOR_ONLY (not applied)

| Row | Reason |
|---|---|
| EDER-D-0012 | BLOCKER rating: baseline recorded in OD_ENT_01.json, closing review needed; severity/impact change is reserved for the Operator |
| EDER-D-0083 | Host process state is a fact only the Operator can confirm with a dated note; no agent can observe it from the repository. |
| EDER-D-0177 | Severity drafts conflict (BLOCKER vs LOW); severity is not set, Operator rates it |
| EDER-D-0182 | HIGH single-environment (Docker Desktop privileged Ubuntu) sandbox qualification; Docker and new vendors are frozen (X-6). Recommended: Operator accepts the stated single-environment scope; a delegate may not accept HIGH. |
| EDER-D-0274 | HIGH process-termination ownership (POSIX PGID, Windows descendants) is not proven and no AFS task covers it. Options: Operator accepts a Windows-host/CI-POSIX limitation (recommended, closure condition allows it) or commissions a fix; rule 5. |
| EDER-D-0275 | HIGH process-termination ownership (POSIX PGID, Windows descendants) is not proven and no AFS task covers it. Options: Operator accepts a Windows-host/CI-POSIX limitation (recommended, closure condition allows it) or commissions a fix; rule 5. |
| EDER-D-0278 | HIGH process-termination ownership (POSIX PGID, Windows descendants) is not proven and no AFS task covers it. Options: Operator accepts a Windows-host/CI-POSIX limitation (recommended, closure condition allows it) or commissions a fix; rule 5. |
| EDER-D-0296 | HIGH P09-B residuals (HTTP duplicate-POST cardinality, exactly-once, S2b, cross-process SQLite) have no AFS task. Options: Operator accepts the residual list as an explicit exclusion (recommended per closure condition) or schedules proofs. |
| EDER-D-0325 | HIGH P09-B residuals (HTTP duplicate-POST cardinality, exactly-once, S2b, cross-process SQLite) have no AFS task. Options: Operator accepts the residual list as an explicit exclusion (recommended per closure condition) or schedules proofs. |
| EDER-D-0364 | HIGH: D03-A Decision-03 ruling unsigned and no AFS task covers it (P25 Q2) |
| EDER-D-0447 | HIGH production durable-recovery activation (production configuration, reserved) with no AFS task. Options: Operator accepts it as post-freeze PROD-Q item or commissions it. |
| EDER-F-0065 | Concerns the OD-ENT-08 signing-session designation, which is security-reserved; not accepted by delegation |

## HOLD (not applied, row unchanged)

| Row | Reason |
|---|---|
| EDER-D-0018 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0023 | Drafts conflict: EXCEPTION_ACCEPTED/PLANNED |
| EDER-D-0031 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0046 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0047 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0048 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0049 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0051 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0057 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0059 | Triage gate blockers remain for a PLANNED row: CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0071 | Drafts conflict: EXCEPTION_ACCEPTED/PLANNED |
| EDER-D-0079 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0094 | Drafts conflict: EXCEPTION_ACCEPTED/PLANNED |
| EDER-D-0110 | The residual R-P7-01 appears implemented (mcp_invocation_id.py and its test exist; gap register note dated 2026-12-12), which is a closure, not a supersession; no surviving row and no CLOSED ruling in this vocabulary. A reviewer should close it after reading the implementation. |
| EDER-D-0178 | Triage gate blockers remain for a PLANNED row: SEVERITY_UNRATED |
| EDER-D-0179 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0185 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0190 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0191 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0192 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0195 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0204 | Cert-campaign DS-6 is recorded as undecided and its content is not in the repository, so neither withdrawal nor an exception can be evidenced. Needs the decision text or an Operator DECISION. |
| EDER-D-0206 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0236 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0241 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0246 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0261 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0267 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0268 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0269 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0270 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0282 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0287 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0289 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded |
| EDER-D-0291 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0297 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0309 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0327 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0333 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0335 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: holder EDER-D-0337 is terminal in this PR |
| EDER-D-0338 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: holder EDER-D-0337 is terminal in this PR |
| EDER-D-0339 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0340 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0341 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0342 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0344 | Survivor of an earlier supersession (P30 B): the debt stays on this row, which must stay open |
| EDER-D-0346 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0349 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0355 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0356 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0363 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0365 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0366 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded |
| EDER-D-0367 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0371 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0393 | Drafts conflict on field severity |
| EDER-D-0394 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0395 | HIGH row rated by the Operator (OPD-05): never withdrawn or superseded by a delegated ruling |
| EDER-D-0396 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0414 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0423 | Holder row of an earlier withdrawal (P30 B): the withdrawal stands only while this row stays open |
| EDER-D-0426 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0428 | Drafts conflict on field severity |
| EDER-D-0456 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0458 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0459 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0469 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C1: refused by the P31 reader (stays open) |
| EDER-D-0511 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0518 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |
| EDER-D-0543 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0580 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0581 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: not confirmed by the P31 reader (stays open) |
| EDER-D-0585 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0589 | Left out of the earlier P30 B Operator package and kept open on the reader finding: C2: refused by the P31 reader on substance (stays open) |
| EDER-D-0660 | Drafts conflict: EXCEPTION_ACCEPTED/PLANNED |
| EDER-D-0694 | Row is pinned by an earlier register edit record (fields acceptance_record, closed_at_sha, closure_evidence); the ruling would contradict it and its tests, so it is held for the Operator |
| EDER-D-0701 | Row is pinned by an earlier register edit record (fields acceptance_record, closed_at_sha, closure_evidence); the ruling would contradict it and its tests, so it is held for the Operator |
| EDER-D-0740 | Kept TRIAGED by the earlier P27 record (live defect or code guard, not for a delegated ruling) |
| EDER-D-0742 | Kept TRIAGED by the earlier P27 record (live defect or code guard, not for a delegated ruling) |
| EDER-F-0059 | Left out of the earlier P30 B Operator package and kept open on the reader finding: OPD-03: OPD-03 names A2-030, but the OPD record (section 3, covered rows) says only the parts b and d of A2-030 are covered; a row-level acceptance would exceed the decision |
| EDER-F-0116 | Kept TRIAGED by the earlier P27 record (live defect or code guard, not for a delegated ruling) |
| EDER-F-0117 | No evidence: the 24-concern skeleton needs the spec concern list (DEV-01), which no cited path shows. |
| EDER-F-0122 | Decision with no mechanically applicable option; recommendation: No AFS task owns certification of the Decision System, so the choice between an existing stage (for example a PDC workstream) and its own roadmap row is a decision. Recommended: certify it through an existing PDC workstream and record the DS-E2E-15J status in the roadmap. |
| EDER-F-0196 | Row is pinned by an earlier register edit record (fields acceptance_record, accepting_authority, closed_at_sha, closed_by, closure_evidence, exception_scope_ref, review_by_or_reopen, reviewed_by); the ruling would contradict it and its tests, so it is held for the Operator |
| EDER-F-0202 | Left out of the earlier P30 B Operator package and kept open on the reader finding: OPD-04: owner is already ARCH-FREEZE (nothing to edit) |
| EDER-F-0204 | Row is pinned by an earlier register edit record (fields acceptance_record, accepting_authority, closed_at_sha, closed_by, closure_evidence, exception_scope_ref, review_by_or_reopen, reviewed_by); the ruling would contradict it and its tests, so it is held for the Operator |
| EDER-F-0212 | No SHA-pinned evidence for the 14 ownerless entries; each needs its own owner_ref once evidence is cited. |
| EDER-F-0228 | owner_ref 'DOMAIN:PROOF' is not in the confirmed owner vocabulary |
| EDER-F-0237 | PLANNED/TRIAGED entry requirements not met (severity, impact, track or owner) |
| EDER-N-0001 | Row already CLOSED |
| EDER-N-0002 | Severity moves a row that earlier records (EQOA-A7-034 blocker text, severity rating log) pin as UNRATED; the dependent record must be amended first |

## Accepted exceptions (scope, impact class, reopen condition)

Each row's `acceptance_record` points to its heading below.

### EDER-D-0040

- Scope: one test-only proof file; no production path
- Impact class: production_impact NONE; freeze impact NONE; severity LOW
- Reopen: Reopen when: the proof is cited as production evidence

### EDER-D-0066

- Scope: OD-HIST04-B stays an Operator decision; no AFS task names T-IGX-021-B/C
- Impact class: production_impact DOC; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a freeze claim cites the historical ticket as closed

### EDER-D-0067

- Scope: OD-HIST04-C delegate decision (TOOL-LIFE-X label option A) re-affirmed by the Operator
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen if the TOOL-LIFE-X label changes or the AFS-W6-03 re-audit contradicts option A.

### EDER-D-0095

- Scope: EVOL-X AUTHORITY_GAP: delegated plain-text decisions re-affirmed as process-enforced records only
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen if a delegated decision is relied on as Operator-signed or the EVOL-X manifest changes.

### EDER-D-0118

- Scope: EX-D2-03 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0120

- Scope: EX-D2-03 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0122

- Scope: EX-D3-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0129

- Scope: EX-D5-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0139

- Scope: EX-D7-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0141

- Scope: EX-D7-03 limited to the declared symbols and claim; no tenant, security or fail-closed part is covered
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a tenant, security or fail-closed claim cites the symbol, or it becomes reachable in production

### EDER-D-0148

- Scope: EX-D8-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0149

- Scope: EX-D8-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0150

- Scope: EX-D8-02 as ACCEPTABLE_SCOPED_WITH_EVIDENCE; only the NOT_COMPOSED symbols declared in AFS_NOT_COMPOSED_REACHABILITY_RECORD are in scope
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a declared symbol becomes reachable from a production composition path, or a claim extends beyond the declared symbols

### EDER-D-0154

- Scope: documentation limit of the stage stated in the row
- Impact class: production_impact DOC; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a freeze claim cites the stage beyond its stated limit

### EDER-D-0155

- Scope: SIGN-3_CTENT delegated signatures re-affirmed; untracked delegation record not relied on
- Impact class: production_impact CONDITIONS; freeze impact NONE; severity INFO
- Reopen: Reopen if the tracked dossier copy hash no longer matches or a signature is relied on beyond its conditions.

### EDER-D-0156

- Scope: SIGN-4_TLX delegated signatures re-affirmed; OD-TLXCORR-C-PLAN stays REFUSED
- Impact class: production_impact CONDITIONS; freeze impact NONE; severity INFO
- Reopen: Reopen if the tracked dossier copy hash no longer matches or the refused plan is revived.

### EDER-D-0166

- Scope: OD-EBH7-SCOPE-RESIDUAL: scoped CLOSED with the documented non-PROHIBITED residuals approved
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen if a residual becomes PROHIBITED or the EBH-7 pin changes (AFS-W6-11).

### EDER-D-0194

- Scope: roadmap row for CONFIG-X-FINAL; no owner task exists and no production behavior is involved
- Impact class: production_impact DOC; freeze impact NONE; severity LOW
- Reopen: Reopen when: CONFIG-X-FINAL is claimed closed on this row

### EDER-D-0213

- Scope: Mongo real-vendor environment issue, limited to the live vendor run; mock and contract tests unaffected
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when a real Mongo vendor environment is qualified or Mongo becomes a supported production backend.

### EDER-D-0240

- Scope: closing review record of HARNESS-QINF-01 (closed); wording only
- Impact class: production_impact DOC; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen when: the closed item is reopened

### EDER-D-0255

- Scope: Operator signature on F-P8-01 stays an Operator-tier act; accepted as recorded limitation
- Impact class: production_impact DOC; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a claim cites F-P8-01 as signed

### EDER-D-0294

- Scope: Business-level exactly-once delivery is excluded from the freeze claim; at-least-once with idempotency only
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when exactly-once is claimed in any statement or a P09-B HTTP duplicate-POST cardinality test is added.

### EDER-D-0354

- Scope: Live cloud, multi-replica and DR qualification is outside the freeze (specs X-1, X-6)
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when a cloud, multi-replica or DR deployment is qualified.

### EDER-D-0380

- Scope: IG-F01 composition-level limitation as recorded; no claim beyond the stated composition
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the composition named in IG-F01 changes or a claim beyond it is made.

### EDER-D-0412

- Scope: OD-SFX-10 one-way SFX to SEF-X closure edge is post-freeze SCENARIO-FACTORY-X work
- Impact class: production_impact NONE; freeze impact NONE; severity INFO
- Reopen: Reopen when SFX/SEF-X work starts (ECAP section 16 handoff, AFS-W8-07).

### EDER-D-0561

- Scope: OD-EBH6-ADR-* items stay TRACKED as a recorded residual
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when an ADR item becomes a dependency of a gate or is decided.

### EDER-D-0577

- Scope: MCP auditor identity is process-enforced, not host-issued; scope limited to that audit record
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when host-issued auditor identity becomes available or the audit is relied on beyond its scope (AFS-W6-06).

### EDER-D-0588

- Scope: G6 wave-1 audit report under .tmp/session is not tracked; its loss is recorded
- Impact class: production_impact NONE; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen if the report is recovered or a claim cites it as evidence.

### EDER-D-0641

- Scope: DUP-X NPSC-4.2 residual-compatibility allowlist drift; scope limited to the DUP-X invariants
- Impact class: production_impact NONE; freeze impact NONE; severity INFO
- Reopen: Reopen if the DUP-X scope changes, the allowlist grows, or ROADMAP-REPLAY-X (AFS-W6-04) rules otherwise.

### EDER-D-0642

- Scope: DUP-X NPSC-4.2 exclusion of 10 _orchestration items; scope limited to DUP-X
- Impact class: production_impact NONE; freeze impact NONE; severity INFO
- Reopen: Reopen if any excluded item becomes reachable from a production path or the DUP-X verdict (AFS-W6-04) changes.

### EDER-D-0658

- Scope: gap-register result row not updated; the targeted tests pass
- Impact class: production_impact NONE; freeze impact NONE; severity INFO
- Reopen: Reopen when: the result row is cited for a freeze claim

### EDER-D-0659

- Scope: gap-register result row not updated; the targeted tests pass
- Impact class: production_impact NONE; freeze impact NONE; severity INFO
- Reopen: Reopen when: the result row is cited for a freeze claim

### EDER-F-0002

- Scope: the one umbrella row EDER-X-0044 carries the N/A decision category; no per-row classification is claimed
- Impact class: production_impact DOC; freeze impact NONE; severity MEDIUM
- Reopen: Reopen when: a freeze claim relies on a per-row N/A classification of this category

### EDER-X-0001

- Scope: the manifest states LIM-no-closure: PASS_SCOPED, no closure of ENT-AUDIT-X and no ARCH-FREEZE claim
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a claim cites the manifest beyond its stated scope

### EDER-X-0002

- Scope: the manifest states LIM-SCOPED: PASS_SCOPED, no closure of ENT-AUDIT-X and no ARCH-FREEZE claim
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen when: a claim cites the manifest beyond its stated scope

### EDER-X-0003

- Scope: the manifest states LIM-no-arch-freeze: PASS_SCOPED, no closure of ENT-AUDIT-X and no ARCH-FREEZE claim
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when: a claim cites the manifest beyond its stated scope

### EDER-X-0004

- Scope: the manifest states LIM-pass-scoped: PASS_SCOPED, no closure of ENT-AUDIT-X and no ARCH-FREEZE claim
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when: a claim cites the manifest beyond its stated scope

### EDER-X-0005

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0006

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0007

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0008

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0009

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0010

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0011

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0012

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0013

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0014

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0015

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0016

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity INFO
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0017

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0018

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0019

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0020

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0021

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0022

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0023

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0024

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0025

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0026

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0027

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0028

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0029

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0030

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0031

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0032

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0033

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0034

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0035

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0036

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0037

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0038

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity LOW
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.

### EDER-X-0039

- Scope: Limitations exactly as published in the cited IIAC manifest limitations[] (scope of a past independent audit); product residuals named inside have their own rows and are not accepted here
- Impact class: production_impact CONDITIONS; freeze impact CONDITIONS; severity MEDIUM
- Reopen: Reopen when the manifest file changes, a limitation is relied on for a claim beyond its scope, or a later audit supersedes it.
