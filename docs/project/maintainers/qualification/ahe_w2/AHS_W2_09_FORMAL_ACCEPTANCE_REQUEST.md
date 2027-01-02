# AHS-W2-09: formal acceptance decision request (W2, LAB scope)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-09; contract C-DEC; evidence V-DEC).
Certification report: `AHS_W2_09_W2_CERTIFICATION_REPORT.md` (same directory), W2-CERT SHA `d4f55a40f6fe446c329af9e14aede1cb1e73de89`.

This is a request to the certification authority (Operator, per C-DEC and the W1 precedent). The "Decision" fields are filled only by the authority; they were filled on 2026-12-26 from the [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md), which binds them to `8fb79b51f5b16b7196dc2535acaa848036e61152`. Everything is LAB scope; nothing is a STRICT or PRODUCT qualification. The auditor implemented no W2 code.

Overall certification verdict (report section 1): PASS_WITH_FINDINGS. 1218 passed, 0 failed, 0 skipped at W2-CERT; CI `adas-tests` and Regression gate green on the same SHA (1587 passed); the execution-budget regression set is not narrowed against W1-02.

## Decision items

### D-W2-1 Formal acceptance of AHE-W2-01 (static gate completion), LAB scope
- Recommendation: ACCEPT (LAB).
- Basis: report verdict PASS_WITH_FINDINGS (56 cases; every seeded violation rejected before dispatch).
- Consequence of ACCEPT: AHE-W2-01 ACCEPTED (LAB); 20.5, 20.7, 20.9, 20.11 and the configuration halves of 20.8 and 20.12 are accepted as configuration-only; 20.6, 20.10 and the scaffold half stay deferred (D-2). Consequence of REJECT or no record: W2 exit stays open.
- Open finding to note: no production path declares a surface or supplies allow lists yet.
- Decision: ACCEPTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-2 Formal acceptance of AHE-W2-02 (bounded proposal)
- Recommendation: ACCEPT (LAB). Basis: PASS, 36 cases.
- Consequence: as D-W2-1.
- Decision: ACCEPTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-3 Formal acceptance of AHE-W2-03 (probing)
- Recommendation: ACCEPT (LAB) with the residual recorded: effective model-settings attestation by the Execution owner and concurrent durable-ledger use go to AHS-W2-06 and the Execution owner.
- Basis: PASS_WITH_FINDINGS, 131 cases across trial widths 1 and 2 and `max_parallel_nodes` 1, 2, 4.
- Decision: ACCEPTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-4 Formal acceptance of AHE-W2-04 (composition and lineage), including the tenant-isolation verdict
- Recommendation: ACCEPT (LAB), accepting the record's tenant-isolation verdict for the in-memory and SQLite stores only.
- Basis: PASS, 14 cases plus 60 passed tenant and foreign-scope negatives.
- Decision: ACCEPTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-5 Formal acceptance of AHE-W2-05 (composite verification and selection)
- Recommendation: ACCEPT (LAB) with the residual recorded: a composite can only tie, never strictly win, under the current evaluator; the fix is AHS-W3/AHS-W5 work.
- Basis: PASS_WITH_FINDINGS, 7 cases including the positive witness.
- Decision: ACCEPTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-6 Positive witness satisfies RM section 12 W2
- Recommendation: RECORD that the witness as executed (propose, probe, compose, select, SQLite restart) satisfies the W2 exit as written, and that it must be cited only as a mechanism and composition witness, not as evidence of a composite gain. Alternative (not recommended): hold the W2 exit until a composite strictly beats its parents, which needs W3/W5 evaluator work and would stall AHS-W3-05.
- Decision: RECORDED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-7 AHS-W2-08 outcome B and the deferral in force
- Recommendation: NOTE that no scaffold code exists and no un-deferral record exists at W2-CERT; D-2 and D-3 stay in force (the AHS-W2-07 table is the record). Un-deferral stays reserved to the Operator and the ADAS owner and is not requested.
- Decision: NOTED, LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-8 Enterprise-audit position (REG section 5 / AUD-09 equivalent for W2)
- Recommendation: accept the indirect evidence as for W1 option (a): Regression gate success on `d4f55a40f`, latest push enterprise audit success on `e8d67040e`, and no audited path changed between W1-CERT and W2-CERT. No run on `d4f55a40f` itself exists (PR run cancelled). Option (b): dispatch `enterprise-audit` (FAST) on the SHA, a workflow action the auditor did not take.
- Decision: indirect evidence accepted (basis restated in the record), LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

### D-W2-9 AHE-G3 (W2 part) and W2 exit
- Recommendation: RECORD the W2 part of AHE-G3 as accepted (LAB), conditional on D-W2-1..8 being ACCEPT. Do not record AHE-G3 itself closed (the W3 part is open), do not claim AHI-ADAS-90, and record no ADAS phase as closed by W2 alone.
- Consequence of ACCEPT: AHS-W3-05 may take the W2-CERT SHA as its entry. Consequence of no record: AHS-W3-05 stays blocked; W3-01 is not affected.
- Decision: RECORDED (W2 part of AHE-G3 accepted), LAB scope, 2026-12-26; [decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md).

## Record format for the authority's decision

State per item the chosen option, date, authority, the binding SHA `d4f55a40f6fe446c329af9e14aede1cb1e73de89` and "LAB scope", and cite this request and the report. The AHS-W2-09 criterion "the authority records formal acceptance" is met only by a record that states ACCEPTED per item.
