# IIAC session handoff record - EVOL-X post-closure delta PCD-02 (ticket T-IGX-385-A)

**Policy:** `IIAC-2026-11-05.1`

**Provenance:** written by the auditor session `local_254d2c6c-88e8-408d-9646-89669e421677` at audited SHA
`47952a9ef70d69d54717064cbc2fc76f18938f93`. The auditor does not sign for the Operator. The Operator attestation
boxes below are left unticked and this record carries no handoff approval line: a separate session commissioned by
the Operator adds both BEFORE the publisher commits these bytes as `audit_publication_sha`. Until then the A-11 lane
fails closed on this record.

## Auditor statement

- Auditor session `local_254d2c6c-88e8-408d-9646-89669e421677` authored neither a0ab4a8f9 (`T-IGX-150-A`) nor
  b933b5605 (`T-IGX-640-A`).
- It was started by orchestration session `local_7e15d480-d33f-4872-9038-9f34a6df81bf`, which is itself a child of
  the `T-IGX-150-A` implementer session `local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05`.
- Verdict: `PASS_SCOPED` (see `PCD_02_AUDIT_DOSSIER.md`, `findings.json`).

## Operator attestation

- [x] `implementation_session_id`: `local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05`
- [x] `auditor_session_id`: `local_254d2c6c-88e8-408d-9646-89669e421677`
- [x] `certifier_session_id`: `session:certification-governance-agent:PCD-02`

## Operator signature line

Approved handoff: operator @ 2026-12-08T06:40:34+01:00

**Delegated entry, not typed by the Operator.** The boxes above and the approval line were entered by session
`local_119f1de0-5373-4145-8819-0ceaf40347cf` as the Operator's commissioned delegate (IIAC Amendment 01, R-6). The
plain `operator` form is used because the commissioning question named that exact line and the A-11 lane accepts no
other form (Amendment 01, S-2). The provenance paragraph at the top describes the record as the auditor left it.

- Commission (2026-12-08, chat of orchestration session `local_7e15d480-d33f-4872-9038-9f34a6df81bf`; English
  rendering): "I commission the audit and the signature." The original, in Polish, was "Zlecam audyt i podpis". It
  answered an escalation that asked for a separate PCD-02 auditor session and for the line
  `Approved handoff: operator @ <time>`, and recommended that the Operator commission its entry. This session read
  that question and answer in the orchestration transcript before signing. `Expires`: none stated.
- R-2 statement: this session is new, is dedicated solely to the PCD-02 signature and the certification of the same
  stage (R-4), is not a continuation of any other session, and is not an implementation session; it implemented and
  audited nothing in this delta. It was started by the orchestration session named above, which is itself a child of
  the `T-IGX-150-A` implementer session.
- Certifier identity: this host session is the one that acts as `session:certification-governance-agent:PCD-02`. It
  differs from both implementer sessions (`local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05`,
  `local_7d84470a-b29a-4733-a7b3-3028b5653c9e`) and from the auditor session.
- Checked before signing: verdict `PASS_SCOPED` in the dossier, `findings.json` and the audit manifest; 0 blocking
  findings; the four companion digests in the manifest match the files.
- Assurance level `process_enforced`. This signature is not a certification of PCD-02.
