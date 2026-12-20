# IIAC Session Handoff Record - ARCH-FREEZE RB-2 at G3 (AFS-W4-02)

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) and `certification-governance-agent` | Operator / activation delegate |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** `PASS`
- **Policy Version:** `IIAC-2026-11-05.1`
- **Audited Implementation SHA (G3):** `eb81d8fd5a9b476288756109799cf27eb298e986` (tree `e304c3182c75a952232016278b9312ae7a717c1a`)
- **Previous audited G2:** `bcb445293091656b47c22d6589b23398c0c23666`
- **auditor_session_id:** `a43f7903eb12d85d8`
- **implementation_session_id:** `af2624e8c1c51d1bf`
- **certifier_session_id:** `af61ac168442be690`
- **activation delegate:** to be named in the OD-AF-12 record; must differ from the certifier `af61ac168442be690`.

## Handoff Instructions

1. The certifier verified the auditor outputs and bound the implementer and certifier session ids. `evidence_publication_sha`, `certification_publication_sha` and `audit_execution_sha` stay at the audited G3 commit (publication SHA unknown before merge); rebind them at publication if required.
2. The activation delegate (a later, separate session) performs the activation record update; this record writes no operator decision, OD file or activation record.
3. Artifacts: dossier, findings, test matrix and `audit_scope.json`; digests are bound in `iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G3.json`.

## Limits

- `process_enforced` assurance level.
- Sets no ARCH-FREEZE ladder rung (R/FCS/M3) and activates nothing.
- The certifier verified the auditor outputs (findings: 0 BLOCKER/CRITICAL/MAJOR/MINOR; dossier sha256 `793919c9bfff44bde3336b15dc47e7ff30f805aa4795ce6c320d828cb9c2bd59`); it ran no product tests.
