# IIAC Session Handoff Record - ARCH-FREEZE RB-2 at G5 (AFS-W7-05)

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) | Certifier, then Operator / activation delegate |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** `PASS`
- **Policy Version:** `IIAC-2026-11-05.1`
- **Audited Implementation SHA (G5, proposal awaiting Operator ratification):** `a07699795568a1778e1e7a49528eaccc4d3ee721` (tree `4a3d510c0bc9ff22f3abbd9fd9d177b4d765d1d8`)
- **Previous audited G4:** `f44172574291fed6d0ed6a34847520c8be439077`
- **auditor_session_id:** `ac51cd048bc553f11`
- **implementation_session_id:** `a402d8ebf5a620aee`
- **certifier_session_id:** `a03533454b99c0bba`
- **activation delegate:** to be named in the OD record; must differ from the certifier `a03533454b99c0bba`.

## Handoff Instructions

1. The certifier verifies the auditor outputs and binds implementer and certifier session ids and the publication SHAs.
2. The Operator ratifies (or not) the G5 pin; the activation delegate (a later, separate session) performs any activation record update. This record writes no operator decision, OD file or activation record.
3. Artifacts: dossier, findings, test matrix and `audit_scope.json`; digests are bound in `iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G5.json`.

## Limits

- `process_enforced` assurance level.
- Sets no ARCH-FREEZE ladder rung (R/FCS/M3) and activates nothing.
- Findings: 0 BLOCKER/CRITICAL/MAJOR/MINOR.

## Binding note (2026-12-21)

The certifier bound the implementer and certifier session ids after publication; the first published version omitted them. No verdict, finding or digest of the audited evidence changed.
