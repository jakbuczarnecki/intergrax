# IIAC Session Handoff Record - ARCH-FREEZE RB-2 at G6 (AFS-W7-05)

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) | Certifier, then Operator / activation delegate |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** `PASS`
- **Policy Version:** `IIAC-2026-11-05.1`
- **Audited Implementation SHA, G2 candidate (pin by the delegate under OD-AF-51 pending at audit time):** `ac333eac83a428f0db1f986fe63234cfb826320f` (tree `0d24673a8c6912150763e363e8e57d82e831c000`)
- **Delta round:** 2026-12-24 (AFS-W7-05-P61); supersedes this record's binding to the void candidate `3369b19d159fece383f96c6abb856ae0f4045bf8`
- **Previous audited G5:** `a07699795568a1778e1e7a49528eaccc4d3ee721`
- **auditor_session_id:** `aed9407bdd783b333`
- **implementation_session_id:** `ae4731b86e48c982b`
- **certifier_session_id:** `a52480d181289aa81`
- **activation delegate:** to be named in the OD record; must differ from the certifier.

## Implementer sessions of this delta (as given to the auditor)

- Integrator of the package head: `ae4731b86e48c982b`
- Other implementer sessions: `a786083f71774952f`, `a5037e071d9618790`, `ace4253f909cc4085`, `a723114c2fe61a1da`, `af0da29c082b09b52`, `a0295563d3fbe4cde`, `ab1f65b7856e0158f`, `a26d09046dc20a520`, `aac1feb88e6ba6658`, `aae7a6b7c104481da`, `a2a58ee29355e01a9`, `a60a786b38e7b41ee`, `a6576cd0408920fbb`, `a5c0f25993c660e19`, `a6e2e3899ea272f37`, `a4e6a9b158127162d`
- Repair of `212fe74d52`, `afa2dc63fd`, `ac333eac83`: a separate repair session (not the auditor, certifier or pin delegate, as stated by the coordinator); its id was not given

The auditor id `aed9407bdd783b333` is none of them; the auditor authored none of the audited changes. Limitation: commits carry no session ids, so which session produced which commit cannot be verified from the repository.

## Handoff Instructions

1. The certifier confirms the carried-over first-round evidence (dossier section 8.4), verifies the auditor outputs and binds implementer and certifier session ids and the publication SHAs.
2. The pin of the G2 candidate and any activation record update belong to their delegates and the Operator. This record writes no operator decision, OD file or activation record.
3. Artifacts: dossier, findings, test matrix and `audit_scope.json`; their digests are to be bound in the G6 audit session manifest.

## Limits

- `process_enforced` assurance level.
- Sets no ARCH-FREEZE ladder rung (R/FCS/M3) and activates nothing.
- Writes no Operator decision.
- G2 candidate (pin by the delegate under OD-AF-51 pending at audit time); candidate-stage CI was still running.
- Findings: 0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR, 2 INFO (F-G6-01 accepted limitation OD-AF-49; F-G6-02 limit of the merge guard citation check).
