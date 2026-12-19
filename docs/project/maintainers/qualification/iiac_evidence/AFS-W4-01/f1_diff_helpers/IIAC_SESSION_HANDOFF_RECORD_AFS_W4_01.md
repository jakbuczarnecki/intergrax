# IIAC Session Handoff Record - AFS-W4-01-R1 (F1 diff helper fix)

| From | To |
|---|---|
| `independent-quality-auditor` (Session B) | Operator / Certifier |

- **Stage ID:** `IIAC-GOV-1`
- **Verdict:** `PASS`
- **Policy Version:** `IIAC-2026-11-05.1`
- **Audited Implementation SHA:** `d3423efbbb2de211c3a1efa07d08d4d98019dfc9` (tree `4371880f47750ea6974eedeea739de946acb20d8`)
- **implementation_session_id:** `local_c5060c4a-b621-4b84-8571-5809de57e900`
- **auditor_session_id:** `IIAC-AFS-W4-01-R1-SESSION-B-2026-12-16`
- **certifier_session_id:** `IIAC-AFS-W4-01-R1-CERT-2026-12-16`

## Handoff Instructions

1. Certifier publishes this evidence bundle and fills the manifest pins (audit_execution_sha, evidence and certification publication SHAs).
2. Rebind of the activation record follows the PASS; until then `--require-in-force` reports ACT-N11 on `scripts/governance/iiac_common.py` (expected).

## Limits

- `process_enforced` assurance level.
- No ARCH-FREEZE ladder rung (G2/R/FCS/M3) is set by this audit.
- Auditor wrote no activation record, OD file or manifest with SHAs; modified no tracked file; did not push.
