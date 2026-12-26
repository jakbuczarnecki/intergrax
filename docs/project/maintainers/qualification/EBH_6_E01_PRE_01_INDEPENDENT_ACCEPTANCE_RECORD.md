# EBH-6 — E01-PRE-01 Independent Acceptance Record

## Qualifier dated 2026-12-26 (OPD-120): accepted by the Operator, not independent

This record is **accepted by the Operator, not independent** (Operator decision OPD-120, [`OPERATOR_DECISIONS_2026-12-26.md`](enterprise_campaign/OPERATOR_DECISIONS_2026-12-26.md), finding `EQOA-A2-029`). The auditor behind it is unknown and no independence basis is recorded. Wherever this record says "independent" (including its title, its file name and the text kept below as history), read that wording as the historical label, not as a current claim of independence. The verdict, the SHAs and the scope limit are not changed by this qualifier.

| Field | Value |
| --- | --- |
| **Task** | E01-PRE-01 — pre-cert evidence acceptance (19 T2 bundles · 133 A–J pairs) |
| **Verdict** | **PASS (SCOPED)** — Protocol 03 B1–B5 pre-cert replay; accepted by the Operator, not independent (OPD-120, 2026-12-26). Earlier wording: ~~independent Protocol 03 B1–B5 pre-cert replay~~ |
| **TEST_EXECUTION_SHA** | `f27bfaf2fa42eba1e114b30982d4682cf1578df7` |
| **EVIDENCE_PUBLICATION_SHA** | `3c8e6122d48f61651494d17e3163cb036d757b4e` |
| **Mechanical evidence** | Final B5 replay: 275 qual · 10 L9 · 11 T2 gap · 25/25 primary gates · [`final-b5-replay-attestation.json`](ebh_6_p03_independent_replay/final-b5-replay-attestation.json) |
| **Date** | **2026-10-29** |
| **Supersession note** | The per-bundle `independent_disposition` value `PENDING` in [`final-b5-replay-attestation.json`](ebh_6_p03_independent_replay/final-b5-replay-attestation.json) (line 10) is superseded by this E01-PRE-01 acceptance (accepted by the Operator, not independent, OPD-120; earlier wording: ~~independent acceptance~~). The JSON file is not edited. |
| **Scope limit** | EBH-6 architecture recertification only — **not** global platform FRZ PASS · **not** PROD-Q live slice · **not** ARCH-FREEZE |

**Does not** waive later-stage exclusions documented on roadmap (`DUP-X`, `ROADMAP-REPLAY-X`, `EBH-7`, live **PROD-Q**, etc.).
