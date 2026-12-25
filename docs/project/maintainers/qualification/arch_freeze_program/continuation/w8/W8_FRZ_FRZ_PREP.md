# W8-04 FRZ-FRZ admission dossier skeleton

**DRAFT — no outcome claimed.** SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-04 and Part IV (N1-N12). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

The dossier references every N1-N12 evidence item. It admits nothing.

| N | Condition (short) | Evidence to reference | Reference | State |
| --- | --- | --- | --- | --- |
| N1 | ladder records complete (AUDIT_BASELINE_2, G2, R, FCS, M3, AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION, RB-2 phases, pre/post-freeze ENT baselines; FORMAL_CLOSURE_PUBLICATION follows) | `ARCH_FREEZE_SHA_LADDER.md`; ladder check output | open | open |
| N2 | ancestry; `git diff G2 R` docs only; held paths at FCS and product tree at M3 equal G2; identity violations empty; baseline JSON only through OD-AF-17 A | R and FCS records; held-path verifier output | open | open |
| N3 | predecessors CLOSED with RM@499 independence (SKILL-X, TOOL-LIFE-X, DIST-SCALE-X, EBH-7, ROADMAP-REPLAY-X, DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X) | AFS-W6 verdicts (`w6_audits/`) | open | open |
| N4 | architecture-scoped OPEN = 0, BLOCKED = 0; TEN PASS; only X-1 OPEN; 225/26 | counter report | open | open |
| N5 | VBN 2.1-2.7 and SQLite annex, 7 verdicts at M3 | AFS-W7-04 | open | open |
| N6 | ECAP 2.C PASS at M3; FREEZE exit 0; BLOCKER, unclassified, expired debt = 0 | AFS-W7-02, W7-03 | open | open |
| N7 | EDER frozen; residual qualification accepted | EDER records; AFS-W7-10 | open | open |
| N8 | manifests frozen and drift-gated | `manifests/FINAL_INDEX.json`; drift check output | open | open |
| N9 | IIAC IN_FORCE bound to G2; validators exit 0; `_CLOSURE` lint clean | activation record; verifier output | open | open |
| N10 | required checks LIVE on `main`, negative and positive trials, PT-AUD-ENFA PASS | AFS-W4E records | open | open |
| N11 | post-freeze policy active and verified | PFP-VERIFY record | open | open |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b recorded | decision register rows | open (all three OPEN at `0acf45a0dd`) | open |

Rows of the FRZ-FRZ family and their statuses are read from the checklist at the admission SHA; at `0acf45a0dd` 12 are OPEN and 1 is PASS — SCOPED.
