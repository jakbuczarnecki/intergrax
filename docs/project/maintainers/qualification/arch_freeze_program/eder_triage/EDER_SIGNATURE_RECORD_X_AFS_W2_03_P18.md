# EDER signature record X: Seven individually verified residuals (D-0632, D-0729, D-0748, D-0749, D-0760, D-0778, D-0779)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: X. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Seven rows that were verified one by one: live Path B stays deferred (D-0632); dependency records stamp gap narrowed to SCHED-01 (D-0729); COMPAT-X R5 closed on one gate and the full suite not run (D-0748); the live Redis matrix is tracked freeze debt (D-0749); no per-certification GOV-X2 replay (D-0760); implementer identity is a self-declared label (D-0778); FRZ-AUD-10 rests on the OD-ENT-02 compensating control (D-0779).

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: the narrowed residual named in each row). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Per row in the table; D-0779 depends on the compensating control OPEN-BP-01 accepted by the separate record for D-0171. D-0760 rests on a delegated sub-decision whose authority is untracked; the separate ratification record covers the delegated decisions.
- Review trigger: Per row: SCHED-01 stamp, a full COMPAT-X run, a live Redis run, a per-certification GOV-X2 replay, cryptographic identity, required status checks, or the live Path B qualification.
- If the Operator refuses: The seven rows stay undisposed or deferred.

## Rows (7)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0632"></a>`EDER-D-0632` | FIND-PATHB-LIVE: No false global PASS (FRZ-PRD-01/02) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:27@db1b95e58 FIND-PATHB-LIVE INFO, FRZ-PRD-01/02, "Dimension B deferred", owner operator; live qualification still deferred (roadmap L259) | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0729"></a>`EDER-D-0729` | Dependency records W7/W8/SCHED-01 not stamped | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | roadmap SCHED-01 row (L472@db1b95e58) still "no independent SCHED-01 acceptance stamp"; W7/W8 rows (L2074/L2075) now CLOSED; HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:31 calls SCHED-01 CLOSED (record conflict). Narrowed to SCHED-01 | CONDITIONS / MEDIUM | HARNESS (CONFIRMED) |
| <a id="eder-d-0748"></a>`EDER-D-0748` | R5 closure on one gate; full COMPAT suite NOT RUN | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:1040: one R5 gate, 1 passed, full COMPAT suite NOT RUN; roadmap COMPAT-X row still CLOSED | CONDITIONS / MEDIUM | COMPAT-X (CONFIRMED) |
| <a id="eder-d-0749"></a>`EDER-D-0749` | Live Redis behavioral matrix is tracked freeze debt | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:506 "TRACKED FREEZE DEBT" and :470 (live matrix skipped when Redis is absent) | CONDITIONS / MEDIUM | COMPAT-X (CONFIRMED) |
| <a id="eder-d-0760"></a>`EDER-D-0760` | No per-certification GOV-X2 replay; catalog-witness supply chain only | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | roadmap SKILL-X row L570@db1b95e58: "no per-certification full GOV-X2 replay (EC2)"; acceptance is delegate sub-decision OD-SKILLX-A in CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md; the delegation record stays gitignored (line 7); Operator ratification by name still missing | CONDITIONS / MEDIUM | DOMAIN:SKILLS (CONFIRMED) |
| <a id="eder-d-0778"></a>`EDER-D-0778` | Implementer identity is a role label; role separation is a 3-string inequality check | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | scripts/governance/iiac_verifier_common.py:195-241@db1b95e58 (check_roles, 00c5da6b8) now adds normalized-identity equality, component-overlap and agent-id equality checks; identities remain self-declared labels, no cryptographic proof. Narrowed, not resolved | CONDITIONS / MEDIUM | ENT-AUDIT-X (CONFIRMED) |
| <a id="eder-d-0779"></a>`EDER-D-0779` | FRZ-AUD-10 rests on compensating control (OD-ENT-02) while required status checks remain absent (OPEN-BP-01) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | verified live 2026-12-13: classic branch protection API for development returns 404; active ruleset "Protect development" (id 26771061) holds only deletion and non_fast_forward, no required status checks, no required pull request. Compensating control OD-ENT-02 unchanged (see EDER-D-0171) | CONDITIONS / MEDIUM | ENT-AUDIT-X (CONFIRMED) |

## Source identifiers of the rows

Identifiers only, added with the recorded decision so that the register's decision-record check (ECS-S3-14) can find the row's origin in this tracked record. No term above changed.

| Row | origin id | entry id |
|---|---|---|
| `EDER-D-0632` | G1a-0025 | FIND-PATHB-LIVE |
| `EDER-D-0729` | G4-0381 | A2-LIM-0382 |
| `EDER-D-0748` | G4-0403 | A2-LIM-0404 |
| `EDER-D-0749` | G4-0404 | A2-LIM-0405 |
| `EDER-D-0760` | G4-0425 | A2-LIM-0426 |
| `EDER-D-0778` | G4-0467 | A2-LIM-0468 |
| `EDER-D-0779` | G4-0468 | A2-LIM-0469 |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card X accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)
