# ARCH-FREEZE Operator decision packet

State: `development` @ 26dcea239 (2026-12-07). Nothing here is decided or signed by this document.
Bases: M-002 `product_scope` (`governance/mandates/M-002.yaml:11-16`), roadmap section 11, decision register (ODR).
Answer form: `D1 A, D2 B, ...`. Decisions are recorded by the Operator (ODR is excluded from M-002).

## A. Needed before G2

| # | Question | Recommendation | Consequence / alternative | Cost | Basis |
|---|---|---|---|---|---|
| D1 | OD-AF-17: where the post-freeze ENT baseline JSON lives under the EBH-7 identity allowlist | A: put the one baseline file on the allowlist in `verify_ebh7_p03_immutable_evidence.py`, independent DP-60 review. Take it before G2 | ODR:95 times the question at W5/W6, roadmap 5.3 and section 11 say before G2; `scripts/` is held after G2, so late = reopen G2 | small | M-002:13 (OD-AF-17) |
| D2 | 051-G baseline and reduction target (Q-TYP05-02) | Confirm `Any` ceiling 138 (measured) and keep `object` at the recorded mechanical pin 352 (measured 358: remove 6 annotations); TYP-05 target: 24 string-keyed tables, 0 new | Accepting 358 closes faster but raises a ratchet. Blocks 051-G, then 078-C | small to medium | M-002:13 ("051-G baseline") |
| D3 | 051-N Q-AB-02 (GM-AB-1): COMPAT-X R3 inventory classifies the new production lifecycle-evidence consumer; R3-P0 allowed set gains the member | Accept | Refusal selects variant R and needs a DS-EXC re-disposition of PDC-D1-R017 | none if accepted | M-002:13-14; T-IGX-051-N |
| D4 | Q-AB-04: which reasons stop serving (`ACTIVE_TRUST_EVIDENCE_UNAVAILABLE` is broader than "revoked") | Stop on it too (fail closed): stop set `NO_PRIOR_REVISION`, `ROLLBACK_TARGET_UNTRUSTED`, `ACTIVE_TRUST_EVIDENCE_UNAVAILABLE`, `ROLLBACK_FAILED`, never pointer conflict; construction without a mutation boundary raises | Availability risk when the evidence store is down; alternative: stop only on revoked and expose degraded health | small | same |
| D5 | Q-AB-06 and Q-AB-07: strict entry points that accept a lab composition; shipped GCA strict path has trust admission `NOT_COMPOSED` | Approve the draft default: follow-up node `T-AF2-RW-SUPPLY-STRICT` before freeze | Without it EX-D1-02 stays open on the shipped strict path | medium | same |
| D6 | 043-F Operator-personal CONFIG-X scan extension (gate meaning) | Approve as scoped in the roadmap 5.1 row | Silent vendor slug defaults stay invisible to FRZ-CFG-02/06/08 | medium | M-002:14; T-IGX-043-F |
| D7 | 044-F digests (PT-E05) | Sign after the independent review of the landed content | Blocks the PT-E05 close | small | M-002:14 |
| D8 | Rulesets PT-S01..S03 and their timing | Operator applies them before G2 (roadmap 5.5 text), or states that they are post-FCS Part B | Roadmap lines 97 and 181 read differently | Operator only | M-002:15 (GitHub settings) |
| D9 | Documentation owner items PT-D01 (H18/H19), PT-D05 (AR-24 labels), PT-D06 (H04 facts), PT-D07 (H34), PT-R03 triage, PT-V05 (AR-13) | Rule that they gate LOCK-FREEZE-SHA, not G2 (roadmap line 93), and name the owners then | Otherwise they block G2 | facts from the Operator | node ledger 255, 308-315 |

## B. Product contract questions

| # | Question | Recommendation | Basis |
|---|---|---|---|
| D10 | EX-D5-03: bind MVP promotion authorization to a promotion subject. Today any ticket with an `Approved:` line passes `check_mvp_promotion_gates.py`, from the working tree | Dedicated record `governance/promotions/<id>.md` (protected, Operator merge) with `## Promotion subject` (Agent, Version, revision digest, Source stage, Target stage); verifier reads it from `origin/development`, exact match, fail closed; `change_ticket_ref` names it. Cost: one Operator merge per promotion, existing tests rewritten; `governance/merge_policy/` change is outside M-002 | PDC residual row: "The Operator names the binding" |
| D12 | D5-R002: no code loads golden dataset content (no `storage_ref` reader). How to close (D5 owner plus independent acceptance) | A: not applicable while no consumer exists, with the reachability gate of PR #1022 as the standing condition. B: register repo golden fixtures as assets with pinned digests and make loaders verify (needs a digest owner). C: retire `GoldenDatasetAsset` in favour of `EvalDataset` | PDC-D5-R002; T-IGX-189-A |
| D13 | NT-PRD-08-2 / FRZ-PRD-08: admission of PIS CREATE history. PROD_Q_R1_R7_Q decision 02 forbids production admission code without a trust anchor independent of both store files; gates D03-A (anchor backend), D03-B (global PIS/dispatch), D03-C (continuity protocol) are open | A: ratify D03-A/B/C, then enforce a typed `create_work` verdict at `GovernedProviderInvocationDispatchGate` (full protection, highest cost; anchor backend must respect freeze C10/C15). B: amend decision 02 for an interim deny while a PIS-only CREATE exists (small; misses restored or rolled-back stores). C: deny all strict `create_work` until the anchor exists (cheap, complete, stops production CREATE). PR #1023 delivers only the offline inventory | PROD_Q_R1_R7_Q decisions 01-03; T-IGX-190-A |
| D11 | OD-AF-10 residuals after the RW train | Decide after PT-Q02 (audit-dependent) | ODR:92 |

| D14 | PT-G01 construction gate S9 (A3-026): no tracked text names its constructor set | Name the set (the ARCH-FREEZE B7 owner proposes it from the composition roots, Operator confirms); alternative: downgrade the claim and record S9 as residual | node ledger; T-IGX-193-A |

## C. Later, no action now

OD-AF-12 (at G2), FCS, OD-AF-14/M3, ENTRY, OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01/DS-ADM, WP12 Q15 per row, PT-S04..S06, expected-red entries.

## D15. EBH-5 SQLite touchpoint class (before G2)

`intergrax/runtime/governance/sqlite_execution_metrics_store.py` is missing from the EBH-5 SQLite touchpoint registry (3 red gates). Recommend `FIXED_SUBSTRATE`, as for the other SQLite contract implementations; the label claims ratification, so an owner must name it. Alternative: `INTERNAL`. Consequence: gates stay red until decided. Cost: small.

## Operator merge needed (not a decision)

None open (#1025, #1029, #1032 merged 2026-12-07).

## D. Pending technical results

051-B remainder, KR-20, KR-15, 043-C fix, CLOSED-WORLD, 051-I e2e: in implementation. Only points that existing contracts do not answer will be added above.
