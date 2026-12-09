# ARCH-FREEZE Operator launch packet (sign-ready) - historical

> **Historical (T-IGX-152-B, MEP-AF2 Appendix V7 N11):** not a signing surface. Open items are tracked in the [decision register](../../docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) (section "ARCH-FREEZE execution contract (E-1..E-15, 2026-12-05)") and in [`AF_EXECUTION_AUTHORIZATION_RECORD.md`](../../docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md) (Operator items).

Companion to [`ARCH_FREEZE_ROADMAP_PLAN.md`](ARCH_FREEZE_ROADMAP_PLAN.md) section 3. Prepared 2026-12-04 by the ARCH-FREEZE orchestrator at `development` @ `3334f1706`. Every digest below was recomputed with `scripts/governance/plan_digest.py` and checked with `scripts/governance/verify_plan_approval.py` in the read-only worktree `D:\Projekty\_wt\intergrax\integrate-af-batch-1`.

The orchestrator signs nothing (MEP:689). Answer each item with its ID and a word (for example `P-1 043-J: APPROVE`). A docs writer session then records your words verbatim as `Approved: operator @ <timestamp>` lines with the digest; no other text is written on your behalf.

## P-1 Re-approve current plan digests (W3 product tickets)

`verify_plan_approval.py` fails for these five: the plan file changed after the recorded approval.

| Ticket | Current digest (approve this) | Recorded digest | Cause of mismatch | Unblocks |
|---|---|---|---|---|
| T-IGX-043-J | `2c88a607ada7fece72556d8444d48bdf91625bd1f5bca9aac19ccd34d8a66def` | `3f0265cd…` (2026-11-21) | plan edited after approval (latest `30d05b0cf`, AF-W2-CLOSURE-03, 2026-11-27: OP-B test rows) | S1.1c BND-06 |
| T-IGX-051-C | `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3` | `c91d7ca4…` (2026-11-21) | plan edited 2026-11-21 (fala 5 regression replay records, `93a425016`) | S1.2a TRUST |
| T-IGX-051-F | `75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de` | `8c9936aa…` (delegate 2026-11-24) | plan edited by `30d05b0cf`: +1 line (OP-B test row) | S1.1e DEBT-04 |
| T-IGX-051-G | do **not** approve `2ce4723e…` yet: L-04 drafts an amendment (OP-B red-first section; RW_PLAN:193 shows the current prefix red is FileNotFound, not behaviour) | `d4e9005e…` (delegate 2026-11-24) | plan edited by `30d05b0cf`: +1 line (TYP-05 test row) | S1.1d TYP-05 |
| T-IGX-065-A | `3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3` | `2d916c97…` (2026-11-23) | plan unchanged since `4f0013067`; the recorded digest never matched the canonical file | S1.3e |

Recommendation: APPROVE 043-J, 051-C, 051-F, 065-A now. Review aid: `git diff <approval commit> 3334f1706 -- governance/tickets/plans/PLAN_T-IGX-<id>.md`.

P-1b, T-IGX-051-G Operator choices required before implementation (051-G plan §4, ticket:13; OD-AF-11 itself is DECIDED: ratchet on `intergrax/contracts/**`):
- Any/object baseline: you approve a **method**, and the counts come back to you once: recommended = the mechanical scan re-run at the implementation pin (it gave 164 / 352 at `fc2ccb73`); the implementer records the re-measured counts in the ticket and they are frozen in `typ_ratchet_baseline.v1.json` only after your one-word confirmation of the numbers (051-G plan :67 requires operator-selected counts). Alternative: the OD-AF-11 packet numbers 138 / 357 as given.
- TYP-05 reduction target (string-keyed dispatch tables; the table count is not yet measured, plan :65): recommended "ratchet: no new tables, count measured at the pin and confirmed by you with the baseline"; alternative: a numeric reduction quota.

P-1c (when L-04 presents them): amendment digests of T-IGX-043-A (FRZ-PLG-05, D-04), T-IGX-051-H (FRZ-DEBT-03, D-03) and T-IGX-051-G (TYP-05 red-first).

## P-2 OD-AF-23 delegation record for `development`

OD-AF-23 is already DECIDED (2026-11-26, register row :171): the S1–S5 standing delegation is re-scoped from `arch-freeze/rw-train` to `development`. But the published `RW_TRAIN_STANDING_DELEGATION_RECORD.md` still names the train (:13) and S3–S5 exist only in a session artefact. Task S0.4 republishes the record to match the decision. Action: sign that docs PR when presented. Recommendation: SIGN (without it every W3 amendment digest comes back to you).

## P-4 Plan approvals and open questions

| Item | Current digest | Recommendation |
|---|---|---|
| T-IGX-052-I (FRZ-FRZ-10 guard prep) | `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922` (recorded, no Approved line) | APPROVE |
| T-IGX-052-E (ECAP-EXEC, DP-54 = YES) | `1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586` (not yet recorded in ticket) | APPROVE; S1.4a records the digest line |
| T-IGX-053-H (PT-S05) | `4293c550dd7717c1d9cf812f51d77d7e215c4be42cdab7bd891ad1fc7ee14c58` (not yet recorded) | APPROVE after S1.4a finalises the plan; re-present if the digest changes |
| T-IGX-053-I (PT-S06) | `8b0330ddc96d78487495d867122f58ce0f6170cdca19485803871f26fabc439d` (not yet recorded) | as 053-H |
| T-IGX-052-B (manifest drift gate) | `8e1f800980ce9454d3ddac4f55b9d1a77aba564b0893e87cf59fcbce1c5efd51` (not yet recorded) | as 053-H |
| K3 CI held-path guard | no ticket yet (S1.4a) | approve when presented |
| KR-FIX tickets KR-15..19, KR-24 | no tickets yet (S1.4c) | approve when presented |
| T-IGX-051-N questions | Q-AB-02 / GM-AB-1 (needed before Part B), Q-AB-04, Q-AB-06, Q-AB-07 (ticket :32, :92) | answer per the ticket's draft defaults (Q-AB-06/07: follow-up node `T-AF2-RW-SUPPLY-STRICT` before freeze) |
| WP12 open questions | per `WP12_OPEN_QUESTIONS.md`; Q15 per row is gate-meaning (DP-60) | answer the still-open rows; Q01/Q11/Q12/Q14/Q15/Q17 already dispositioned |

## P-5 Integration path

Until G2 only AF-CLOSE merges product changes into `development` (MEP:945, D-2). The D-3 orchestrator merge-only override is recorded (register :121) but not in force without your signed change to `governance/agent-control-plane/role_registry.yaml` (register :142). Push, PR merge and branch integration stay human (core rules).
- A (recommended): agents hand over each V-PASSed branch SHA (with its ledger settlement) and the batch-1 recipe; you create the AF-CLOSE batch PR and merge it (merge commit, no squash/rebase). No agent creates PRs, merges or integrates.
- B: sign the role_registry change that puts D-3 in force (the orchestrator merges into local `development`, you push).

## P-7 OD-AF-17 (must be answered before G2)

Recommended A: baseline JSON on the identity allowlist; edit of `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` lands in S2.7 before `scripts/` freezes at G2 (MEP:960). Answer A or B.

## P-8 Reconcile AF-A5 amendment A1 with the freeze

You approved A1 of T-IGX-078-D (digest `3b080450baa1fa9deab1da8ba2366fc2361c15b8954ebff99b535b95a8337345`, 2026-12-04T09:17:30+01:00) while the orchestrator's instruction was "no new implementation". Branch `af-a5-078d` @ `b4a2070f4` (local, 5 commits) holds the FRZ-TEN-02 red-first candidate.
- A (recommended): keep it as the S1.1f candidate: fresh V review, integration after 051-A lands.
- B: discard the branch; S1.1f redoes the work after 051-A.

## P-9 GitHub ruleset stages PT-S01..S03 (S1.6g; human-only)

These change GitHub settings, which agents may not do (core rules):
- PT-S01: enforcement trial on `refs/heads/enforcement-trial/**`.
- PT-S02: Stage 1, `ent-audit-fast` and `ent-audit-pr-gate` required on `development`.
- PT-S03: Stage 2, adds `ci-smoke` and `evol-x-b4-preflight`.

The DAG rows are AR-45/46/47 (WP12_DAG:62-70). Recommendation: run them in order once S1.6a confirms that none are applied yet. PT-S07 auto-merge is optional (DP-67); recommendation: leave it off, so the node is void. PT-AUD-ENF12 (auditor, P-6) must pass before Stage 3 (PT-S04, S4.6).

P-4 addition: T-IGX-046-H (PT-G01, G2-only gate AST, `plan_pending`). Its digest is presented by S1.4a.

## Not needed now

P-3 (DP-54 re-decision) is optional and not recommended. P-6 (auditor START confirmations, incl. PT-AUD-ENF1 and PT-AUD-ENF12 for S1.6h) and the reserved items (OD-AF-12, FCS, OD-AF-14, ENTRY, OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01, DS-ADM, OD-AF-10, OD-AF-11) come when their stage is reached.

## Minimum to start implementation

- Now, nothing needed: L-01 recon, L-02 review of `af-a5-078d`, L-03 docs/ledger writer, L-04 amendment drafts.
- First product writers: L-06 (051-G) needs P-1b and the 051-G amendment digest (P-1c); L-07 (051-H) needs the 051-H amendment digest (P-1c); S1.1c/S1.1e need P-1 for 043-J/051-F.
- First integration: P-5. P-8 only before `af-a5-078d` integrates; P-7 before S2.7; P-4 (incl. 046-H) before S2; P-9 before S1.6h and S4.6.
