# AFS-W8-06 closure publication

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-06 (do not edit it). Prepared by AFS-W8-06-P476 from the [AFS-W8-05 closure text](AFS_W8_05_CLOSURE_TEXT.md).

`<S>` (`FORMAL_CLOSURE_PUBLICATION_SHA`) is the commit that publishes this text, as merged on `development`: `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` (merge commit of PR 2452). A commit cannot name its own SHA, so the text was published with `<S>` open; the value is filled by the follow-up change AFS-W8-08-P478.

## Closure text

```text
Platform architecture freeze: state CLOSED.
M3 = FCS = af686cd497310f2133eae49caac86428a2a77546. G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999.
R = 24831cb8d05be44ae176e6b7445c55ebad2aa9da. FORMAL_CLOSURE_PUBLICATION_SHA = 1d6173e62b18d0bd141855d4ae7a4a98a6f75312.
Frozen scope: the 225 FRZ rows in 26 families, with the exclusions of section 1.5 of the delivery specification.
Rows that stay OPEN after closure:
  X-1 live-scoped: FRZ-PRD-01, 02, 03, 04, 08, 11, 12; FRZ-REG-08; FRZ-REL-03, 05, 08, 09, 10, 11; FRZ-SEC-01, 04, 09.
  X-1 exclusions by decision, not PASS: FRZ-DEBT-02, FRZ-DOC-06 (OD-AF-118 point 4; OD-AF-109).
N/A with evidence: FRZ-PLG-02.
Rows FRZ-FRZ-01, 02, 09, 10, 13 are PASS within the scope limits recorded in OD-AF-123. The AFS-W8-03 audit verdicts
are PASS_SCOPED, not unscoped PASS.
Declared residuals and deviations from specification text, accepted by OD-AF-124, to be repaired after CLOSED:
  DF-305: rows FRZ-EVOL-01, 06, 07, 08, 09, 10 keep SCOPED labels (limitations LIM-01 to LIM-07), although the
    specification says SCOPED is never final.
  DF-307: scripts/qualification/ent_audit_x_formal_closure_preflight.py (stage preflight of ENT-AUDIT-X) fails.
Other declared residuals and limitations: the table in the W8-04 dossier; they are not PASS. Among them, roadmap row
QUAL-X-P0 is not CLOSED (DF-306).
NOT RUN: one platform test on the new ladder pin (needs pytest, no consent). It is not a PASS.
Decisions: OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b (baseline part; section 16 handoff open), applied by OD-AF-123;
OD-AF-122 step 7, upheld by OD-AF-124.
Not claimed: production readiness (enterprise or data-intensive), live qualification, scenario readiness
(post-freeze gate SCENARIO-READINESS-X).
```

Records: [admission dossier](../ARCH_FREEZE_W8_ADMISSION_DOSSIER.md), [OD-AF-123](../operator_decisions/OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md), [OD-AF-124](../operator_decisions/OD-AF-124-TWO-RESIDUALS-AND-CLOSED-UPHELD-AF686CD4-2027-01-01.md), [deferred findings](../ARCH_FREEZE_DEFERRED_FINDINGS.md), [node ledger](../ARCH_FREEZE_NODE_LEDGER.md).

## Validator runs before publication

Run on 2027-01-01 in the publication worktree at head `6692746d37c4ecf90f6d107e343850f0b19a984d` plus the documentation edits of this change. These are **not** the runs at `<S>`; those are owed. The set is the one of OD-AF-124 orchestrator decision (a).

| Check | Result |
| --- | --- |
| `arch_freeze_ladder_check --head HEAD`, without `FORMAL_CLOSURE_PUBLICATION_SHA` in `--require` | exit 0 |
| the same with `FORMAL_CLOSURE_PUBLICATION_SHA` required | exit 1, that row missing (expected until the follow-up writes it) |
| `verify_held_path_freeze --head HEAD` | exit 0 |
| `arch_freeze_counters --expect closed` | exit 1 on exactly `FRZ-DEBT-02`, `FRZ-DOC-06` (tolerated, OD-AF-118 point 4); 205 PASS, 19 OPEN, 1 N/A, 0 BLOCKED, 225 rows |
| `eder_freeze_counters.py --check` | exit 0; 1073 rows, PARTIAL 0, `freeze_ready` true |
| `check_arch_freeze_manifest_drift.py check` | exit 0 |
| `verify_arch_freeze_plan_traceability` | exit 0 |
| `lint_iiac_closure_regex` (default targets) | exit 0; 17 files, 0 matches |
| `evol_x_closure_publication_preflight.py` (gates A and B) | exit 0 |
| `ent_audit_x_formal_closure_preflight.py` | exit 1 (declared residual DF-307) |
| `verify_iiac_policy_activation --require-in-force` | exit 0; `IN_FORCE_PRODUCT_CERTIFIED` at HEAD |
| `verify_iiac_audit_manifest <RB-2 G9 manifest> --require-handoff-template` | exit 0 |
| `verify_iiac_role_separation <RB-2 G9 manifest> --strict-product-diff` | exit 0 |
| `verify_iiac_manifest_artifacts <RB-2 G9 manifest>` | exit 0, 0 warnings |
| `verify_iiac_manifest_corpus` | exit 0; 61 manifests |
| `verify_iiac_g0_inventory_completeness` | exit 0 |
| `verify_iiac_delegation_refs governance/tickets/T-IGX-*.md` | **exit 1**; 28 errors, 240 warnings, on exactly the 28 tickets named as historical residue in [`AFS_W2_06_IIAC_VALIDATOR_HARDENING_RECORD.md`](../../AFS_W2_06_IIAC_VALIDATOR_HARDENING_RECORD.md) (D2 allows only these) |
| `verify_ebh7_p03_immutable_evidence.py --mode identity` from M3 to `6692746d37` | exit 1 on exactly eight documentation paths (tolerated, OD-AF-118 point 3, OD-AF-121) |
| `git diff --name-only` G2..R outside `docs/` | empty |
| `git diff --name-only` M3..`6692746d37` outside `docs/` | only `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` (baseline promotion, OD-AF-16b-EXEC) |
| `gh ruleset check main` | required checks `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; pull request rule, no deletion, no non-fast-forward |

Not run: `ecap_section_2c_gate` (needs the off-git report; N6 rests on the AFS-W7-03 record), the AFS-W8-01 audit run for N11 (record plus equivalence, OD-AF-124 orchestrator decision (b)), any pytest run named above as not run, and any CI dispatch.

## Still to be written after `<S>` exists

1. Ladder row `FORMAL_CLOSURE_PUBLICATION_SHA`.
2. The OD-AF-122 step 7 application record naming `<S>`, after the terminal checks pass at `<S>`.
3. `<S>` in the closure text.
4. AFS-W8-07 handoff record and fields (the open part of OD-AF-16b).
5. AFS-W8-08: N1-N12 re-verification at `<S>` and the N13 result.

If a terminal check at `<S>` fails beyond the declared residuals, OD-AF-122 does not cover it and the orchestrator returns to the Operator.

Written by the follow-up AFS-W8-08-P478 (the list above is the text at publication): item 1 in the [ladder](../../ARCH_FREEZE_SHA_LADDER.md); item 2 in [OD-AF-125](../operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md); item 3 above; item 4 in the [handoff record](../ARCH_FREEZE_ECAP16_HANDOFF.md); item 5 in the [terminal verification record](AFS_W8_08_N13_TERMINAL_VERIFICATION.md).
