# AFS-W8-05 closure text (OD-AF-15)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-05 (do not edit it). Taken from the [draft](../continuation/w8/W8_05_CLOSURE_TEXT_DRAFT.md), which stays as a draft record. Applied under the Operator's advance acceptance ([OD-AF-123](../operator_decisions/OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md)).

**Not published.** Publication is AFS-W8-06. `<S>` did not exist when this text was drafted; AFS-W8-08-P478 filled it below after the [publication](AFS_W8_06_CLOSURE_PUBLICATION.md) was merged. The state word is set by the publication. OD-AF-123 binds this file as of commit `72fdb1e9a87d891ef36ec7fc3126f92a6d6fd920`, not this later fill.

## Closure text

```text
Platform architecture freeze: state <state>.
M3 = FCS = af686cd497310f2133eae49caac86428a2a77546. G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999.
R = 24831cb8d05be44ae176e6b7445c55ebad2aa9da. FORMAL_CLOSURE_PUBLICATION_SHA = 1d6173e62b18d0bd141855d4ae7a4a98a6f75312.
Frozen scope: the 225 FRZ rows in 26 families, with the exclusions of section 1.5 of the delivery specification.
Rows that stay OPEN after closure:
  X-1 live-scoped: FRZ-PRD-01, 02, 03, 04, 08, 11, 12; FRZ-REG-08; FRZ-REL-03, 05, 08, 09, 10, 11; FRZ-SEC-01, 04, 09.
  X-1 exclusions by decision: FRZ-DEBT-02, FRZ-DOC-06.
N/A with evidence: FRZ-PLG-02.
Rows FRZ-FRZ-01, 02, 09, 10, 13 are PASS within the scope limits recorded in OD-AF-123 (audit verdict PASS_SCOPED).
Rows FRZ-EVOL-01, 06, 07, 08, 09, 10 keep their SCOPED labels with limitations LIM-01 to LIM-07.
Declared residuals and limitations: the table in the W8-04 dossier; they are not PASS.
Decisions: OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b (baseline part; section 16 handoff open), applied by OD-AF-123.
Not claimed: production readiness (enterprise or data-intensive), live qualification, scenario readiness
(post-freeze gate SCENARIO-READINESS-X).
```

The OPEN row list is the `arch_freeze_counters --expect closed` result with the promotions of this change applied; AFS-W8-06 re-runs it at `<S>`.
