# W8-06 closure publication

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-06 (N1; hard dependencies W8-05 and W7-22). Acceptance: "validators exit 0 at the closure SHA; ladder complete (N1)."

## Closure text (not for the roadmap before admission; wording is decided under OD-AF-15)

```text
[DRAFT, not published] Platform architecture freeze: state <state>.
M3 = FCS = af686cd497310f2133eae49caac86428a2a77546. G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999.
R = 24831cb8d05be44ae176e6b7445c55ebad2aa9da. FORMAL_CLOSURE_PUBLICATION_SHA = <S>.
Frozen scope: the 225 FRZ rows in 26 families, with the exclusions of section 1.5 of the delivery specification.
Rows that stay OPEN after closure: the live-scoped X-1 rows <list>. N/A with evidence: <list>.
Declared residuals and limitations: the table in the W8-04 dossier (OD-AF-107, 109, 111, 112, 113, 114, <further ids>).
Decisions: OD-ARCH-FREEZE-01 <id>, OD-AF-15 <id>, OD-AF-16b <id>.
Not claimed: scenario readiness (post-freeze gate SCENARIO-READINESS-X).
```

## Publication set

| Item | Value |
| --- | --- |
| closure commit (documentation only) | `<sha40>` |
| node ledger (`AFP/ARCH_FREEZE_NODE_LEDGER.md`) | `<update>` |
| ladder row FORMAL_CLOSURE_PUBLICATION | `<S>`; a commit cannot name its own SHA, so a follow-up documentation commit records it (method not specified) |
| roadmap state | `<CLOSED>`; not changed before W8-05 |
| validator outputs | see `W8_N13_TERMINAL_PREP.md`, run at `<S>` |

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`.
