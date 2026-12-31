# W8-07 ECAP section 16 handoff

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-07 (ECAP section 16; hard dependency W8-06). Acceptance: "each receiving programme references the frozen contracts."

Target path after W8-06: `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_ECAP16_HANDOFF.md`. This draft stays here until then. `AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`.

## Handoff record

| Field | Value |
| --- | --- |
| FORMAL_CLOSURE_PUBLICATION_SHA | `<S>` |
| CLOSED declaration | `<record>` |
| M3 (= FCS) | `af686cd497310f2133eae49caac86428a2a77546` |
| G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| frozen contracts and manifests | `AFP/manifests/FINAL_INDEX.json` and the four manifests it pins; digests `<sha256>` |
| post-freeze policy | OD-AF-25; W8-01 record `<path>` |
| post-freeze ENT baseline | `<sha40>` |
| continuous enforcement | ECAP section 16: `FULL`, `FREEZE`, `CHANGED-SINCE` audit modes; section 16.2 expected-red set |
| reopen triggers | ECAP section 16 and the post-freeze policy |

| Receiving programme | Candidate carrier (not designated by any record) | Reference to frozen contracts | Recorded by |
| --- | --- | --- | --- |
| SFX | `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` (its ECAP section 16 question OD-ECAP-16 / C-ECAP-01) | `<path>` | `<who>` |
| SEF-X | `docs/project/maintainers/plans/satellites/ASF_SEF_MASTER_ARCHITECTURE_AND_IMPLEMENTATION_PLAN.md` | `<path>` | `<who>` |
| SCENARIO-READINESS-X | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, section 3.0.7 | `<path>` | `<who>` |

Editing a path outside `docs/project/maintainers/qualification/` after M3 adds it to the identity-violation list unless it is allowlisted. The carriers above are outside that prefix; only the roadmap file is on the exact allowlist.

## Post-CLOSED correction list

From `AFP/ARCH_FREEZE_DEFERRED_FINDINGS.md` and the cited decisions. None of these is a W8 repair.

| Item | Correction | Source |
| --- | --- | --- |
| DF-297 | counters script X-1 set: add `FRZ-DEBT-02`, `FRZ-DOC-06` (held path) | OD-AF-112 point 7 |
| DF-299 | 4xx test `reject` handler reads the request body before replying (held test path) | AFS-W7-05-P443 |
| DF-128 | record or confirm the cause key of the two intermittent failures | DF-128 |
| DF-300 | correct the stale text of EDER-D-0569 in the debt register | AFS-W7-10-P446 |
| DF-301 | correct roadmap rows at lines 496 and 505 and the EQOA-A1-010 sentence | OD-AF-113 point 3 |
| EBH-7 allowlist | add the seven documentation paths | OD-AF-113 point 1; DF-296, DF-301 |
| DF-302 | extend the versioning gate to the frozen contract manifest; 7 `VERSION_REQUIRED_BUT_MISSING` surfaces | OD-AF-114 point 4 |
| known-red register | correct the register and its gate test for the four OUT nodes | OD-AF-107 |
| specification text | X-1 exclusions for `FRZ-DOC-06`, `FRZ-DEBT-02` | OD-AF-82 point 2 |

Re-read the deferred findings at `<S>`: entries added after this draft are not listed.
