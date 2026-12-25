# W7 coordination, ENTRY and publication-rung drafts (AFS-W7-21, -22, -23)

**DRAFT — no outcome claimed.** Skeletons only. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision, a signature or a ladder row; `ARCH_FREEZE_SHA_LADDER.md` is not changed.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W7-21, AFS-W7-22, AFS-W7-23.

## 1. Coordination record (AFS-W7-21)

Acceptance (spec): 225 rows / 26 families; architecture-scoped OPEN = 0 and BLOCKED = 0 except the W8 set {FRZ-FRZ-01, -02, -09, -10, -13}; only X-1 rows OPEN after W8.

| Field | Value |
| --- | --- |
| M3 | open |
| counter command | `python -m scripts.governance.arch_freeze_counters --expect entry` |
| exit code at M3 | open |
| JSON report path and digest at M3 | open |

### 1.1 Counter table: snapshot, not the acceptance run

Measured at `0acf45a0dd2b5463cde888f00a8f318235df892c` (integration branch); the command exited 1 (expectation not met there). Replace with the M3 output.

| family | rows | PASS | OPEN | BLOCKED | of which X-1 |
| --- | --- | --- | --- | --- | --- |
| AUD | 10 | 10 | 0 | 0 | 0 |
| BND | 6 | 0 | 6 | 0 | 0 |
| CFG | 8 | 8 | 0 | 0 | 0 |
| CMP | 8 | 8 | 0 | 0 | 0 |
| CTL | 12 | 12 | 0 | 0 | 0 |
| CTR | 6 | 0 | 6 | 0 | 0 |
| DEBT | 6 | 0 | 6 | 0 | 0 |
| DOC | 6 | 0 | 6 | 0 | 0 |
| EVOL | 10 | 10 | 0 | 0 | 0 |
| EXE | 7 | 7 | 0 | 0 | 0 |
| FRZ | 13 | 1 | 12 | 0 | 0 |
| GOV | 10 | 10 | 0 | 0 | 0 |
| HRN | 8 | 8 | 0 | 0 | 0 |
| OBS | 7 | 0 | 7 | 0 | 0 |
| OWN | 5 | 0 | 5 | 0 | 0 |
| PLG | 8 | 0 | 8 | 0 | 0 |
| PRD | 12 | 0 | 12 | 0 | 7 |
| REC | 10 | 10 | 0 | 0 | 0 |
| REG | 10 | 0 | 10 | 0 | 1 |
| REL | 11 | 0 | 11 | 0 | 6 |
| RPL | 4 | 0 | 4 | 0 | 0 |
| SEC | 10 | 0 | 10 | 0 | 3 |
| STA | 8 | 8 | 0 | 0 | 0 |
| TEN | 12 | 12 | 0 | 0 | 0 |
| TRC | 12 | 12 | 0 | 0 | 0 |
| TYP | 6 | 0 | 6 | 0 | 0 |
| **total** | 225 | 116 | 109 | 0 | 17 |

Families: 26. Malformed rows: 0. Rows OPEN outside the X-1 and W8 sets (`--expect entry`): 87; BLOCKED there: 0.

| family | scoped instance | verdict record at M3 | exclusions |
| --- | --- | --- | --- |
| EXE | AFS-W7-05 | open | none named by the spec |
| GOV | AFS-W7-05 | open | none named by the spec |
| TRC | AFS-W7-05 | open | none named by the spec |
| STA | AFS-W7-05 | open | none named by the spec |
| REC | AFS-W7-05 | open | none named by the spec |
| CFG | AFS-W7-05 | open | none named by the spec |
| CTL | AFS-W7-05 | open | none named by the spec |
| HRN | AFS-W7-05 | open | none named by the spec |
| EVOL | AFS-W7-05 | open | none named by the spec |
| FRZ | AFS-W7-05 (FRZ-11); W8 set in AFS-W8-03 | open | none named by the spec |
| AUD | AFS-W7-05 | open | none named by the spec |
| TEN | AFS-W7-06 | open | none named by the spec |
| CMP | AFS-W7-07 | open | none named by the spec |
| BND | AFS-W7-08 | open | none named by the spec |
| CTR | AFS-W7-09 | open | none named by the spec |
| DEBT | AFS-W7-10 | open | none named by the spec |
| DOC | AFS-W7-11 | open | none named by the spec |
| OBS | AFS-W7-12 | open | none named by the spec |
| OWN | AFS-W7-13 | open | none named by the spec |
| PLG | AFS-W7-14 | open | FRZ-PLG-02 (X-3) |
| PRD | AFS-W7-15 | open | X-1 rows |
| REG | AFS-W7-16 | open | X-1 rows |
| REL | AFS-W7-17 | open | X-1 rows |
| RPL | AFS-W7-18 | open | none named by the spec |
| SEC | AFS-W7-19 | open | X-1 rows |
| TYP | AFS-W7-20 | open | none named by the spec |

## 2. ENTRY draft (AFS-W7-22)

The deciding authority records ENTRY. No agent records or signs it.

| Field | Value |
| --- | --- |
| deciding authority | open |
| M3 | open |
| coordination record (section 1) | open |
| L499 check: command or method, result | open |
| decision text, timestamp | open (given by the authority, not drafted here) |

L499 check input: [`RM499_ENTRY_MAP.md`](../RM499_ENTRY_MAP.md) lists 46 conditions (RM499-P1, P2, M01-M31 with sub-rows, PB1); at its base `332c5217c` they read 41 OPEN and 5 EVIDENCED. Those statuses are stale by construction: each condition must be re-read at M3 and the roadmap row text re-checked. No executable L499 check was found under `scripts/`.

| condition group | re-check at M3 | result |
| --- | --- | --- |
| RM499-P1 (stage closures), P2 (tenant rows) | stage labels; TEN rows | open |
| RM499-M01..M09 (mandatory open/blocked, debt, gates, contracts, seams) | counter report; gate and EDER records | open |
| RM499-M10.x (vendor/backend evidence) | VBN verdicts (AFS-W7-04) | open |
| RM499-M11..M31, PB1 | per the map's own closing nodes, re-mapped to AFS tasks | open |

Proposed ladder row text (not applied): `| ENTRY | <M3 40-hex> | recorded by <authority> at <timestamp>; record <path> |`

## 3. Three ladder-row drafts (AFS-W7-23)

Not applied to the ladder. Each SHA must be an ancestor of `development`, and `executable_identity_violations(M3, SHA)` must be empty. The ladder already holds older values for these fields (stale for a new G2); they are replaced with a history note, not silently.

```text
| AUDIT_EXECUTION_SHA | <SHA> | <status>: source AFS-W7-02 run <run id>; G2 <SHA>; M3 <SHA>; record <path> |
| EVIDENCE_PUBLICATION_SHA | <SHA> | <status>: publication of the evidence of AFS-W7-03..W7-21; commit <SHA>; record <path> |
| CERTIFICATION_PUBLICATION_SHA | <SHA> | <status>: publication of the certification records; commit <SHA>; record <path> |
```

| row | ancestor of `development` | identity violations against M3 |
| --- | --- | --- |
| AUDIT_EXECUTION_SHA | open | open |
| EVIDENCE_PUBLICATION_SHA | open | open |
| CERTIFICATION_PUBLICATION_SHA | open | open |

## 4. Not determined

- Which record feeds AUDIT_EXECUTION at the final M3: the spec names AFS-W7-02; the current ladder value comes from the RB-2 audit execution (AFS-W4-02).
- The deciding authority for ENTRY by name, and whether OD-AF-61 delegation reaches it (spec 1.8a rule 3 lists ENTRY as reserved).
