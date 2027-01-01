# Independent evidence check of II-W0-07_FOUNDATION_ACCEPTED_DRAFT.md

Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md (IIS-W0-07)

This check decides nothing. Whether Foundation is accepted, and whether any gate is passed, is the Operator's decision.

## 1. What was checked, and by whom

| Item | Value |
|---|---|
| Document | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-07_FOUNDATION_ACCEPTED_DRAFT.md` |
| Checked at | `c63e7c196889d12546767a3c151330a74e18ad7a` (`ii-integration`) |
| Date | 2027-01-01 |
| Checker | An AI sub-agent of the session that wrote the draft, in a fresh context |

**Limit on independence.** I did not write the draft and judged from the files in git. But I was started and briefed by the session that wrote it, and I am an AI model like the author. Whether that meets rule B-7 ("a party other than the producer, in a fresh context, from raw evidence") is not for me to say.

### Not checked

- No test, gate, validator or CI run was executed. Run results are as the records state them.
- GitHub runs and pull requests, JUnit files and evidence kept outside git were not opened.
- Operator answers given in chat are not in git. Decision records are transcriptions, and I could not compare them with the originals.
- Large sources were read at the cited lines and their surroundings, not in full.
- `C01_C25_ACCOUNTING.json` was not read, and the status of authority FA-G-05 was not verified separately.
- `origin/development` is the locally known ref; nothing was fetched.
- For the `MISSING` rows I searched the criteria file, the matrix, the EC ledger and the two EC qualification folders, not the whole repository.

Path abbreviations are those of the draft. `OD-AF-n` = the record in `AFP/operator_decisions/`; `criteria`, `matrix` = the two files named in draft section 7.3; `ladder`, `register` = the SHA ladder and the ARCH-FREEZE decision register. `@e4dfffd6d0` = `e4dfffd6d0ea0db32903cf12b053cc60dd88e481`; `@5044a6c835` = `5044a6c8357cd506480b07e4c32b59802b393c61`.

## 2. Result

| Group | Criteria | CONFIRMED | CONFIRMED WITH SCOPE | WRONG | NOT VERIFIABLE |
|---|---|---|---|---|---|
| RM499 | 46 | 12 | 19 | 15 | 0 |
| N1-N13 | 13 | 4 | 9 | 0 | 0 |
| C01-C24 | 24 | 14 | 8 | 2 | 0 |
| Total | 83 | 30 | 36 | 17 | 0 |

- CONFIRMED: the citation exists, says what the draft claims, concerns the criterion, and I found no further limit that the row should name.
- CONFIRMED WITH SCOPE: the same, but the source has a limit or related evidence that the row does not name.
- WRONG: at least one statement in the row is false. In none of the 17 rows is the cited evidence missing.

These verdicts are about the draft's statements. CONFIRMED does not mean that the criterion is met.

### 2.1 Criteria set: correct

The package section 2 (the binding adopted under MP 4.1) has 84 ids: 46 RM499, 13 N, 25 C. The draft lists the same 84 in the same order, none missing and none invented. C25 is not counted in both. The counts add up to 83 (43 + 18 + 22) as the rows are labelled today. They change to 43 + 16 + 2 + 22 if C06 and C24 are relabelled.

One nuance: the adoption binds N1-N13 by reference through ARCH-FREEZE = CLOSED and states that the Operator's answer did not name N5-N13 separately (`W0/II-W0-06_OPERATOR_ADOPTION_DECISION.md`:31-34 @7c599b0b8f).

### 2.2 Main finding

Fifteen RM499 rows and K-1 say that a residual has no Operator decision. That was true at `e4dfffd6d0`, where the map was read. It is false at `5044a6c835`, which the draft also reads:

- OD-AF-118 point 5 accepts declared residuals of M10.5, M10.6, M13, M14, M19, M23 and M25a-d.
- OD-AF-119 point 3 accepts, "exactly as shown", residuals of M10.1, M10.2, M10.5, M10.6, M10.7, M11, M13, M14, M16, M18, M19, M23 and M25a-f.
- The map itself carries two addenda about this at `5044a6c835` (:227-237).

An accepted residual is still not a PASS. Some limits were not shown to the Operator and stay without a decision; section 4 names them.

### 2.3 SHA facts

| Fact | Result |
|---|---|
| `e4dfffd6d0`, `5044a6c835`, `af686cd497`, `1d6173e62b`, `5525623eac`, `cd6ee42f76` are ancestors of `origin/development` | TRUE |
| `7c599b0b8f` is on `origin/development` | FALSE, and the draft does not claim it; it is an ancestor of `c63e7c1968` |
| `419a3b169d` (head of the AFS-W8-01 audit, row M31) is on `origin/development` | FALSE; the draft does not say so |
| `5044a6c835` is the tip of `origin/development` | No longer: the tip is `fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503`, one commit later on the same day |
| Only docs changed after the closure SHA | TRUE up to `5044a6c835` (13 files, all under `docs/`). FALSE at the current tip: `fb1c4a0d09` changes `tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`; no product code changed. The draft does not state this claim in words |
| M3 to the closure SHA, outside `docs/` | One line in `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` |

## 3. Criteria

| Criterion | Verdict | Read at | Reason |
|---|---|---|---|
| RM499-P1 | CONFIRMED WITH SCOPE | map:43, W6-13:61, :126-129 @e4dfffd6d0 | Limits in the source not named in the row: HIST-85 failed 25 of 34 and was waived (R-W6-08); DF-234 (three red nodes); `pdc_x_inventory.py --check` was not run. |
| RM499-P2 | CONFIRMED WITH SCOPE | map:44, Carry:346-357, Checklist:335-346 @e4dfffd6d0 | Most TEN rows are STANDS: verdicts carried from T4 because CI ran on an M3-identical tree, not new M3 audits. FRZ-TEN-02 is a RE-PASS after NOT DETERMINABLE. |
| RM499-M01 | CONFIRMED WITH SCOPE | map:45 @e4dfffd6d0; OD-AF-113 pt 3-4, OD-AF-114 pt 5 @5044a6c835 | Not named in the row: `QUAL-X-P0` is not CLOSED (decided not to block the counter); SCHED-01 has no acceptance stamp; no new audit at M3. |
| RM499-M02 | CONFIRMED | map:46, Checklist @e4dfffd6d0; OD-AF-113 pt 2 @5044a6c835 |  |
| RM499-M03 | CONFIRMED | map:47, promotion map:88-92, :101-107, seventh rulings:11 @e4dfffd6d0; OD-AF-109:41, :43 @5044a6c835 |  |
| RM499-M04 | CONFIRMED WITH SCOPE | map:48, Final:18, Checklist:292 @e4dfffd6d0; OD-AF-115, OD-AF-116 pt 2, 7 @5044a6c835 | Limits not named: INV-27 has three paths with no test node; probes are "unconfirmed local support" (third verdict:60); INV-15, INV-23 and the vector-store adapters were not read. |
| RM499-M05 | CONFIRMED WITH SCOPE | map:49, seventh rulings:35-38 @e4dfffd6d0; OD-AF-109:42, OD-AF-112:33 @5044a6c835 | Limits not named: 19 PostgreSQL nodes are environment errors; an intermittent red is tolerated. |
| RM499-M06 | CONFIRMED WITH SCOPE | map:50, W7-02:235, :237-244, :255-260 @e4dfffd6d0 | Limits not named: the verdict is a scoped equivalence; the full run was at `924360fe`, not at M3; JUnit was not opened; class-OUT reds are not PASS. |
| RM499-M07 | CONFIRMED | map:51, promotion map:83-87 @e4dfffd6d0; OD-AF-112:35, OD-AF-109:41 @5044a6c835 |  |
| RM499-M08 | CONFIRMED WITH SCOPE | map:52 @e4dfffd6d0; OD-AF-114 pt 4, debt register DF-302 @5044a6c835 | Limits not named: 7 VERSION_REQUIRED_BUT_MISSING contracts are not repaired; OD-AF-114 itself says ENTRY is then without versioning proof for most contracts; DF-302: 569 of 853 PUBLIC_CANDIDATE modules are not in the inventory. |
| RM499-M09 | CONFIRMED | map:53, Carry:38, :319, Checklist:218 @e4dfffd6d0; OD-AF-116 pt 3 @5044a6c835 |  |
| RM499-M10.1 | WRONG | map:54, W7-04:10, :40, :57 @e4dfffd6d0; map:231-237, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-119 pt 3 accepts it as shown (narrow dependency comparison; equivalence, not a full audit). |
| RM499-M10.2 | CONFIRMED WITH SCOPE | map:55, W7-04:10, :41, :54 @e4dfffd6d0; OD-AF-119 pt 3 and notes @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. OD-AF-119 accepted the silent-fallback limit; it did not show the equivalence basis. |
| RM499-M10.3 | CONFIRMED WITH SCOPE | map:56, W7-04:10, :42 @e4dfffd6d0; OD-AF-119 notes @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. The equivalence basis was not shown to the Operator (OD-AF-119 notes). |
| RM499-M10.4 | CONFIRMED WITH SCOPE | map:57, W7-04:10, :43 @e4dfffd6d0; OD-AF-114 pt 1 @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither.  |
| RM499-M10.5 | WRONG | map:58, W7-04:10, :14, :44, :57 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M10.6 | WRONG | map:59, W7-04:10, :45, :54-55 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M10.7 | CONFIRMED WITH SCOPE | map:60, W7-04:10, :46, :50 @e4dfffd6d0; OD-AF-119 pt 3 and notes @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. The equivalence basis was not shown to the Operator (OD-AF-119 notes). |
| RM499-M10.A | CONFIRMED WITH SCOPE | map:61, W7-04:48, :54 @e4dfffd6d0; OD-AF-114 pt 1 @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. Multi-process SQLite is outside the claim. The W7-04 auditor-independence note is missing here although M10.1-M10.7 carry it. |
| RM499-M11 | CONFIRMED WITH SCOPE | map:62, W7-04:41, :54 @e4dfffd6d0; OD-AF-119 pt 3 @5044a6c835 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. The W7-04 auditor-independence note is missing. At 5044a6c835 OD-AF-119 pt 3 is the decision for the silent-fallback limit; the row cites only OD-AF-116 pt 1. |
| RM499-M12 | CONFIRMED WITH SCOPE | map:63, W7-04:42, :45, Carry:182-185, promotion map:46-49 @e4dfffd6d0 | PASS is "by equivalence" and "not a new full audit" (W7-04:10); 84 non-doc files differ from the audited revision (:14). The row says neither. The W7-04 auditor-independence note is missing. |
| RM499-M13 | WRONG | map:64, W6-13:98, :122 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M14 | WRONG | map:65, W6-13:99, :123 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M15 | CONFIRMED WITH SCOPE | map:66, W6-13:124 @e4dfffd6d0; OD-AF-109:38, OD-AF-116 pt 4 @5044a6c835 | The no-database envelope is stated. Not named: PostgreSQL and RabbitMQ residual, two red P4/P6 nodes, P5-J NOT RUN. |
| RM499-M16 | WRONG | map:67, W6-13:72, :81, :131 @e4dfffd6d0; OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-119 pt 3 accepts it as shown (shard JUnit not opened; reviewer independence for row 4). |
| RM499-M17 | CONFIRMED | map:68, W6-13:147, Final:63-67 @e4dfffd6d0; OD-AF-109:35 @5044a6c835 |  |
| RM499-M18 | WRONG | map:69, W6-13:61, :131 @e4dfffd6d0; OD-AF-119 pt 3 and notes @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-119 pt 3 accepts it as shown. One limit stays without a decision: the G2 pin and FCS declaration were not re-audited. |
| RM499-M19 | WRONG | map:70, W6-13:126 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M20 | CONFIRMED | map:71, W6-13:136, :147 @e4dfffd6d0; OD-AF-116 pt 4 @5044a6c835 |  |
| RM499-M21 | CONFIRMED | map:72, W6-13:136, :147 @e4dfffd6d0; OD-AF-109:35, OD-AF-114 pt 2 @5044a6c835 |  |
| RM499-M22 | CONFIRMED | map:73, W6-13:127 @e4dfffd6d0; OD-AF-109:37 @5044a6c835 |  |
| RM499-M23 | WRONG | map:74, W6-13:128 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M24 | CONFIRMED | map:75, W6-13:129 @e4dfffd6d0; OD-AF-109:36, OD-AF-116 pt 4 @5044a6c835 |  |
| RM499-M25a | WRONG | map:76, W7-03:61, :69-70, Carry:334 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 and notes @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. One limit stays without a decision: the list of 60 FRZ criteria ids not exercised by the six attribution-only checks. |
| RM499-M25b | WRONG | map:77, W7-03:69-70 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M25c | WRONG | map:78, W7-03:69-70 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M25d | WRONG | map:79, W7-03:69-70 @e4dfffd6d0; OD-AF-118 pt 5, OD-AF-119 pt 3 @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-118 pt 5 and OD-AF-119 pt 3 accept it as shown. |
| RM499-M25e | WRONG | map:80, W7-03:61, :76, :80 @e4dfffd6d0; OD-AF-119 pt 3 and notes @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-119 pt 3 accepts it as shown. One limit stays without a decision: the debt register itself was not audited (W7-03:80), and the row does not name it. |
| RM499-M25f | WRONG | map:81, W7-03:61, :76 @e4dfffd6d0; OD-AF-119 pt 3 and notes @5044a6c835 | The evidence, the M3 binding and the status stand. WRONG is only the statement "residual has no Operator decision": OD-AF-119 pt 3 accepts it as shown. One limit stays without a decision: the list of 60 unexercised FRZ criteria ids. |
| RM499-M26 | CONFIRMED WITH SCOPE | ladder:18, W8-03:76, register:206 @5044a6c835 | Not named: OD-AF-16b-APPLIED covers the baseline part only; its section 16 handoff part is OPEN. Findings F-W802-001..008 are open. |
| RM499-M27 | CONFIRMED | map:83 @e4dfffd6d0; OD-AF-113 pt 2 @5044a6c835 |  |
| RM499-M28 | CONFIRMED | map:84, promotion map:95-98, Carry:38 @e4dfffd6d0; OD-AF-109:44 @5044a6c835 |  |
| RM499-M29 | CONFIRMED | map:85, fourth rulings:13 @e4dfffd6d0; OD-AF-107, OD-AF-111 pt 2, OD-AF-112 pt 6 @5044a6c835 |  |
| RM499-M30 | CONFIRMED WITH SCOPE | W8-03:74, :106 @5044a6c835; W7-02:251 @e4dfffd6d0 | F-W803-06 is stated. Not named: at M3 itself the EDER counters exit 1 (UNDISPOSED 1, PARTIAL 1, EDER-D-0569), so the frozen state exists at the W8-03 head, not at M3; 620 accepted residuals. |
| RM499-M31 | CONFIRMED WITH SCOPE | W8-03:75, :105; AFS_W8_01_CHANGED_SINCE_AUDIT.md:5, :43, :50, :116 @5044a6c835 | Not named: coverage label PARTIAL (31 of 91 checks planned); "only within the allowlist" is met only under OD-AF-118 pt 3; the audited head `419a3b169d` is not an ancestor of `origin/development`; artifacts are outside git. |
| RM499-PB1 | CONFIRMED WITH SCOPE | map:88 @e4dfffd6d0 | No evidence of its own (the row says so); it carries the M01 scope above. |
| N1 | CONFIRMED | N13:67 @5044a6c835 |  |
| N2 | CONFIRMED | N13:68 @5044a6c835 |  |
| N3 | CONFIRMED WITH SCOPE | N13:69 @5044a6c835 | Not named: "scoped predecessor closures travel with it". |
| N4 | CONFIRMED WITH SCOPE | N13:70 @5044a6c835 | Not named: the counters script exits 1 (N13:30); the `FRZ-FRZ` rows rest on PASS_SCOPED verdicts. |
| N5 | CONFIRMED WITH SCOPE | N13:71 @5044a6c835 | Not named: the limits of the W7-04 record travel with it. Also, the adoption did not name N5-N13 one by one (see U-7). |
| N6 | CONFIRMED WITH SCOPE | N13:72 @5044a6c835 | Not named: the "Path B" and "historical PASS is not current-head PASS" limits. |
| N7 | CONFIRMED WITH SCOPE | N13:73 @5044a6c835 | Not named: accepted residuals are not fixes; nothing freezes the register (F-W803-06). |
| N8 | CONFIRMED | N13:74 @5044a6c835 |  |
| N9 | CONFIRMED WITH SCOPE | N13:75 @5044a6c835 | Not named: the 28 historical findings "are not valid delegation evidence". |
| N10 | CONFIRMED | N13:76 @5044a6c835 |  |
| N11 | CONFIRMED WITH SCOPE | N13:77 @5044a6c835 | Not named: six dependency merges after M3 were not stopped by the policy (F-W803-05). |
| N12 | CONFIRMED WITH SCOPE | N13:78 @5044a6c835 | Not named: the section 16 handoff part of OD-AF-16b is OPEN (register:206); the acceptance was given before the closure SHA existed and was applied by an agent session. |
| N13 | CONFIRMED WITH SCOPE | N13:79 @5044a6c835 | Self-referential: the record is its own evidence; the source is the check itself, by the authoring session. |
| C01 | CONFIRMED | criteria:17, matrix:15 @5044a6c835 |  |
| C02 | CONFIRMED | criteria:18, matrix:16 @5044a6c835 |  |
| C03 | CONFIRMED | criteria:19, matrix:17 @5044a6c835 |  |
| C04 | CONFIRMED | criteria:20, matrix:18 @5044a6c835 |  |
| C05 | CONFIRMED | criteria:21, matrix:19 @5044a6c835 |  |
| C06 | WRONG | criteria:22, matrix:20 @5044a6c835 | Status label, not the substance. The draft defines `EVIDENCE PRESENT AT CLOSURE` as "a record ... exists and is cited", but the cell says "No separate evidence" and cites no record. The matrix status PARTIALLY_MET is left out although every other C row gives it. The binding asks for no separate evidence (INHERITED), so "derived" is the accurate label. This is a judgement on the draft's own vocabulary. |
| C07 | CONFIRMED | criteria:23, matrix:21 @5044a6c835 |  |
| C08 | CONFIRMED WITH SCOPE | criteria:24, matrix:22 @5044a6c835 | MISSING confirmed: no verdict on this criterion exists. Related M3 evidence outside the named files that the row could point to: harness invariant rulings (RM499-M04). |
| C09 | CONFIRMED WITH SCOPE | criteria:25, matrix:23 @5044a6c835 | MISSING confirmed. The matrix reason "FCS/M3 not reached" is outdated: the ladder now sets both. |
| C10 | CONFIRMED | criteria:26, matrix:24 @5044a6c835 |  |
| C11 | CONFIRMED | criteria:27, matrix:25 @5044a6c835 |  |
| C12 | CONFIRMED | criteria:28, matrix:26 @5044a6c835 |  |
| C13 | CONFIRMED | criteria:29, matrix:27 @5044a6c835 |  |
| C14 | CONFIRMED WITH SCOPE | criteria:30, matrix:28 @5044a6c835 | MISSING confirmed: no verdict on this criterion exists. Related M3 evidence outside the named files that the row could point to: W7-02 gate verdicts and the tolerated known reds (OD-AF-107, -111, -112). A known red is not a waiver under C14. |
| C15 | CONFIRMED WITH SCOPE | criteria:31, matrix:29 @5044a6c835 | MISSING confirmed: no verdict on this criterion exists. Related M3 evidence outside the named files that the row could point to: W7-04:54, which says its PASS does not show the absence of unregistered silent fallbacks. |
| C16 | CONFIRMED WITH SCOPE | criteria:32, matrix:30 @5044a6c835 | MISSING confirmed. The matrix row still places PR #680 outside `development`; the matrix header (:7) supersedes that. Status unchanged. |
| C17 | CONFIRMED WITH SCOPE | criteria:33, matrix:31 @5044a6c835 | MISSING confirmed: no verdict on this criterion exists. Related M3 evidence outside the named files that the row could point to: twelve FRZ-TEN rows (Carry:346-357) and the TEN checks of AFS-W8-01 (:57). Not a verdict on C17. |
| C18 | CONFIRMED | criteria:34, matrix:32 @5044a6c835 |  |
| C19 | CONFIRMED WITH SCOPE | criteria:35, matrix:33 @5044a6c835 | MISSING confirmed: no verdict on this criterion exists. Related M3 evidence outside the named files that the row could point to: the EBH-7 B6 verdict and the W8-03 audit. Not a verdict on C19. |
| C20 | CONFIRMED | criteria:36, matrix:34 @5044a6c835 |  |
| C21 | CONFIRMED WITH SCOPE | criteria:37, matrix:35 @5044a6c835 | MISSING confirmed. The matrix row still places PR #680 outside `development`; the matrix header (:7) supersedes that. Status unchanged. |
| C22 | CONFIRMED | criteria:38, matrix:36 @5044a6c835 |  |
| C23 | CONFIRMED | criteria:39, matrix:37 @5044a6c835 |  |
| C24 | WRONG | criteria:40, matrix:38 @5044a6c835 | Status label, not the substance. The draft defines `EVIDENCE PRESENT AT CLOSURE` as "a record ... exists and is cited", but the cell says "No separate evidence" and cites no record. The matrix status NOT_MET is left out although every other C row gives it. The binding asks for no separate evidence (INHERITED), so "derived" is the accurate label. This is a judgement on the draft's own vocabulary. |

C25 (`NO_ADDITIONAL_GATE`, criteria:41, matrix:39 @5044a6c835) is not a counted criterion. The draft treats it correctly.

## 4. Contradictions K-1 to K-11

| Id | Result | Note |
|---|---|---|
| K-1 | Real, described WRONGLY in one part | 42 residual rows and the SCOPED labels are right (entry record:23-24, :67). "Several residuals without an Operator decision" is outdated; see 2.2. Only these limits stay undecided: the equivalence basis of M10.2, M10.3 and M10.7; the G2 pin and FCS declaration (M18); the debt register itself (M25e); the 60 unexercised FRZ ids (M25a, M25f) |
| K-2 | Confirmed | Entry record:29-36; N13:30; OD-AF-118 pt 4; OD-AF-109 pt 8.1 |
| K-3 | Confirmed | OD-AF-107 calls it "not a PASS". See U-1 below: its tolerance has run out by its own text |
| K-4 | Confirmed | The old map blob differs from `cfff60abd317` only by the two-line note |
| K-5 | Confirmed | Also: `T-IGX-079-F` was closed under the G6 closure decision (:46), so its checkpoint sits in a closed ticket |
| K-6 | Confirmed | Capabilities plan:36 against specification:122 |
| K-7 | Confirmed | Master plan:3426, :3428 against specification:124 |
| K-8 | Confirmed | EC ledger:45 against the ladder FCS and M3 rows |
| K-9 | Confirmed, incomplete | The row does not say that OD-AF-16b-APPLIED (register:206) leaves the section 16 handoff part OPEN |
| K-10 | Confirmed | I found no confirmation of the location in the files read |
| K-11 | Confirmed | N13:14; W8-03 covers five FRZ rows and the ECAP section 15 items |

### Contradictions the draft does not list

| Id | Sources | Conflict |
|---|---|---|
| U-1 | OD-AF-107 vs CLOSED | Four red nodes are tolerated "until CLOSED". ARCH-FREEZE is CLOSED, so the tolerance has run out by its own text. Touches M06, M29 |
| U-2 | Checklist vs W8-03 | Five `FRZ-FRZ` rows were changed to PASS by OD-AF-123. The audit it relies on says 0 rows PASS, 5 PASS_SCOPED. Touches M26, M30, M31, N4 |
| U-3 | N12 "MET" vs register:206 | The section 16 handoff part of OD-AF-16b is OPEN |
| U-4 | "Register frozen" vs W7-02:251 | At M3 the EDER counters exit 1 with PARTIAL 1, and the register changed after M3. Touches M30, N7 |
| U-5 | M31 evidence vs branch history | The audited head `419a3b169d` is not on `origin/development` |
| U-6 | W8-03 F-W803-07 vs OD-AF-114 pt 5 | The audit says no decision names `QUAL-X-P0`; the decision does (DF-306). Touches M01, N3 |
| U-7 | Decision authority (MP 4.1, B-7) | Admission and CLOSED were applied by agent sessions from an advance acceptance (OD-AF-122) that does not name the closure SHA. N5-N13 were not named separately by the adoption. Not a proven defect; the Operator should read it knowingly. Touches N12, N1-N13 |

## 5. Corrections to the draft

### 5.1 The fifteen RM499 rows

In each row replace two texts. In the column "Still needed" the old text is always `residual has no Operator decision`.

| Row | Old (Evidence today) | New (Evidence today) | New (Still needed) |
|---|---|---|---|
| RM499-M10.1 (line 83) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-119 point 3), which is not a PASS` |
| RM499-M10.5 (line 87) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M10.6 (line 88) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M13 (line 93) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M14 (line 94) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M16 (line 96) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-119 point 3), which is not a PASS` |
| RM499-M18 (line 98) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-119 point 3), which is not a PASS; no decision on: the G2 pin and FCS declaration not re-audited` |
| RM499-M19 (line 99) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M23 (line 103) | `label residual (record limit, no OD)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M25a (line 105) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS; no decision on: the 60 FRZ criteria ids not exercised` |
| RM499-M25b (line 106) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M25c (line 107) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M25d (line 108) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-118 point 5, OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-118 point 5, OD-AF-119 point 3), which is not a PASS` |
| RM499-M25e (line 109) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-119 point 3), which is not a PASS; no decision on: the debt register itself not audited` |
| RM499-M25f (line 110) | `label residual (record limit, no OD; OD-AF-116 point 6 auditor)` | `label residual (record limit; OD-AF-119 point 3; OD-AF-116 point 6 auditor)` | `residual accepted as shown (OD-AF-119 point 3), which is not a PASS; no decision on: the 60 FRZ criteria ids not exercised` |

### 5.2 Other corrections

**E-1** (draft line 177). Both decisions are in the commit the draft names for its closure records.

Old:
```text
42 rows are evidenced "with declared residual", several residuals without an Operator decision;
```
New:
```text
42 rows are evidenced "with declared residual". OD-AF-118 point 5 and OD-AF-119 point 3 accept the residuals as shown, which is not a PASS. Not shown, so without a decision: the equivalence basis of M10.2, M10.3, M10.7; the G2 pin and FCS declaration (M18); the debt register itself (M25e); the 60 unexercised FRZ criteria ids (M25a, M25f);
```

**E-2** (draft line 152). Status must fit the draft's own vocabulary.

Old:
```text
No separate evidence; follows from the RM499 rows and N4 (N4 is MET scoped, by decision) | EVIDENCE PRESENT AT CLOSURE |
```
New:
```text
No separate evidence required (INHERITED); follows from the RM499 rows and N4 (`N13`, row N4: MET scoped, by decision); matrix status PARTIALLY_MET is pre-M3 history | DERIVED |
```

**E-3** (draft line 170). Status must fit the draft's own vocabulary.

Old:
```text
No separate evidence; follows from the RM499 rows and N4 (N4 is MET scoped, by decision) | EVIDENCE PRESENT AT CLOSURE |
```
New:
```text
No separate evidence required (INHERITED); follows from the RM499 rows and N4 (`N13`, row N4: MET scoped, by decision); matrix status NOT_MET is pre-M3 history | DERIVED |
```

**E-4** (draft line 48). New label for C06 and C24.

Old:
```text
- `MISSING`: the required exact-SHA evidence was not found, and ARCH-FREEZE closure did not itself produce it.
```
New:
```text
- `DERIVED`: the binding asks for no separate evidence; the verdict follows from other rows and is open while they are open.
- `MISSING`: the required exact-SHA evidence was not found, and ARCH-FREEZE closure did not itself produce it.
```

**E-5** (draft line 55). Counts table, with the added column (add one `---` cell to the separator line).

Old:
```text
| Group | Rows | EVIDENCE PRESENT AT M3 | EVIDENCE PRESENT AT CLOSURE | MISSING | UNKNOWN |
```
New:
```text
| Group | Rows | EVIDENCE PRESENT AT M3 | EVIDENCE PRESENT AT CLOSURE | DERIVED | MISSING | UNKNOWN |
```

**E-6** (draft line 57). Counts table.

Old:
```text
| RM499 | 46 | 43 | 3 | 0 | 0 |
```
New:
```text
| RM499 | 46 | 43 | 3 | 0 | 0 | 0 |
```

**E-7** (draft line 58). Counts table.

Old:
```text
| MEP-AF2 N1-N13 | 13 | 0 | 13 | 0 | 0 |
```
New:
```text
| MEP-AF2 N1-N13 | 13 | 0 | 13 | 0 | 0 | 0 |
```

**E-8** (draft line 59). Counts table.

Old:
```text
| EC C01-C24 | 24 | 0 | 2 | 22 | 0 |
```
New:
```text
| EC C01-C24 | 24 | 0 | 0 | 2 | 22 | 0 |
```

**E-9** (draft line 60). Counts table.

Old:
```text
| Total | 83 | 43 | 18 | 22 | 0 |
```
New:
```text
| Total | 83 | 43 | 16 | 2 | 22 | 0 |
```

**E-10** (draft line 40). Register:206 at 5044a6c835.

Old:
```text
Admission (OD-ARCH-FREEZE-01), OD-AF-15 and OD-AF-16b were applied later by OD-AF-123,
```
New:
```text
Admission (OD-ARCH-FREEZE-01), OD-AF-15 and the baseline part of OD-AF-16b were applied later by OD-AF-123 (the section 16 handoff part of OD-AF-16b is still OPEN, register row OD-AF-16b-APPLIED),
```

**E-11** (draft line 38). OD-AF-121 pt 2; row N2 already says eight.

Old:
```text
3. The I-2 list of seven documentation paths is re-read at the ENTRY head.
```
New:
```text
3. The I-2 list of seven documentation paths is re-read at the ENTRY head. An eighth path was accepted later (OD-AF-121 point 2).
```

**E-12** (draft line 12). The branch moved by one commit.

Old:
```text
(`origin/development`, 2027-01-01)
```
New:
```text
(`origin/development` when read on 2027-01-01; the tip has since moved to `fb1c4a0d09`, which changes one file under `tests/`)
```

**E-13** (draft line 143). The draft does not say that ECS-S6-01 was accepted.

Old:
```text
The producing tasks ECS-S7-01..09 of the Enterprise Campaign are not done; they follow its joint qualification ECS-S6-01.
```
New:
```text
The producing tasks ECS-S7-01..09 of the Enterprise Campaign are not done; they follow its joint qualification ECS-S6-01, which the EC ledger (:44) records as ACCEPTED at `8d35a86a6e`, a revision other than M3.
```

**E-14** (draft line 136). Same fact as above.

Old:
```text
the original register rows still read OPEN (append-only)
```
New:
```text
the original register rows still read OPEN (append-only); the section 16 handoff part of OD-AF-16b is OPEN
```

**E-15** (draft line 90). Same W7-04 audit as M10.1-M10.7.

Old:
```text
disposition of the declared residual (K-1) |
```
New:
```text
disposition of the declared residual (K-1); auditor independence at M3 (OD-AF-117 reservation 1) |
```

**E-16** (draft line 91). Same W7-04 audit as M10.1-M10.7.

Old:
```text
disposition of the declared residual (K-1) |
```
New:
```text
disposition of the declared residual (K-1); auditor independence at M3 (OD-AF-117 reservation 1) |
```

**E-17** (draft line 92). Same W7-04 audit as M10.1-M10.7.

Old:
```text
disposition of the declared residual (K-1) |
```
New:
```text
disposition of the declared residual (K-1); auditor independence at M3 (OD-AF-117 reservation 1) |
```

**E-18** (draft line 83). Scope of the source.

Old:
```text
W7-04:40
```
New:
```text
W7-04:40 (by equivalence, not a full audit: W7-04:10)
```

**E-19** (draft line 84). Scope of the source.

Old:
```text
W7-04:41
```
New:
```text
W7-04:41 (by equivalence, not a full audit: W7-04:10)
```

**E-20** (draft line 85). Scope of the source.

Old:
```text
W7-04:42
```
New:
```text
W7-04:42 (by equivalence, not a full audit: W7-04:10)
```

**E-21** (draft line 86). Scope of the source.

Old:
```text
W7-04:43
```
New:
```text
W7-04:43 (by equivalence, not a full audit: W7-04:10)
```

**E-22** (draft line 87). Scope of the source.

Old:
```text
W7-04:44
```
New:
```text
W7-04:44 (by equivalence, not a full audit: W7-04:10)
```

**E-23** (draft line 88). Scope of the source.

Old:
```text
W7-04:45
```
New:
```text
W7-04:45 (by equivalence, not a full audit: W7-04:10)
```

**E-24** (draft line 89). Scope of the source.

Old:
```text
W7-04:46
```
New:
```text
W7-04:46 (by equivalence, not a full audit: W7-04:10)
```

**E-25** (draft line 111). Scope of the source.

Old:
```text
OD-AF-16b-APPLIED
```
New:
```text
OD-AF-16b-APPLIED (baseline part only)
```

**E-26** (draft line 115). Scope of the source.

Old:
```text
nothing freezes the register after M3
```
New:
```text
nothing freezes the register after M3; at M3 itself the EDER counters exit 1 (PARTIAL 1, W7-02:251)
```

**E-27** (draft line 116). Scope of the source.

Old:
```text
AFS-W8-01 audit PASS at `419a3b169d`, not at the closure SHA (DF-308)
```
New:
```text
AFS-W8-01 audit PASS with coverage PARTIAL (31 of 91 checks) at `419a3b169d`, which is not on `origin/development` and is not the closure SHA (DF-308)
```

### 5.3 New rows for draft section 8

Add U-1 to U-7 above as K-12 to K-18 and extend "Operator disposition of K-1..K-11" in section 9 to `K-1..K-18`.

### 5.4 Optional: limits to name

For the other CONFIRMED WITH SCOPE rows, add the limit from the last column of section 3 to "Evidence today". No status changes.

## 6. Addendum by the authoring session

Written after the check, not by the checker. Sections 1 to 5 are unchanged and describe the draft at `c63e7c1968`.

- Applied: 5.1, 5.2 and 5.3 (U-1 to U-7 are K-12 to K-18 in the draft). Not applied: 5.4 (optional).
- Worded differently: E-10, E-14 and U-3. The register row still says that the section 16 handoff record does not exist and is OPEN, but `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_ECAP16_HANDOFF.md` exists at `5044a6c835`. E-12: only "when read on" was added, without the later tip.
- This note is a check by a sub-agent of the authoring session. Whether it meets B-7 is the Operator's decision; it accepts no criterion.
