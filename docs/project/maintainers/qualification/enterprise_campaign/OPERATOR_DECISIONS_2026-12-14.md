# Operator decisions accepted on 2026-12-14 (OPD record)

This record states what the Operator accepted on 2026-12-14, so that later campaign items can cite it by id (`OPD-nn`). It sets no qualification status and closes no finding by itself. Each later item still has to meet its own criteria.

## 1. The order and how it is read

The Operator's answer, 2026-12-14 at about 15:51Z, verbatim (Polish):

> "kontynuuj realizację całej roadmapy do końca wybierz wszystkie rekomendowane najlepsze decyzje"

English translation: "continue carrying out the whole roadmap to the end; choose all the recommended best decisions".

It answers the decision package the orchestrator presented in chat on 2026-12-13 (rows 1-12, row 13, rows 14-16, and the extension of row 16). Reading:

- It accepts the recommendations in the package as presented, nothing wider.
- The answer was general. It named no row numbers and no exceptions. The package asked a narrower question (recommendations 1-5 and 7-11 in full or with exceptions); this record applies the general answer to every recommendation that the package gave, and only to those.
- Where a row gave no recommended direction, the order does not decide it (section 3).
- A recommendation is accepted in its own words. A condition in the recommendation stays a condition.

## 2. Accepted recommendations

| Id | Subject | Accepted recommendation | Findings concerned | Unblocks | Conditions that remain |
|---|---|---|---|---|---|
| OPD-01 | DIST-SCALE-X tests need RabbitMQ and Docker; the environment freeze is in force | One-time consent to local Docker with pinned images, PostgreSQL 16.6 and RabbitMQ 3.13, with a one-hour WL-7 and without the 4 h test. (The alternative offered, a narrower scope recorded as a limitation, was not chosen.) | DIST-SCALE-X environment-freeze blockers | ECS-S5-34 | Consent is one-time, for LOCAL Docker, for these two images only, and for the one-hour WL-7 only. The 4 h test is not consented. The environment freeze stays in force for everything else (no other image, vendor, service or host). |
| OPD-02 | Closure of A2-001 and A2-002 | Close with evidence if the independent reviews are positive on a joint revision. Do not publish the old local evidence package. | A2-001, A2-002 | ECS-S5-34 | Closure only IF the independent reviews are positive on a joint revision. The old local evidence package is not published. See section 4 for how "independent" is read. |
| OPD-03 | Lost evidence and known limitations | Accept as limitations, each with an owner and a condition for reopening. | A1-011, A1-012, A2-030, A2-044, A2-046, A3-017 | ECS-S3-09, part of ECS-S5-42 | Each limitation needs a named owner and a reopening condition. |
| OPD-04 | Findings without an owner | Owner: ARCH-FREEZE. For each gap, a closing criterion. | Area W4, A4-011, A4-034, A7-008, A7-010, A7-014, A7-015, A7-018, A7-023, four WB08 modules | ECS-S1-16, ECS-S3-09 | A closing criterion for each gap. |
| OPD-05 | Severity of debt | Confirm the 25 rows with proposed HIGH as HIGH. Order an ARCH-FREEZE assessment for the 12 rows with no rating (A7-034). | 25 rows with a HIGH proposal; 12 unrated rows; A7-034 | ECS-S3-09 | None beyond the accepted wording. |
| OPD-06 | Statuses and signatures | For A2-015 and A2-029: order a new independent audit. | A2-015, A2-029 | ECS-S3-09 | Only this part is accepted. The rest of the row is not covered (section 3, item a). |
| OPD-07 | Who audits SKILL-X, PDC-X, EBH-5, EBH-6, CONFIG-X, GOV-X, CTRL-X; the ROADMAP-REPLAY-X gate | Audit tasks in ARCH-FREEZE. Do not treat acceptance of an FRZ row as acceptance of the whole surface. The change of the gate is made by the gate's owner. | SKILL-X, PDC-X, EBH-5, EBH-6, CONFIG-X, GOV-X, CTRL-X; ROADMAP-REPLAY-X gate | ECS-S5-31, ECS-S5-32 | The audits are tasks to be done, not results. An FRZ row accepted alone does not cover its surface. Agents do not change the gate. |
| OPD-08 | Product behaviour | C01: a guard in code. A4-027: remove the default tenant "lab". A4-015 (rows 8 and 46): variant B. E4/E5 durable audit: record as a host duty. | C01, A4-027, A4-015, E4, E5 | ECS-S5-42 | C01 is already delivered by PR 1994. The other parts stay to be delivered or recorded. E4/E5 are recorded as a duty of the host, not as a delivered backend. |
| OPD-09 | Scope of EBH-7 and A7-030 (DS-3) | Keep the current scope with a recorded limitation. For DS-3, appoint a new auditor. | EBH-7, A7-030 | ECS-S5-42 | The limitation must be recorded; a new DS-3 auditor is to be appointed. |
| OPD-10 | Full ENT-AUDIT and prod_q runs | One run of each, at the S6-01 revision. | ENT-AUDIT, prod_q | ECS-S6-01 | One ENT-AUDIT run and one prod_q run, at the S6-01 revision, no more. |
| OPD-11 | A5-006 and A8-014 | A5-006: add the list of gate files. A8-014: describe the 10 packages as satellite domains. | A5-006 (format of closure rows), A8-014 (10 packages outside the list) | ECS-S3-09 | None beyond the accepted wording. |
| OPD-12 | Branch protection and `.github` automation | Enable required tests. | A2-037, A2-038, A3-007, A6-001, A6-002, A6-006 | ECS-S7-07; in ECS-S3-09 only A6-001 | Only the Operator can change GitHub settings. Agents do not touch `.github`. See section 3, item b. |
| OPD-14 | A6-004: new IIAC reference point (D-5) | First requalify, then promote again. | A6-004 | (message of 2026-12-13, no unblock named) | Order is fixed: requalification before the new promotion. |
| OPD-15 | A3-004: promotion of FRZ-BND-05, FRZ-PRD-07, FRZ-BND-01 | Promote only after a clean replay on the integrated ARCH-FREEZE revision. | A3-004 | (message of 2026-12-13, no unblock named) | No promotion before the clean replay on the integrated ARCH-FREEZE revision. |
| OPD-16 | Operation profile for indexing in LKW | Allow only `rag.ingest_document`. Today all tools share one operation id, so split it first. | MRP-OPPROFILE (test_orchestration_with_fake_providers) | (message of 2026-12-13, no unblock named) | Only `rag.ingest_document` is allowed, and only after the shared operation id is split. |
| OPD-16a | Extension of row 16: side-effecting tool that no rule names | Refuse a side-effecting tool when both a rule and an authorization port are missing. | MRP-DEFAULT-ALLOW, TLXV3-F1 (same decision) | Does not hold other work | Refusal applies when BOTH are missing. |

Row 13 (the S2-01 criterion count) was decided earlier and separately, by the Operator decision of 2026-12-14 recorded in commit `e8d278577` (PR #1985, "ECS-S2-01: acceptance total 24 added / 2 removed"). This record does not restate it.

The "Unblocks" column and the findings are taken from the package as presented.

## 3. Not covered by this order

a. Named confirmations or rejections of A2-033, A2-036, A3-001, A7-017, A7-020, A7-027 (the rest of row 6). The package gave no recommended direction and asked for a named answer for each. The general order does not provide one. These rows stay blocked.

b. Row 12. The recommendation is accepted (OPD-12), but only the Operator can change GitHub settings, and `.github` stays untouched by agents. The order is not a change of any setting.

c. Register rows blocked on an Operator decision that was never presented with a recommendation. The list was taken from `ECS-S5-42/CROSS_CUTTING_REGISTER.json`, rows with status `EXACT_BLOCKED` whose owner names the Operator, at the revision this record was written. A row appears here when no OPD row covers it or when the match is doubtful (the doubt is stated). A row listed here is not decided by this order.

Decision and acceptance rows:

- V4-R2, V4-R3, V4-R8: accepted limitation or requirement change; no recommendation was presented. V4-R3 and B:EQOA-A4-031 are the same decision (AF-PKG2-D01).
- TLX-R2, TLXV3-R2: process exit joins a hung worker; no recommendation was presented.
- SKX-O1, SKX-PROMPT, SKX-D8, SKX-D9: pinning, generic skill texts and the exception EX-D1-06 (SKX-D9 follows SKX-D8); no recommendation was presented.
- DSX-N4-RES, DSX-F12: accepted limitation or design item; no recommendation was presented.
- C-VERIF-READING: how "dispositioned" is read for A3-004 part 2 and A6-004 part (b). OPD-14 and OPD-15 fix the order of work for those findings, not the reading of the criterion.
- B:EQOA-A4-031, B:EQOA-A2-049, B:EQOA-A4-040 (also B:W2:ECS-S5-14), B:EQOA-A7-013, A1-017, A2-017, A7-029, RP5-5b-5: confirmations or requirement changes without a presented recommendation.
- CUR-B1, CUR-B2, CUR-B4: what counts as independent review. Only the reading in section 4 touches CUR-B1 and CUR-B2, and it is not an Operator decision. CUR-B4 asks for an external Protocol 03 reviewer or an Operator decision on the independence line; not covered.
- DSX-F6: publication of `.tmp/proof/dist-scale-x/`. Doubtful match with OPD-02 ("do not publish the old local evidence package"): OPD-02 does not say that this is the same package, so the row is left open.
- B:EQOA-A7-028: EBH-7 decision and architectural reconciliation. Doubtful match with OPD-09 (keeps the scope, records a limitation); the row also needs the reconciliation, which the package did not present.
- Classifier and gate rows: S2-F7, RP5-5b-7-CLS (classifier sources of COMPAT-X are Operator-reserved), S2-F1 (verifier and owner), A5-007-B6, C-REPLAY-X (doubtful match with OPD-07: OPD-07 leaves the gate change to the gate owner, while the row also needs PT-PB, an Operator decision not made), KR-06, KR-08, KR-09, A0-007 (IIAC activation line and EBH-7 requalification are Operator-reserved; OPD-14 does not name them).

Environment-freeze rows. OPD-01 lifts the freeze only for local Docker with PostgreSQL 16.6 and RabbitMQ 3.13 and a one-hour WL-7, once. It closes none of these rows, and the match is doubtful for all of them:

- DSX-F5, DSX-F7, DSX-F8, DSX-F10, TLX-C-F5, KR-12: need only PostgreSQL or RabbitMQ. Doubt: the consent is stated for the S5-34 run, and the package did not say that every further physical run of another item falls under it.
- DSX-N3-RES, DSX-E2-RES, DSX-F2, DSX-F3: name Celery as well. Celery was not named in the consent.
- DSX-WL7-SOAK: the 14400 s soak is the 4 h test that OPD-01 excludes.
- TLXV3-NV-1, V3-LIVE-STORES: need Redis or Cassandra (live vendor stores other than PostgreSQL and RabbitMQ); not consented.
- V5-R5-6-EXTRAS, PDC-D3-F02-EXTRAS, SKX-QDRANT, R-X4-E2E-KAFKA-NOT-RUN: vendor extras, a new dependency or Kafka; not consented.

Rows covered by an OPD row (for citation; none is closed by this record): A2-001 and A2-002 (OPD-02), B:EQOA-A1-012 (OPD-03), B:EQOA-A4-034 (OPD-04), C-SKILL-X, C-PDC-X, C-EBH-567 (OPD-07, in the part that asks for audit tasks; the A2-030 b and d parts are also covered by OPD-03), B:EQOA-A4-027 and B:W2:ECS-S5-13 (OPD-08), B:EQOA-A7-030 (OPD-09), A6-004 (OPD-14), A3-004 (OPD-15), MRP-OPPROFILE (OPD-16), MRP-DEFAULT-ALLOW and TLXV3-F1 (OPD-16a).

## 4. A reading that ECS-S5-34 must judge itself

OPD-02 speaks of "independent reviews". The register rows CUR-B1 and CUR-B2 ask whether a review by a separate AI session counts as independent. The package was presented when those separate-session reviews already existed. The orchestrator therefore reads OPD-02 as accepting them when they are positive. This is the orchestrator's reading, not the Operator's words. The Operator did not say it. The later ECS-S5-34 item has to judge that reading itself, and CUR-B1 and CUR-B2 stay open until it does.

## 5. Status of this record

This record sets no qualification status and closes no finding. It is a citation base for later items, which stay bound to their own criteria. It contains no personal data.
