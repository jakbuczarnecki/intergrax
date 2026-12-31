DRAFT, not a decision, no gate opened, no criterion accepted.

# II-W0-08: GATE-II-ENTRY decision dossier (draft)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W0-08; section 1.8a rule 4).

Gate authority: the Operator (DEC-01). Read at `ii-integration` `7c599b0b8f740ae6b8c0da29c86453be33dc3750`; ARCH-FREEZE documents at `e4dfffd6d0ea0db32903cf12b053cc60dd88e481`. `Q/` = `docs/project/maintainers/qualification/`; `W0` = `Q/intelligence_x/w0/`; `W1` = `Q/intelligence_x/w1/`.

## 1. Prerequisites

| Prerequisite | Source | State today | Still needed |
|---|---|---|---|
| ARCH-FREEZE formally closed | IIS-W0-08; master plan section 5 | **Not met.** ENTRY only, for M3 `af686cd497310f2133eae49caac86428a2a77546` (OD-AF-117); W8 remains | W8 and the formal closure publication (AFS-W8-06) |
| FOUNDATION-ACCEPTED recorded (IIS-W0-07) | Specification 1.7 | **Not recorded.** Draft `W0/II-W0-07_FOUNDATION_ACCEPTED_DRAFT.md`: of 83 rows, 43 evidence present at M3, 18 pending closure, 22 missing (scoped EC evidence) | Every bound criterion satisfied at exact SHA, independent verification, Operator record |
| EXIT-W0 (II-W0-01..06) | Specification 1.7 | II-W0-01..06 formally closed per `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` (W0 packages 6/6). The same register (:36) calls EXIT-W0 incomplete because IIS-W0-07 and -08 are not done (conflict, D-1). `W0/II-W0-0*_REVERIFICATION.md` change no status; the II-W0-05 one still lists open items for a new candidate | Operator or owner reading of D-1; the dossier then cites the EXIT-W0 record |
| AUTH-W1 | Specification 1.7 (external precondition; never a task dependency) | **No record found** | Operator decision (section 3) |
| Compatible baseline for W1 | Master plan section 5; IIS-W0-08 Scope | **Empty** (section 2) | A post-freeze SHA |
| Dependencies IIS-W0-01..07 accepted | IIS-W0-08 Depends | IIS-W0-07 not done; acceptance of IIS-W0-01..06 under this specification: no record read states it | Status from the goal or plan at decision time |

Acceptance of IIS-W0-08: signed by the Operator; references FOUNDATION-ACCEPTED, EXIT-W0 and the W1 baseline SHA; no self-referencing prerequisite.

## 2. W1 baseline SHA rule

1. It is a post-freeze SHA: taken only after ARCH-FREEZE is formally closed.
2. It contains **no Intelligence product change** (specification 1.8b B; IIS-W1-06 is measured there).
3. `ii-integration` carries Intelligence product changes, so no SHA of it can be the baseline.
4. It is recorded in the gate record and does not move; the integration branch takes it afterwards and becomes one candidate.
5. Proof to attach: the SHA, its branch, its relation to the closure record, and a check that no Intelligence implementation commit is its ancestor.

| Field | Value |
|---|---|
| W1 baseline SHA | |
| Branch | |
| No-Intelligence-change check (command, result) | |

## 3. Proposed AUTH-W1 scope (to accept or refuse)

Proposed text, not granted:

> AUTH-W1: execution of stage W1, tasks IIS-W1-01 to IIS-W1-09, at the recorded post-freeze baseline SHA: mechanism and contract inventory; documentation/code reconciliation; runtime connectivity audit; duplicate responsibility audit; design and sealing of the reference workload suite under independent custody; baseline measurement of the existing harness through the admitted runtime; classification of the 69 packages with thresholds and trial protocol locked; execution of the five environment trial families in a disposable authorized workspace; preparation of the ENV-QUALIFIED and GATE-II-ARCH decisions, which remain Operator decisions.
>
> Excluded: product code changes under W1; acceptance or publication of any W2+ result; any W1 result accepted before the GATE-II-ENTRY record; Docker, new vendors, production configuration, deployment or secrets; live provider calls unless separately authorized.

The phase-A W1 documents under `W1/` are candidates only. Nothing in them is accepted by this scope; each is confirmed at the accepted Foundation SHA.

## 4. Open Operator decisions touching W1

| Id | Question | Where prepared | Needed by | Blocks the gate |
|---|---|---|---|---|
| U-04 | Authority state of II-W1-01 before GATE-II-ENTRY (read-only, proposal-only per specification) | IIS-W1-01 | before II-W1-01 is accepted | No |
| U-05 | Independent custodian and sealed storage for the judged populations | `W1/II-W1-05_WORKLOAD_SUITE.md` section 6 (options; custodian appointed by the Operator) | IIS-W1-05; without it the judged populations stay empty | No |
| U-06 | DEC-13 refinement authority and defaults DEC-04, 05, 06, 15, 18 | `W1/II-W1-07_THRESHOLDS.md` section 5 (PROPOSED, not decisions) | IIS-W1-07 | No |
| U-07 | KPI thresholds, units, denominators, sample sizes | `W1/II-W1-07_THRESHOLDS.md` sections 2-3 (proposed) | IIS-W1-07, locked before any candidate result is measured or seen | No |
| DEC-07 (U-08) | Infrastructure outside the environment freeze | IIS-W7-07 | before GATE-II-ADAPTIVE | **Not W1-blocking** |

## 5. Source conflicts

| Id | Conflict |
|---|---|
| D-1 | `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`:36 puts IIS-W0-07 and -08 inside EXIT-W0; specification 1.7 defines EXIT-W0 = II-W0-01..06. Under the register reading IIS-W0-08 would require itself |
| D-2 | Master plan section 12 lists GATE-II-ENTRY prerequisites as AUTH-W1 and FOUNDATION-ACCEPTED; the specification adds EXIT-W0 (the master plan lists it under ENTRY-W1) |

Contradictions on the Foundation criteria: K-1..K-9 in the IIS-W0-07 draft.

## 6. Question to the Operator

To be asked only when section 1 shows ARCH-FREEZE closed and FOUNDATION-ACCEPTED recorded:

> ARCH-FREEZE is formally closed (record: `<path>`), FOUNDATION-ACCEPTED is recorded (`<path>`), EXIT-W0 is recorded (`<path>`). Do you (1) open GATE-II-ENTRY, (2) grant AUTH-W1 with the scope in section 3, and (3) set `<full SHA>` as the W1 baseline? Answer: **open** (all three) or **refuse** (with the point refused and why).

A refusal of any of the three leaves the gate closed.

| Field | Value |
|---|---|
| ARCH-FREEZE closure record | |
| FOUNDATION-ACCEPTED record | |
| EXIT-W0 reference | |
| AUTH-W1 (accept / refuse) | |
| Decision (open / refuse) | |
| Operator signature | |
| Date | |
