# Enterprise Campaign requirement trace

Snapshot: `8cde539138a572f1f40769ab906e75b509fa9bc9`. This is coverage/ownership accounting, not an accepted closure matrix. The source files are the authorities for literal original requirements; no historical procedural instruction is activated here. Acceptance references point to section 6 of [product roadmap](ENTERPRISE_CAMPAIGN_ROADMAP.md), or to the relevant external owner's canonical contract. Archived source rows retain all original text and provenance.

## EC04 requirements

This classification is binding. "Binding" elements are product or qualification conditions. "Not a roadmap condition" elements are historical procedure or one-time state; safeguards among them stay in force wherever the repository's own rules impose them, and this document neither repeats nor relaxes them. Literal text: [source record](enterprise_quality_oversight/eqo_closure/EC04_SOURCE_REQUIREMENTS.md).
| Source | Task | Binding | Not a roadmap condition |
|---|---|---|---|
| R01 | EC-01 | A GCA smoke obtained with `production_mode=False` is invalid; the non-qualifying GCA candidate is not part of the product. | Keeping a local checkpoint, changed-path inventory and others' uncommitted changes. |
| R02 | EC-02 | All: the locked OpenTelemetry SDK contract behind the existing `OtlpTransportPort`; resource and scope preservation; real SDK export, record mapping, serialization, collector success, explicit result, attribute preservation, timeout units, flush before close, idempotent close, no false pass or silent loss. | none |
| R03 | EC-03 | All: OTLP event delivery does not block valid admission executions; full admission qualification 7/7; fail-closed, identity, authorization and ownership-release assertions kept. | none |
| R04 | EC-04 | All: 4/4 lifecycle contracts with valid OTLP configuration; production refusal of a missing endpoint stays. | none |
| R05 | EC-05..07 | All: `production_mode=True`, exact environment and dependency admission, real composition and registry, canonical governance boundary, no LAB fallback, refusal without strict composition. | none |
| R06 | EC-05..07 | All: real policy bundle id, revision and digest, decision provenance, tenant and principal, task/run/execution/attempt and artifact binding; no synthetic bundle id. | none |
| R07 | EC-05..07 | All: same-instance authorized agent and operation port, durable invocation authority, execution/receipt/bundle/continuation ownership, cleanup, no in-memory substitutes. | none |
| R08 | EC-07 | All: health 200, agent listing, completed `external_contractor.adapt`, smoke 3/3, explicit STRICT witness. | none |
| R09 | EC-05..07 | All: affected D4, AC3, revision-mismatch and tier-boundary tests pass; no assertion weakened. | none |
| R10 | EC-08 | Exact membership of three new heuristic hits and one removed candidate; classifier unchanged; COMPAT-X gates pass; negative controls for extra path, hidden removal and balanced substitution; no baseline or heuristic change to obtain a pass. | The act of approving the membership. |
| R11 | EC-08 | 26 production paths settled on owner provenance and valid witnesses; exact membership; regression evidence; mechanical exit contract; counters recomputed; DUP-X pin kept; no path with failing or missing witnesses. | Owner binding in ticket form; approval of scope extensions. |
| R12 | EC-08 | Exactly the stale row `intergrax/runtime/__init__.py` removed, blobs shown identical, other records and assertions unchanged. | none |
| R13 | EC-09..13 | 186 finding IDs; 34 earlier dispositions kept; 77 obligation patches used; the corrections possible among the 57 delivered, exact blockers otherwise; no new exception or BLOCKS change without the reserved decision. | Per-item authorization steps. |
| R14 | EC-14 | 1073 unique `reg_id`; before values verified, after values deterministic, reconciliation consistent, delta independently reviewable; owner, impact, exception, lifecycle and meta-link holds change only by the reserved decisions. | The steward role that applied the first delta. |
| R15 | EC-15 | All: the four evidence dispositions and equality conditions; doubt revalidates. | The delivery-method contract it cites as source. |
| R16 | EC-16 | 18/18 layers accounted, real change impact, targeted replays run, full requalification kept where required, PT-Q gates stay with their owner. | Approval of individual replays. |
| R17 | EC-17 | 13 W2 items, 12 work areas, 51 findings: evidence, disposition, independent audit, defect correction and closure, or an exact blocker; probes and oracles fixed and hashed before execution; results meet the stated acceptance criteria. | The stage codes (DES..CLS) as a work organisation. |
| R18 | EC-18 | 151 task IDs, their dependencies, the C01-C25 matrix, no promotion without evidence, changes since the previous checkpoint. | none |
| R19 | EC-19 | See the element table below. | See the element table below. |
| R20 | EC-23 | Results of all requirements with real gate results, residuals and measurement sources; missing measurements marked unavailable; one consolidated record of all 20 results. | Delivery-process metrics and the report layout. |

R19 (original title "Governance and publication"), element by element:

| Original element | Binding | Not a roadmap condition |
|---|---|---|
| authorized write-set | No scope exclusion or unaccounted product change in the qualified revision (C10, C12). | Declaring a write set in advance. |
| applicable approved plan digest | none | Whole element. |
| required gates | Required quality and security gates pass on the qualified revision. | Who runs them. |
| actual commit | The result exists at an identifiable revision. | How it is committed. |
| correct Ref trailers | Results are traceable to their revision (roadmap section 8). | Trailer format. |
| push to origin/development | Qualified code and evidence is on the integration branch (C21). | Push, PR and merge procedure. |
| verified remote SHA | Evidence is bound to the published revision it qualifies (C11). | none |
| preserved candidate ancestry | Evidence revisions are ancestors of the candidate or the evidence is rerun. | none |
| zero force push | Qualified history and evidence revisions stay resolvable. | The push rule itself. |
| zero gate bypass | No required gate is bypassed. | none |
| zero self-approval | none | Whole element: who may authorize. |
| zero self-certification | Independent qualification evidence exists. | How an independent assessment is organised. |

The owner-binding condition of the earlier adopted R19 wording (observability, compatibility/replay, W4, evidence debt, strict GCA; OTLP, P2C and lifecycle results preserved) is retained in EC-19.

EC-P historical task trace: 00/00b/01→snapshot/provenance; 02→EC-04; 03/04/05/06/11/12/13→EC-05–07 (12 also R13 in later inconsistent checkpoint); 07/09→EC-01/19; 08→EC-04 historical deviation; 10→EC-08; 14→EC-09–13; 15→EC-14; 16→EC-02/03; 17→EC-15–18/23; 18/26→EC-19; 19→EC-21; 20→EC-20; 21→EC-22/external gates; 22→EC-18; 23→EC-23. Original plan remains archived unchanged below banner.

## WBS coverage — 151 unique source IDs

From the WBS and DAG only an item's product condition and technical dependencies bind; wording there about merges, reports or stages is historical, and where an item names only such a step its binding result is that of the EC task it maps to. The table maps every exact WBS ID; acceptance wording remains in [WBS source](enterprise_quality_oversight/eqo_closure/EQO_MASTER_COMPLETION_WBS.json) and is retained at the source, including historical artefact names. The mapping is a responsibility and acceptance crosswalk, not reassignment or certification. W0 historical provenance, W2 13 AF-owned nodes, W3 96 (12×8) EQO workstream evidence, W4 6, C 6, E 6, X 8, CL/RV 1 each, W7 4, W8 3, W9 2. No procedure, roles or publication sequencing copied into the product DAG.

| WBS ID | Product acceptance / owner | Source dependencies (historical IDs, not product scheduling) |
|---|---|---|
| EQO-W0-01 | EC-24 / baseline check | — |
| EQO-W0-02 | EC-24 / baseline check | — |
| EQO-W0-03 | EC-24 / baseline check | — |
| EQO-W0-04 | EC-24 / baseline check | — |
| EQO-W0-05 | EC-24 / baseline check | — |
| EQO-W2-01 | EC-17 / AF W2 owner | EQO-W0-03 |
| EQO-W2-02 | EC-17 / AF W2 owner | EQO-W0-01 |
| EQO-W2-03 | EC-17 / AF W2 owner | — |
| EQO-W2-04 | EC-17 / AF W2 owner | — |
| EQO-W2-05 | EC-17 / AF W2 owner | EQO-W0-02 |
| EQO-W2-06 | EC-17 / AF W2 owner | — |
| EQO-W2-07 | EC-17 / AF W2 owner | — |
| EQO-W2-08 | EC-17 / AF W2 owner | — |
| EQO-W2-09 | EC-17 / AF W2 owner | — |
| EQO-W2-10 | EC-17 / AF W2 owner | EQO-W0-04 |
| EQO-W2-11 | EC-17 / AF W2 owner | — |
| EQO-W2-12 | EC-17 / AF W2 owner | EQO-W0-02 |
| EQO-W2-13 | EC-17 / AF W2 owner | — |
| EQO-W3-WB01-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB01-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB01-DES |
| EQO-W3-WB01-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB01-EXE |
| EQO-W3-WB01-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB01-EVD |
| EQO-W3-WB01-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB01-EVD |
| EQO-W3-WB01-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB01-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB01-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB01-DIS, EQO-W3-WB01-AUD |
| EQO-W3-WB02-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB02-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB02-DES |
| EQO-W3-WB02-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB02-EXE |
| EQO-W3-WB02-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB02-EVD |
| EQO-W3-WB02-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB02-EVD |
| EQO-W3-WB02-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB02-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB02-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB02-DIS, EQO-W3-WB02-AUD |
| EQO-W3-WB03-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB03-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB03-DES |
| EQO-W3-WB03-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB03-EXE |
| EQO-W3-WB03-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB03-EVD |
| EQO-W3-WB03-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB03-EVD |
| EQO-W3-WB03-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB03-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB03-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB03-DIS, EQO-W3-WB03-AUD |
| EQO-W3-WB04-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB04-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB04-DES |
| EQO-W3-WB04-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB04-EXE |
| EQO-W3-WB04-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB04-EVD |
| EQO-W3-WB04-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB04-EVD |
| EQO-W3-WB04-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB04-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB04-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB04-DIS, EQO-W3-WB04-AUD |
| EQO-W3-WB05-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB05-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB05-DES |
| EQO-W3-WB05-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB05-EXE |
| EQO-W3-WB05-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB05-EVD |
| EQO-W3-WB05-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB05-EVD |
| EQO-W3-WB05-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB05-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB05-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB05-DIS, EQO-W3-WB05-AUD |
| EQO-W3-WB06-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB06-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB06-DES |
| EQO-W3-WB06-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB06-EXE |
| EQO-W3-WB06-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB06-EVD |
| EQO-W3-WB06-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB06-EVD |
| EQO-W3-WB06-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB06-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB06-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB06-DIS, EQO-W3-WB06-AUD |
| EQO-W3-WB07-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB07-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB07-DES |
| EQO-W3-WB07-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB07-EXE |
| EQO-W3-WB07-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB07-EVD |
| EQO-W3-WB07-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB07-EVD |
| EQO-W3-WB07-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB07-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB07-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB07-DIS, EQO-W3-WB07-AUD |
| EQO-W3-WB08-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB08-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB08-DES |
| EQO-W3-WB08-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB08-EXE |
| EQO-W3-WB08-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB08-EVD |
| EQO-W3-WB08-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB08-EVD |
| EQO-W3-WB08-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB08-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB08-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB08-DIS, EQO-W3-WB08-AUD |
| EQO-W3-WB09-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB09-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB09-DES |
| EQO-W3-WB09-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB09-EXE |
| EQO-W3-WB09-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB09-EVD |
| EQO-W3-WB09-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB09-EVD |
| EQO-W3-WB09-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB09-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB09-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB09-DIS, EQO-W3-WB09-AUD |
| EQO-W3-WB10-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB10-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB10-DES |
| EQO-W3-WB10-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB10-EXE |
| EQO-W3-WB10-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB10-EVD |
| EQO-W3-WB10-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB10-EVD |
| EQO-W3-WB10-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB10-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB10-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB10-DIS, EQO-W3-WB10-AUD |
| EQO-W3-WB11-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB11-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB11-DES |
| EQO-W3-WB11-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB11-EXE |
| EQO-W3-WB11-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB11-EVD |
| EQO-W3-WB11-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB11-EVD |
| EQO-W3-WB11-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB11-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB11-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB11-DIS, EQO-W3-WB11-AUD |
| EQO-W3-WB12-DES | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB12-EXE | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB12-DES |
| EQO-W3-WB12-EVD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB12-EXE |
| EQO-W3-WB12-DIS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB12-EVD |
| EQO-W3-WB12-AUD | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB12-EVD |
| EQO-W3-WB12-COR | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB12-DRV | EC-17 / EQO WB owner | EQO-W0-01 |
| EQO-W3-WB12-CLS | EC-17 / EQO WB owner | EQO-W0-01, EQO-W3-WB12-DIS, EQO-W3-WB12-AUD |
| EQO-W4-01 | EC-09 / B2 owner | EQO-W0-05 |
| EQO-W4-02 | EC-09 / B2 owner | EQO-W4-01 |
| EQO-W4-03 | EC-09 / B2 owner | EQO-W4-01 |
| EQO-W4-04 | EC-09 / B2 owner | EQO-W4-01 |
| EQO-W4-05 | EC-09 / B2 owner | EQO-W4-01 |
| EQO-W4-CLS | EC-09 / B2 owner | EQO-W4-01, EQO-W4-02, EQO-W4-03, EQO-W4-04, EQO-W4-05 |
| EQO-C-01 | EC-16 / Campaign C owner | EQO-W0-01 |
| EQO-C-02 | EC-16 / Campaign C owner | EQO-W2-05 |
| EQO-C-03 | EC-16 / Campaign C owner | EQO-W0-01 |
| EQO-C-04 | EC-16 / Campaign C owner | EQO-C-03 |
| EQO-C-05 | EC-26 / post-FCS replay binding | EQO-C-03 |
| EQO-C-CLS | EC-16 / Campaign C owner | EQO-C-01, EQO-C-02, EQO-C-03 |
| EQO-E-01 | EC-14 / EDER owner | EQO-W0-02 |
| EQO-E-02 | EC-14 / EDER owner | EQO-E-01 |
| EQO-E-03 | EC-14 / EDER owner | EQO-E-02 |
| EQO-E-04 | EC-14 / EDER owner | EQO-E-02 |
| EQO-E-05 | EC-14 / EDER owner | EQO-E-02 |
| EQO-E-CLS | EC-14 / EDER owner | EQO-E-01, EQO-E-02 |
| EQO-X-01 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W2-02 |
| EQO-X-02 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-X-03 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-X-04 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-X-05 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-C-03 |
| EQO-X-06 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-X-07 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-X-08 | EC-25 / cross-cutting finding (AF evidence reused) | EQO-W0-01 |
| EQO-CL-01 | EC-09/17 / finding owner | — |
| EQO-RV-01 | EC-15 / EQO owner | — |
| EQO-W7-01 | EC-26 / post-FCS | FCS |
| EQO-W7-02 | EC-26 / post-FCS | EQO-W7-01 |
| EQO-W7-03 | EC-26 / post-FCS | EQO-W7-02 |
| EQO-W7-04 | EC-26 / post-FCS | EQO-W7-01 |
| EQO-W8-01 | EC-26 / post-M3 | M3 |
| EQO-W8-02 | EC-26 / post-M3 | EQO-W8-01 |
| EQO-W8-CLS | EC-26 / post-M3 | EQO-W8-01 |
| EQO-W9-01 | EC-26 / post-M3 | EQO-W8-CLS |
| EQO-W9-02 | EC-26 / post-M3 | EQO-W9-01, FCS ancestry |

## Finding coverage — 240 unique source rows

Source [master finding matrix](enterprise_quality_oversight/eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl), [B2](enterprise_quality_oversight/eqo_closure/EQO_B2_DISPOSITION.jsonl), [B1](enterprise_quality_oversight/eqo_closure/EQO_B1_ADVERSARIAL_TEST_MATRIX.jsonl), [owner evidence](enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/PACKAGE_D_W4_OWNER_DELIVERY_EVIDENCE.jsonl), and original campaign A FINDINGS.jsonl. B2 186 (95 DOC_FIX_BY_OWNER, 79 OWNER_DECISION, 7 REQUALIFY, 5 NONE), B1 51, no overlap, remaining 3 (A3-004/A6-004 Campaign C and A2-025 historical AF merge). Owner evidence is 57-row subset of B2; its historic disposition is not an independent closure. Historical status is preserved and never upgraded.

**Per-finding acceptance text** is not the matrix field `final_closure_criterion` (identical in all rows). It is: `acceptance_preserved` in the [W4 accounting](enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl) (the 186 non-B1, non-C findings); `closure_condition` in the [evidence-debt register](enterprise_debt_register/register.jsonl) (239 findings, including B1); title and recommendation in [Campaign A findings](enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl). Only the product condition is binding; wording about tickets, sessions, pull requests or merge windows in those files is historical procedure. A required independence or exact-revision condition stays binding. `closure_condition` is read at the register version pinned by the authorization of the work; later edits of the register record dispositions and may add a more specific condition for a row, but never remove or weaken the pinned one. Severity and W4 status are copied from those sources and are not re-evaluated.

| Finding | Severity | Source route / product acceptance | Canonical owner | Historical D subset disposition | Latest published W4 status |
|---|---|---|---|---|---|
| EQOA-A1-001 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner (Operator) | ALREADY_CORRECTED_VERIFIED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-002 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner (Operator) / PROD-Q | ALREADY_CORRECTED_VERIFIED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-001 | HIGH | EQO-X-02 / EC-25 (OWNER_DECISION) | TOOL-LIFE-X / Roadmap owner (Operator) | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-002 | BLOCKER | EQO-X-02 / EC-25 (OWNER_DECISION) | ARCH-FREEZE / Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A1-003 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | TRACE-X / PROD-Q owners | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-004 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner (Operator) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-001 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | FRZ checklist owner (Operator) | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-002 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-003 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-004 | MEDIUM | Campaign C / EC-16 | HIST campaign / ARCH-FREEZE | — | — |
| EQOA-A4-002 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | SKILL-X / durability owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-004 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | HIST campaign / TOOL-LIFE-X owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A6-001 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ENT-AUDIT-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A6-002 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Delivery DevOS / IIAC-GOV-1 | — | OWNER_DECISION_REQUIRED |
| EQOA-A1-005 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner (Operator) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A0-001 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-002 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-003 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-004 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-005 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-006 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | ENT-AUDIT-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-007 | HIGH | EQO-X-03 / EC-25 (OWNER_DECISION) | PDC-X / IIAC-GOV-1 | — | OWNER_DECISION_REQUIRED |
| EQOA-A0-008 | MEDIUM | EQO-W4-04 / EC-09 (REQUALIFY) | PDC-X (T-IGX-041-J EBH-7 re-pin) | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A4-003 | BLOCKER | EQO-W2-02 / EC-17 (OWNER_DECISION) | ARCH-FREEZE (FRZ-BND-03 owner) | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-004 | HIGH | EQO-W2-02 / EC-17 (OWNER_DECISION) | ARCH-FREEZE / Tier-2 agents owners | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-005 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Dependency governance owner (DEP4) | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-006 | MEDIUM | WB02 / EC-17 | TENANT-X / PDC-X D4 | — | — |
| EQOA-A1-006 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner (Operator) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-007 | INFO | EQO-W4-05 / EC-09 (NONE) | Roadmap owner (Operator) | — | NONE_JUSTIFICATION_REUSED |
| EQOA-A2-006 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | IIAC-GOV-1 / EVOL-X owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-007 | LOW | WB05 / EC-17 | ARCH-FREEZE (FRZ-BND-03) | — | — |
| EQOA-A3-005 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | FRZ checklist owner (Operator) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A6-003 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ENT-AUDIT-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A3-006 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | FRZ checklist owner (Operator) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-008 | INFO | EQO-W4-05 / EC-09 (NONE) | EQO-A executor / Operator | — | NONE_JUSTIFICATION_REUSED |
| EQOA-A6-004 | MEDIUM | Campaign C / EC-16; coverage-map extension in EC-12 | ENT-AUDIT-X | — | — |
| EQOA-A6-005 | MEDIUM | EQO-W4-02 / EC-09/EC-12 (DOC_FIX_BY_OWNER) | ENT-AUDIT-X | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A6-006 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ENT-AUDIT-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A6-007 | MEDIUM | WB11 / EC-17 | ENT-AUDIT-X | — | — |
| EQOA-A6-008 | LOW | EQO-W4-02 / EC-09/EC-13 (DOC_FIX_BY_OWNER) | ENT-AUDIT-X | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-033 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Register owners (Operator) | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-034 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Register owners (Operator) | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-035 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Register owners (Operator) | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-036 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Roadmap owner / PDC-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-037 | MEDIUM | WB11 / EC-17 | QUAL-X / EBH-7 | — | — |
| EQOA-A1-023 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Autonomous Work / Integrations (AW-7C) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-024 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Governance domain | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-008 | LOW | WB11 / EC-17 | ARCH-FREEZE | — | — |
| EQOA-A1-009 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | HARNESS residual owner (Harness AI program) / ARCH-FREEZE | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-010 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE / TRACE-X SSOT owner (SIGN-6_TRACE publication) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-011 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A1-012 | LOW | WB11 / EC-17 | COMPAT-X stage owner | — | — |
| EQOA-A1-013 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap S01 maintainers (PROD-Q stage owner) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-014 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PROD-Q stage owner (roadmap S01) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-015 | LOW | WB11 / EC-17 | PROD-Q stage owner | — | — |
| EQOA-A1-016 | INFO | EQO-W4-05 / EC-09 (NONE) | Operator / ARCH-FREEZE | — | NONE_JUSTIFICATION_REUSED |
| EQOA-A1-017 | MEDIUM | EQO-X-08 / EC-25 (OWNER_DECISION) | Operator (roadmap status) / TOOL-LIFE-X stage owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A1-018 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator / DIST-SCALE-X stage owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A1-019 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap maintainers (EBH-6 stage owner) | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-020 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X program owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A1-021 | MEDIUM | WB01 / EC-17 | ARCH-FREEZE program owner | — | — |
| EQOA-A1-022 | INFO | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap maintainers | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-041 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-042 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE (HARNESS program) | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-043 | MEDIUM | WB07 / EC-17 | Stage owners (HARNESS, LLM, RAG, Memory) | — | — |
| EQOA-A2-044 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | HARNESS program | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-011 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-012 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Integrations domain | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A2-013 | INFO | EQO-W4-05 / EC-09 (NONE) | HARNESS program | — | NONE_JUSTIFICATION_REUSED |
| EQOA-A2-014 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-015 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | BLOCKED_FORMAL_ACCEPTANCE | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-016 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A2-017 | INFO | EQO-X-08 / EC-25 (OWNER_DECISION) | PDC-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-018 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | SCENARIO-FACTORY-X | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-007 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Stage owners / ARCH-FREEZE | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-008 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-009 | MEDIUM | WB05 / EC-17 | PDC-X D6 / ARCH-FREEZE | — | — |
| EQOA-A2-010 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Autonomous Work / Integrations | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-045 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Harness program owner | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-046 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Harness program owner | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-047 | MEDIUM | WB04 / EC-17 | QUAL-X / ARCH-FREEZE | — | — |
| EQOA-A2-048 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-049 | MEDIUM | WB07 / EC-17 | TRACE-X stage owner / ARCH-FREEZE | — | — |
| EQOA-A2-019 | MEDIUM | WB10 / EC-17 | TRACE-X stage owner / PDC-X D7 | — | — |
| EQOA-A2-020 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-021 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-050 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-051 | MEDIUM | WB11 / EC-17 | QUAL-X | — | — |
| EQOA-A2-022 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-023 | MEDIUM | WB11 / EC-17 | PROD-Q | — | — |
| EQOA-A2-024 | MEDIUM | WB11 / EC-17 | PROD-Q | — | — |
| EQOA-A2-025 | BLOCKER | EC-25: recorded MERGED without ticket, PR or merge SHA; unverified until exact-SHA re-audit or explicit independence statement | ARCH-FREEZE | — | — |
| EQOA-A2-026 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | QUAL-X / SKILL-X / TOOL-LIFE-X owners | — | EXACT_BLOCKER |
| EQOA-A2-027 | MEDIUM | WB09 / EC-17 | Agent Skills domain | — | — |
| EQOA-A2-028 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | TOOL-LIFE-X | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-029 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | EBH-6 stage owner / Operator | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-030 | MEDIUM | WB10 / EC-17 | ARCH-FREEZE | — | — |
| EQOA-A2-031 | MEDIUM | WB12 / EC-17 | NPSC owner / ARCH-FREEZE | — | — |
| EQOA-A2-032 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-033 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Stage owners | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-034 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-035 | MEDIUM | EQO-W4-04 / EC-09 (REQUALIFY) | PDC-X | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A2-036 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ENT-AUDIT-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A2-037 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-038 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A2-039 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Roadmap owner | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A2-040 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-029 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-030 | MEDIUM | EQO-W4-04 / EC-09 (REQUALIFY) | ARCH-FREEZE | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A3-007 | INFO | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-008 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-009 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-010 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-011 | LOW | WB05 / EC-17 | EBH-2G owner | — | — |
| EQOA-A3-012 | HIGH | EQO-X-05 / EC-25 (REQUALIFY) | TENANT-X / PDC-X D2 | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A3-013 | MEDIUM | EQO-W4-04 / EC-09 (REQUALIFY) | TENANT-X / ARCH-FREEZE | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A3-014 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | COMPAT-X / STATE-X / PDC-X D8 | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-015 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Operator | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-016 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | CTRL-X / ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-017 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | HARNESS-FINAL owner / ARCH-FREEZE | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A3-018 | LOW | EQO-W4-02 / EC-09/EC-10 (DOC_FIX_BY_OWNER) | STATE-X owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-019 | MEDIUM | WB12 / EC-17 | EBH-7 / ARCH-FREEZE | — | — |
| EQOA-A3-020 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Checklist maintainer | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-021 | MEDIUM | EQO-X-08 / EC-25 (OWNER_DECISION) | ARCH-FREEZE / PDC-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-022 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-023 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | QUAL-X / TOOL-LIFE-X stage owners | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-024 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | CTRL-X / QUAL-X / PDC-X D6 | OWNER_PATCH_DELIVERED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A3-025 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROD-Q / ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-026 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE B7 (T-B7-PROMOTE-BND) | — | OWNER_DECISION_REQUIRED |
| EQOA-A3-027 | MEDIUM | WB03 / EC-17 | PROD-Q | — | — |
| EQOA-A3-028 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE B7 (T-B7-PROMOTE-BND) | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A4-044 | MEDIUM | WB01 / EC-17 | Execution Engine owner (HARNESS/EBH-4 line); ARCH-FREEZE | — | — |
| EQOA-A4-009 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | Nexus/Execution owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-010 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Governance domain owner; EBH-6 / FRZ-DOC rows | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-011 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Platform Foundation domain owner; ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-012 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE / roadmap owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-013 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE / roadmap owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-014 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Agent contracts domain owner | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-015 | MEDIUM | WB01 / EC-17 | Governance + Execution owners | — | — |
| EQOA-A4-016 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | LLM domain owner (EBH-2E) / ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-017 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Modality / model_inference owner (PDC-X D3 MODEL-RUNTIME) | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-018 | MEDIUM | EQO-W4-02 / EC-09/EC-11 (DOC_FIX_BY_OWNER) | LLM domain owner (EBH-2E) / Modality owner | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-019 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | CONFIG-X / RAG / Notifications owners | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-020 | MEDIUM | WB05 / EC-17 | Integrations owner (EBH-2F) / ARCH-FREEZE | — | — |
| EQOA-A4-021 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | MCP-SERVER-X owner | ALREADY_CORRECTED_VERIFIED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-022 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Tools domain owner | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-023 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Tools / Marketplace / Platform Plugins owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-024 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | STATE-X owner / CONFIG-X owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-025 | MEDIUM | WB06 / EC-17 | CONFIG-X owner | — | — |
| EQOA-A4-026 | MEDIUM | WB03 / EC-17 | Runtime interactions owner / PROD-Q | — | — |
| EQOA-A4-027 | MEDIUM | WB02 / EC-17 | TENANT-X owner / PROD-Q | — | — |
| EQOA-A4-028 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-029 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Memory domain owner | ALREADY_CORRECTED_VERIFIED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-030 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | Memory domain owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-031 | LOW | WB03 / EC-17 | Context Engineering owner | — | — |
| EQOA-A4-032 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROD-Q | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-033 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A4-034 | LOW | WB07 / EC-17 | HARNESS-W4 / PROD-Q | — | — |
| EQOA-A4-035 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROD-Q | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-036 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROD-Q | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-037 | MEDIUM | WB03 / EC-17 | GOV-X / PROD-Q | — | — |
| EQOA-A4-038 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | EVOL-X / ENT-AUDIT-X / PDC-X owners (ARCH-FREEZE documentation) | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-039 | LOW | WB12 / EC-17 | PDC-X D8 / PROOF_RECEIPTS owner | — | — |
| EQOA-A4-040 | MEDIUM | WB09 / EC-17 | PDC-X D4 / PROD-Q (delivery held under ARCH-FREEZE) | — | — |
| EQOA-A4-041 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE documentation; QUAL-X owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A4-042 | LOW | WB06 / EC-17 | CONFIG-X owner | — | — |
| EQOA-A4-043 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROOF_RECEIPTS owner / LKW-PROOF-04..05 | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-045 | LOW | WB07 / EC-17 | PDC-X D8 | — | — |
| EQOA-A4-046 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A4-047 | MEDIUM | WB12 / EC-17 | SCENARIO-FACTORY-X | — | — |
| EQOA-A5-001 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | Integrations owner / ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A5-002 | MEDIUM | WB06 / EC-17 | PDC-X D3 | — | — |
| EQOA-A5-003 | LOW | WB01 / EC-17 | PDC-X D6 / ARCH-FREEZE | — | — |
| EQOA-A5-004 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Harness / TOOL-LIFE-X owner | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A5-005 | INFO | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Tools domain owner | — | EXACT_BLOCKER |
| EQOA-A5-006 | INFO | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A5-011 | MEDIUM | EQO-W4-04 / EC-09 (REQUALIFY) | TENANT-X stage owner / ARCH-FREEZE | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A5-012 | LOW | WB10 / EC-17 | STATE-X / TRACE-X stage owners | — | — |
| EQOA-A5-013 | INFO | EQO-W4-05 / EC-09 (NONE) | PDC-X D6 / TENANT-X owner | — | NONE_JUSTIFICATION_REUSED |
| EQOA-A5-007 | HIGH | EQO-X-04 / EC-25 (REQUALIFY) | ROADMAP-REPLAY-X / PDC-X | — | REQUALIFY_BOUND_TO_FORMAL_GATE |
| EQOA-A5-008 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE | — | EXACT_BLOCKER |
| EQOA-A5-009 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | DIST-SCALE-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A5-010 | MEDIUM | WB12 / EC-17 | DUP-X | — | — |
| EQOA-A5-014 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PRE-ENT campaign owner (T-IGX-034-A) / Operator | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A5-015 | LOW | WB04 / EC-17 | ARCH-FREEZE | — | — |
| EQOA-A7-001 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ENT-AUDIT-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-002 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ARCH-FREEZE / Observability / platform | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-003 | MEDIUM | WB11 / EC-17 | ARCH-FREEZE | — | — |
| EQOA-A7-004 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | platform | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-005 | INFO | EQO-X-08 / EC-25 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-006 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | EBH-6 owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-007 | MEDIUM | WB11 / EC-17 | Qualification / EBH-6 owner | — | — |
| EQOA-A7-008 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | EBH-7 owner / Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-009 | MEDIUM | WB02 / EC-17 | Tenant platform | — | — |
| EQOA-A7-010 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | EBH-7 / DUP-X owners | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-011 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | DUP-X / EBH-6 owners | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-017 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-018 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-019 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-020 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | TRACE-X / roadmap owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-021 | MEDIUM | WB05 / EC-17 | ARCH-FREEZE B7 | — | — |
| EQOA-A7-022 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | MCP-SERVER-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-023 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-024 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | HIST campaign / roadmap owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A7-012 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-013 | MEDIUM | WB04 / EC-17 | PDC-X D6 / Operator | — | — |
| EQOA-A7-014 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | PDC-X | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-015 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-016 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X D1/D2/D6/D7/D8 | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A7-025 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-026 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Operator / ticket owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A7-027 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-028 | MEDIUM | WB02 / EC-17 | EBH-7 / Operator | — | — |
| EQOA-A7-029 | INFO | EQO-X-08 / EC-25 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A7-030 | MEDIUM | WB01 / EC-17 | Operator / TOOL-LIFE-X and SKILL-X owners | — | — |
| EQOA-A7-031 | LOW | WB02 / EC-17 | EBH-7 | — | — |
| EQOA-A7-032 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | EBH-6 / DUP-X | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A8-001 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X D5 (reconciliation PDC-D5-R016) | BLOCKED_EXACT_AUTHORITY | MISSING_OWNER_AUTHORIZATION |
| EQOA-A8-002 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-003 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE (DUP-X scope) | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-004 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-005 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PDC-X D1/D2 and domain owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A8-006 | LOW | WB02 / EC-17 | Domain owners; PROD-Q | — | — |
| EQOA-A8-007 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Domain owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A8-008 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Stage owner (AW / Capability Catalog) | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A8-009 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | AW stage owner | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A8-010 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | ERL stage owner / C17 | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |
| EQOA-A8-011 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | COMPAT-X owner | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A8-012 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | PROOF_RECEIPTS owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-013 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | ARCH-FREEZE | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-014 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | A4 / Operator | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-015 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Domain owners | — | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE |
| EQOA-A8-016 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | PLATFORM_PLUGINS owner | ALREADY_CORRECTED_VERIFIED | MISSING_OWNER_AUTHORIZATION |
| EQOA-A8-017 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | PDC-X D8 | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-018 | MEDIUM | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | EVOL-X / MCP-SERVER-X / SFX / PDC-X doc owners | PARTIAL_OWNER_PATCH | MISSING_OWNER_AUTHORIZATION |
| EQOA-A8-019 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Docs governance / feature owners | — | EXACT_BLOCKER |
| EQOA-A8-020 | MEDIUM | WB12 / EC-17 | RAG / LCI owner; Token Optimization owner | — | — |
| EQOA-A8-021 | MEDIUM | EQO-W4-03 / EC-09 (OWNER_DECISION) | Operator / roadmap owner | — | OWNER_DECISION_REQUIRED |
| EQOA-A8-022 | LOW | EQO-W4-03 / EC-09 (OWNER_DECISION) | MCP-SERVER-X owner / PROD-Q | OD-AF-38 ruling 3 (2026-12-20): outside FRZ-BND-06, recorded as a limitation (docs only); the W4 status cell is unchanged. OD-AF-38 ruling 1 (ProofReceipt, A4-039) is a separate finding. | OWNER_DECISION_REQUIRED |
| EQOA-A8-023 | LOW | EQO-W4-02 / EC-09 (DOC_FIX_BY_OWNER) | Feature doc owners | — | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION |

## C01–C25 coverage

Literal criteria and their met conditions are in the [closure-criteria register](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md). The [closure matrix](enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md) holds the latest published status (EC-03 checkpoint, not re-evaluated here); it contains no criterion text. No row is fully met. Routes in the third column are this consolidation's assignment, not source statements.

| Criterion | Historical status | EC contribution or external owner |
|---|---|---|
| C01 | PARTIALLY_MET | EC-09/17/18 |
| C02 | PARTIALLY_MET | EC-17 |
| C03 | PARTIALLY_MET | EC-17 |
| C04 | PARTIALLY_MET | EC-16 |
| C05 | PARTIALLY_MET | EC-14 |
| C06 | PARTIALLY_MET | EC-12 / AF |
| C07 | NOT_MET | EC-25 / AF |
| C08 | PARTIALLY_MET | EC-17 / AF TENANT-X |
| C09 | NOT_MET | AF FCS/M3; EC-26 |
| C10 | NOT_MET | EC-18/26 |
| C11 | PARTIALLY_MET | EC-18 |
| C12 | PARTIALLY_MET | EC-18 |
| C13 | NOT_VERIFIED | EC-18 |
| C14 | PARTIALLY_MET | EC-25 / AF KR |
| C15 | NOT_VERIFIED | EC-04/07 |
| C16 | NOT_VERIFIED | EC-25 / AF RB-2 |
| C17 | NOT_VERIFIED | EC-17 / AF TENANT-X |
| C18 | PARTIALLY_MET | EC-09/14 |
| C19 | PARTIALLY_MET | IIAC owner / AF RB-2 |
| C20 | PARTIALLY_MET | EC-15/17/23 |
| C21 | PARTIALLY_MET | EC-23 |
| C22 | NOT_VERIFIED | EC-22/18 |
| C23 | PARTIALLY_MET | EC-18 |
| C24 | NOT_MET | EC-26 / AF M3 |
| C25 | NOT_MET | EC-26 |

## Dependency verification and limitations

Parsed all WBS Dependencies and expanded each wildcard WB edge by WB01–WB12 from source DAG. 151 distinct WBS nodes; 340 edge occurrences (including duplicated edges across source lists); topological traversal covered all nodes including the 4 non-WBS references FCS, M3, FCS ancestry, ARCH-FREEZE-PT-Q02-GATE. No directed cycle detected in that expanded static graph. FCS, M3, PT-Q02 are external AF milestones; FCS ancestry is a semantic prerequisite, not a task ID. Critical path list additionally uses group aliases EQO-W3-WB01 and EQO-W3-WB03; resolve through their eight constituent WBS rows, not invented tasks. Conditional COR/DRV edges require actual finding/pin change; this is not proof of dynamic graph reachability or closure. Product graph in roadmap has no dependency from EC pre-G2 delivery to EQO W9. Its ordering admits independent work and preserves evidence invalidation.

The dependency column of the WBS table shows only the WBS `Dependencies` field; the [source DAG](enterprise_quality_oversight/eqo_closure/EQO_MASTER_DEPENDENCY_DAG.json) holds further edges (including closure gates into ARCH-FREEZE PT-Q02) and is part of the dependency set. Product scheduling follows the roadmap graph, which places baseline checks in EC-24 (early), cross-cutting findings in EC-25 and post-FCS work in EC-26 (late) so that no cycle arises between accounting, campaign work and the freeze ladder.

Known limitation: the source record is a copy of a local transcript and has had no independent review.
