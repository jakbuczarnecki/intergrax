# EDER Operator-tier register record, 2026-12-14 (AFS-W2-03-P30, PR B)

This record carries the register edits that need the Operator tier of the merge guard. It is a proposal until the Operator merges the PR that adds it: every edit below is effective only by the Operator's own merge of that PR. It signs nothing for the Operator, closes no row on its own say and changes no qualification status. Agent-tier edits are in PR A (`EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl`).

## 1. The decisions

The Operator decision of 2026-12-14 on the EDER P28 package is kept verbatim, with its English rendering, in `EDER_OPERATOR_DECISION_RECORD_AFS_W2_03_P30.md` (PR A, section 1). The parts used here: Q1 A, Q2 B (D-0065, F-0196) and C-or-B (F-0204), Q6 A, 'carry out the recommended resolutions of the EDER cards C1-C7, keeping the individual conditions, mandatory evidence, independent audits and existing limitations; do not automatically accept unresolved risks or real defects; collect the changes that need the Operator in one combined PR'. The order of 2026-12-14 recorded in `enterprise_campaign/OPERATOR_DECISIONS_2026-12-14.md` supplies OPD-03 (limitations with owner and reopening condition), OPD-04 (owner ARCH-FREEZE, a closing criterion per gap) and OPD-05 (the 25 proposed HIGH ratings confirmed).

Every edit names the decision that covers it (`covers` in `EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl`). A row with no covering decision, or whose check failed, is not edited and is listed in section 3.

## 2. Edits (218 rows; counts per group, a row may be in two)

### EXCEPTION_ACCEPTED (Q1, Q2, Q6, card C3): 11

- `EDER-D-0016`: development branch only (main stays strict); severity and impact unchanged; accepted on the same terms as EDER-D-0171 (OD-ENT-02, ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30; AFS-W2-10 AF-SPEC-C3 sets no required check on development)
- `EDER-D-0062`: FRZ-PRD-01 (live production qualification) cannot be PASS at ARCH-FREEZE; basis: the row's own closure text declares scope, impact and the reopen trigger; DP-41 (decision session 4, accepted by the Operator) keeps the PROD-Q live slice explicitly OPEN; later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item); the acceptance only covers the interval until then
- `EDER-D-0063`: FRZ-PRD-02 (live provider qualification) cannot be PASS at ARCH-FREEZE; basis: the row's closure text declares scope, impact and trigger; DP-41 keeps the PROD-Q live slice OPEN; later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item)
- `EDER-D-0064`: FRZ-REG-08 (live Population B slice) cannot be PASS architecture-scoped; it is not on the checklist L66 Path B list; basis: the row's closure text declares scope, impact and trigger; DP-34 (L66 is the only Path B authority) and DP-41; later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item)
- `EDER-D-0065`: the five EVOL-X delegated plain-form signature lines P3, PRE-P3, B6-ACCEPT, OD-EVOL-12 and OD-EVOLX-08 are declared 'process_enforced only': no independence claim and no Operator signature is claimed for them (as decided for EDER-F-0067 in EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md, Q3)
- `EDER-D-0104`: v1 limitation: no multi-definition ASGI compose (REQ-MCP-S-03); the claim text was corrected in P11
- `EDER-D-0109`: v1 limitation: no concurrent session cap (REQ-MCP-O-02); the claim text was corrected in P11
- `EDER-D-0535` (origin id G4-0395, entry id A2-LIM-0396): 40 of the 48 TRACE-X descendants were never individually reviewed; a defect in them would stay unseen; basis: row title states 8 sampled of 48; closure text allows acceptance naming the 40 or reviewing them; later task: none found in the row, the table note or the specification; reviewing the 40 would be new work
- `EDER-D-0562` (origin id G4-0446, entry id A2-LIM-0447): the EBH-6 certification holds only at f27bfaf2 and says nothing about later product state; basis: row title states the point-in-time binding; closure text asks the acceptance to say so; later task: none found in the row, the table note or the specification
- `EDER-F-0196` (origin id EQOA-A7-017): the seven HIST answers DR-1 (OD-HIST04-A), DR-2 (OD-HIST04-B), DR-3 (OD-HIST04-C), DR-4 (OD-HIST01-B), DR-6 (OD-HIST03-B), DR-8 (OD-HIST02-A) and DR-9 (OD-HIST03-A) of historical_certification_campaign/HISTORICAL_CERTIFICATION_CAMPAIGN_ADDENDUM_2026-11-08.md are declared 'process_enforced only': delegated session answers, no independence claim, not Operator-signed
- `EDER-F-0204` (origin id EQOA-A7-025): the delegated decision records SIGN-1, SIGN-2 and SIGN-5 of CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md rest on the delegation record .tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md, which is gitignored and was not found; they are declared 'process_enforced only' with no independence claim (option B, as no publishable evidence exists)

### EXCEPTION_ACCEPTED limitations (OPD-03): 5

- `EDER-F-0019` (origin id EQOA-A1-011): known limitation (lost evidence); owner ARCH-FREEZE; severity MEDIUM and impact BLOCKS unchanged; the closure_condition stays the way out. The acceptance covers the lost evidence only: it satisfies no FRZ row, does not replace the independent audit (needs_independent_audit stays yes) and does not turn missing evidence into a PASS
- `EDER-F-0020` (origin id EQOA-A1-012): known limitation (lost evidence); owner COMPAT-X; severity LOW and impact CONDITIONS unchanged; the closure_condition stays the way out
- `EDER-F-0073`: known limitation (lost evidence); owner HARNESS; severity LOW and impact NONE unchanged; the closure_condition stays the way out
- `EDER-F-0075`: known limitation (lost evidence); owner HARNESS; severity MEDIUM and impact NONE unchanged; the closure_condition stays the way out
- `EDER-F-0097`: known limitation (lost evidence); owner HARNESS; severity MEDIUM and impact BLOCKS unchanged; the closure_condition stays the way out. The acceptance covers the lost evidence only: it satisfies no FRZ row, does not replace the independent audit (needs_independent_audit stays yes) and does not turn missing evidence into a PASS

### SUPERSEDED (card C1): 41

- `EDER-D-0024`: survivor EDER-D-0023
- `EDER-D-0025`: survivor EDER-D-0023
- `EDER-D-0026`: survivor EDER-D-0023
- `EDER-D-0032`: survivor EDER-D-0031
- `EDER-D-0033`: survivor EDER-D-0031
- `EDER-D-0034`: survivor EDER-D-0031
- `EDER-D-0263`: survivor EDER-D-0266
- `EDER-D-0292`: survivor EDER-D-0268
- `EDER-D-0295`: survivor EDER-D-0268
- `EDER-D-0300`: survivor EDER-D-0270
- `EDER-D-0301`: survivor EDER-D-0270
- `EDER-D-0302`: survivor EDER-D-0270
- `EDER-D-0304`: survivor EDER-D-0309
- `EDER-D-0320`: survivor EDER-D-0270
- `EDER-D-0321`: survivor EDER-D-0270
- `EDER-D-0323`: survivor EDER-D-0270
- `EDER-D-0329`: survivor EDER-D-0270
- `EDER-D-0330`: survivor EDER-D-0339
- `EDER-D-0331`: survivor EDER-D-0344
- `EDER-D-0336`: survivor EDER-D-0340
- `EDER-D-0337`: survivor EDER-D-0341
- `EDER-D-0345`: survivor EDER-D-0340
- `EDER-D-0347`: survivor EDER-D-0339
- `EDER-D-0351`: survivor EDER-D-0339
- `EDER-D-0352`: survivor EDER-D-0340
- `EDER-D-0353`: survivor EDER-D-0341
- `EDER-D-0360`: survivor EDER-D-0270
- `EDER-D-0369`: survivor EDER-D-0344
- `EDER-D-0370`: survivor EDER-D-0340
- `EDER-D-0379`: survivor EDER-D-0270
- `EDER-D-0386`: survivor EDER-D-0270
- `EDER-D-0388`: survivor EDER-D-0270
- `EDER-D-0391`: survivor EDER-D-0270
- `EDER-D-0404`: survivor EDER-D-0397
- `EDER-D-0406`: survivor EDER-D-0397
- `EDER-D-0461`: survivor EDER-D-0269
- `EDER-D-0464`: survivor EDER-D-0270
- `EDER-D-0465`: survivor EDER-D-0270
- `EDER-D-0472`: survivor EDER-D-0249
- `EDER-D-0516`: survivor EDER-D-0180
- `EDER-D-0519`: survivor EDER-D-0215

### WITHDRAWN (card C2): 45

- `EDER-D-0197`: holder none required
- `EDER-D-0198`: holder none required
- `EDER-D-0200`: holder none required
- `EDER-D-0243`: holder none required
- `EDER-D-0245`: holder none required
- `EDER-D-0247`: holder EDER-D-0246
- `EDER-D-0251`: holder none required
- `EDER-D-0258`: holder none required
- `EDER-D-0272`: holder EDER-D-0268, EDER-D-0269, EDER-D-0270
- `EDER-D-0276`: holder none required
- `EDER-D-0283`: holder none required
- `EDER-D-0299`: holder none required
- `EDER-D-0305`: holder none required
- `EDER-D-0306`: holder none required
- `EDER-D-0307`: holder EDER-D-0309
- `EDER-D-0308`: holder EDER-D-0309
- `EDER-D-0312`: holder none required
- `EDER-D-0313`: holder EDER-D-0309
- `EDER-D-0315`: holder none required
- `EDER-D-0316`: holder none required
- `EDER-D-0317`: holder none required
- `EDER-D-0324`: holder EDER-D-0327
- `EDER-D-0348`: holder none required
- `EDER-D-0357`: holder none required
- `EDER-D-0373`: holder none required
- `EDER-D-0377`: holder none required
- `EDER-D-0381`: holder none required
- `EDER-D-0382`: holder none required
- `EDER-D-0392`: holder none required
- `EDER-D-0400`: holder none required
- `EDER-D-0415`: holder none required
- `EDER-D-0416`: holder EDER-D-0202, EDER-D-0203
- `EDER-D-0417`: holder EDER-D-0202, EDER-D-0203
- `EDER-D-0420`: holder none required
- `EDER-D-0424`: holder EDER-D-0423
- `EDER-D-0425`: holder none required
- `EDER-D-0434`: holder none required
- `EDER-D-0437`: holder none required
- `EDER-D-0438`: holder none required
- `EDER-D-0462`: holder none required
- `EDER-D-0471`: holder none required
- `EDER-D-0547`: holder none required
- `EDER-D-0586`: holder EDER-D-0585
- `EDER-D-0590`: holder EDER-D-0229
- `EDER-D-0596`: holder none required

### severity HIGH (OPD-05): 25

- `EDER-D-0046`: OPD-05
- `EDER-D-0047`: OPD-05
- `EDER-D-0048`: OPD-05
- `EDER-D-0049`: OPD-05
- `EDER-D-0051`: OPD-05
- `EDER-D-0057`: OPD-05
- `EDER-D-0059`: OPD-05
- `EDER-D-0182`: OPD-05
- `EDER-D-0185`: OPD-05
- `EDER-D-0190`: OPD-05
- `EDER-D-0191`: OPD-05
- `EDER-D-0192`: OPD-05
- `EDER-D-0274`: OPD-05
- `EDER-D-0275`: OPD-05
- `EDER-D-0278`: OPD-05
- `EDER-D-0282`: OPD-05
- `EDER-D-0287`: OPD-05
- `EDER-D-0289`: OPD-05
- `EDER-D-0296`: OPD-05
- `EDER-D-0325`: OPD-05
- `EDER-D-0364`: OPD-05
- `EDER-D-0366`: OPD-05
- `EDER-D-0371`: OPD-05
- `EDER-D-0395`: OPD-05
- `EDER-D-0447`: OPD-05

### owner ARCH-FREEZE (OPD-04): 6

- `EDER-F-0120`: owner DOMAIN:PLATFORM-FOUNDATION -> ARCH-FREEZE (previous owner kept as co-owner)
- `EDER-F-0143`: owner HARNESS -> ARCH-FREEZE (previous owner kept as co-owner)
- `EDER-F-0187`: owner EBH-7 -> ARCH-FREEZE (previous owner kept as co-owner)
- `EDER-F-0189`: owner EBH-7 -> ARCH-FREEZE (previous owner kept as co-owner)
- `EDER-F-0193`: owner PDC-X -> ARCH-FREEZE (previous owner kept as co-owner)
- `EDER-F-0194`: owner OPERATOR -> ARCH-FREEZE (previous owner kept as co-owner)

### owner ARCH-FREEZE for the owner task AFS-W2-03 (card C7): 2

- `EDER-D-0040`: owner OPERATOR -> ARCH-FREEZE (owner task AFS-W2-03 named in owner_raw; OPERATOR kept as co-owner)
- `EDER-D-0419`: owner OPERATOR -> ARCH-FREEZE (owner task AFS-W2-03 named in owner_raw; OPERATOR kept as co-owner)

### closure condition text (card C5): 83

- `EDER-D-0077`: closure text
- `EDER-D-0081`: closure text
- `EDER-D-0174`: closure text
- `EDER-D-0180`: closure text
- `EDER-D-0184`: closure text
- `EDER-D-0188`: closure text
- `EDER-D-0189`: closure text
- `EDER-D-0206`: closure text
- `EDER-D-0210`: closure text
- `EDER-D-0216`: closure text
- `EDER-D-0217`: closure text
- `EDER-D-0222`: closure text
- `EDER-D-0233`: closure text
- `EDER-D-0234`: closure text
- `EDER-D-0236`: closure text
- `EDER-D-0237`: closure text
- `EDER-D-0240`: closure text
- `EDER-D-0248`: closure text
- `EDER-D-0257`: closure text
- `EDER-D-0259`: closure text
- `EDER-D-0280`: closure text
- `EDER-D-0322`: closure text
- `EDER-D-0376`: closure text
- `EDER-D-0390`: closure text
- `EDER-D-0402`: closure text
- `EDER-D-0403`: closure text
- `EDER-D-0408`: closure text
- `EDER-D-0413`: closure text
- `EDER-D-0435`: closure text
- `EDER-D-0446`: closure text
- `EDER-D-0459`: closure text
- `EDER-D-0463`: closure text
- `EDER-D-0466`: closure text
- `EDER-D-0467`: closure text
- `EDER-D-0468`: closure text
- `EDER-D-0509`: closure text
- `EDER-D-0514`: closure text
- `EDER-D-0515`: closure text
- `EDER-D-0517`: closure text
- `EDER-D-0521`: closure text
- `EDER-D-0523`: closure text
- `EDER-D-0524`: closure text
- `EDER-D-0528`: closure text
- `EDER-D-0532`: closure text
- `EDER-D-0551`: closure text
- `EDER-D-0597`: closure text
- `EDER-D-0598`: closure text
- `EDER-D-0599`: closure text
- `EDER-D-0600`: closure text
- `EDER-D-0601`: closure text
- `EDER-D-0602`: closure text
- `EDER-D-0603`: closure text
- `EDER-D-0604`: closure text
- `EDER-D-0605`: closure text
- `EDER-D-0606`: closure text
- `EDER-D-0607`: closure text
- `EDER-D-0608`: closure text
- `EDER-D-0609`: closure text
- `EDER-D-0610`: closure text
- `EDER-D-0611`: closure text
- `EDER-D-0612`: closure text
- `EDER-D-0613`: closure text
- `EDER-D-0614`: closure text
- `EDER-D-0615`: closure text
- `EDER-D-0616`: closure text
- `EDER-D-0617`: closure text
- `EDER-D-0618`: closure text
- `EDER-D-0619`: closure text
- `EDER-D-0620`: closure text
- `EDER-D-0621`: closure text
- `EDER-D-0622`: closure text
- `EDER-D-0623`: closure text
- `EDER-D-0624`: closure text
- `EDER-D-0625`: closure text
- `EDER-D-0626`: closure text
- `EDER-D-0627`: closure text
- `EDER-D-0628`: closure text
- `EDER-D-0629`: closure text
- `EDER-D-0630`: closure text
- `EDER-D-0631`: closure text
- `EDER-F-0037`: closure text
- `EDER-F-0051`: closure text
- `EDER-F-0061`: closure text

### Rows with impact BLOCKS and audit need yes (OPD-03)

These rows are listed apart for the Operator: `EDER-F-0019`, `EDER-F-0097`. The acceptance covers the lost evidence only. It satisfies no FRZ row, does not replace the independent audit and does not turn missing evidence into a PASS.

## 3. Left out (not edited)

- `EDER-D-0018`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0182`: C2: the row carries a HIGH rating (OPD-05); the reader did not account for it; not withdrawn
- `EDER-D-0195`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0241`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0261`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0267`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0277`: C1: survivor check failed: EDER-D-0273 carries less severity, impact or audit need than the row
- `EDER-D-0278`: C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded
- `EDER-D-0284`: C1: survivor check failed: EDER-D-0281 carries less severity, impact or audit need than the row
- `EDER-D-0288`: C1: survivor check failed: EDER-D-0286 carries less severity, impact or audit need than the row
- `EDER-D-0289`: C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded
- `EDER-D-0291`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0297`: C1: refused by the P31 reader (stays open)
- `EDER-D-0333`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0335`: C2: holder EDER-D-0337 is terminal in this PR
- `EDER-D-0338`: C2: holder EDER-D-0337 is terminal in this PR
- `EDER-D-0342`: C1: refused by the P31 reader (stays open)
- `EDER-D-0346`: C1: refused by the P31 reader (stays open)
- `EDER-D-0349`: C1: refused by the P31 reader (stays open)
- `EDER-D-0355`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0356`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0363`: C1: refused by the P31 reader (stays open)
- `EDER-D-0365`: C1: refused by the P31 reader (stays open)
- `EDER-D-0366`: C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded
- `EDER-D-0367`: C1: refused by the P31 reader (stays open)
- `EDER-D-0394`: C1: refused by the P31 reader (stays open)
- `EDER-D-0396`: C1: refused by the P31 reader (stays open)
- `EDER-D-0414`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0426`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0433`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0456`: C1: refused by the P31 reader (stays open)
- `EDER-D-0458`: C1: refused by the P31 reader (stays open)
- `EDER-D-0469`: C1: refused by the P31 reader (stays open)
- `EDER-D-0511`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0543`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0580`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0581`: C2: not confirmed by the P31 reader (stays open)
- `EDER-D-0585`: C2: refused by the P31 reader on substance (stays open)
- `EDER-D-0589`: C2: refused by the P31 reader on substance (stays open)
- `EDER-F-0015`: C3: not accepted by the Operator's recommendation (docs rows are added instead)
- `EDER-F-0059`: OPD-03: OPD-03 names A2-030, but the OPD record (section 3, covered rows) says only the parts b and d of A2-030 are covered; a row-level acceptance would exceed the decision
- `EDER-F-0197`: OPD-04: owner is already ARCH-FREEZE (nothing to edit)
- `EDER-F-0202`: OPD-04: owner is already ARCH-FREEZE (nothing to edit)

## 4. Conditions that stay

- A withdrawal is valid only while the row that holds the gap stays open (named in the row's closure_evidence and in `holders`). `tests/unit/qualification/test_eder_p30_operator_register.py` checks it.
- D-0516 supersession settles before survivor D-0180 closes; D-0302 is read as the R7-Q rollup; the D-0472 citation RM:2042 of the proposal is not used.
- A superseded row's debt stays on the survivor; the survivor is added to `linked_reg_ids`.
- The withdrawal quotes were checked against the cited file at the cited commit by the builder (markdown emphasis ignored).
- `reviewed_by` on a withdrawal or supersession names the P31 reader session: a read-only agent that did not write the proposal. It is not a human audit.
- The register state was built on development f04eadebed93cdc400bc046f28978155849c374a.
