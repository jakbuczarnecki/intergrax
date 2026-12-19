# DECISION - OD-AF-28 (W7-05..20) Operator rulings R1..R20 and variant A

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05..20 (rulings pack; source plans AFS-W7-06, -07, -08, -09, -11, -12) |
| **Basis** | Operator chat reply on 2026-12-19, verbatim (Polish): "Zatwierdzam R1–R20 i A". Authority: Operator. Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05..20 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator approved R1..R20 in their recommended options and variant A, 2026-12-19). R21 is pending, not ruled.

## Statement

The Operator approved rulings R1..R20 of the W7 rulings pack in the recommended option of each, and variant A: return to W6/W7 under invariant I-2 for the class T/C changes, followed by a new pin M3'' (re-certification FREEZE/FULL and an independent re-audit of the W7 rows). Option texts below are quoted from the closure plans of the source items.

## Rulings

### R1 - TEN-04 (W7-06 O-1): A8-017 raw storage tools
Question: are the declared artifact-lifecycle exceptions (A8-017: raw storage tools not tenant-scoped) inside or outside FRZ-TEN-04 "cross-tenant state/cache/persistence access blocked"?
Ruled: "b) Inside, tools scoped now: product change (C), new pin M3''. Consequence: stricter, costs a re-pin." Bundled with the TEN-01 C change into one M3'' re-pin.
Consequence: A8-017 is inside TEN-04; the raw storage tools are scoped in M3''. Option a) (outside, with non-reachability evidence) is not taken.

### R2 - CMP-03 (W7-07 O-1): DP-62 versus A1-011 Redis ledger
Question: is the live Redis idempotency-ledger matrix (A1-011 / EDER-F-0019) and the Docker/PostgreSQL C10/C15 limit (DP-62, kept) inside FRZ-CMP-03 "persisted schemas versioned"?
Ruled: "a) Out of scope: CMP-03 is the schema-versioning property, proved by compat_x gates; the ledger matrix belongs to idempotency/DIST-SCALE rows and DP-62 keeps those limits. Consequence: CMP-03 can PASS on E+D; A1-011 stays a recorded limitation on its own rows."
Consequence: A1-011 stays visibly open on its own rows; no criterion weakened, because ledger behaviour is not a schema-version property.

### R3 - CMP-05 (W7-07 O-2): PDC-D1-R011 UPGRADE
Question: is the ABSENT governed UPGRADE operation with compatibility check inside FRZ-CMP-05 "plugin/provider compatibility policy exists"?
Ruled: "a) Out of scope: CMP-05 asks that the policy exists (owner 1, shadow authorities 0); R011 is a missing capability already cited on FRZ-PLG-08 and FRZ-EVOL-07. Consequence: CMP-05 can PASS on E+D; R011 stays open there."
Consequence: R011 is tracked in PLG-08 / EVOL-07.

### R4 - BND-01, BND-02, OWN-01, CTR-04 (W7-08 O-1): A4-011 doc edits
Question: A4-011 asks that the layer rules have one authoritative statement; the three docs (PLATFORM_FOUNDATION.md l.102/350/367, LAYER_BOUNDARY_HARDENING.md, DEPENDENCY_OWNERSHIP.md) are outside the EBH-7 allowlist. How is it closed?
Ruled: "B. Add the exact three doc paths to _EXECUTABLE_IDENTITY_ALLOWLIST_EXACT (precedent OD-AF-17 option A, with independent DP-60-style review), then edit them. Docs are non-executable; identity of tests, scripts and product code is unchanged."
Consequence: one allowlist change (scripts/qualification/verify_ebh7_p03_immutable_evidence.py is itself allowlisted), a review record, no product pin change. Criteria unchanged.

### R5 - BND-03, DEBT-01 (W7-08 O-2): HIST-F-BND-03B and scaffold import exception
Question: what is the scope of "reverse dependencies = 0" (HIST-F-BND-03B, DP-21)?
Ruled: "A. Scope is the AGENTS.md hard boundaries (intergrax/ -> agents/ and applications/; agents/ -> applications/), enforced by test_bnd03_tier0_upward_edges_gate.py and check_agents_no_tier3_imports.py. HIST-F-BND-03B is closed as remediated (static imports only; registry filled by applications/shipped_product_manifest_catalog.py). The single recorded exception, the scaffold template import_module('echo.echo_agent') in intergrax/applications/harness/external_project/app.py, is ratified as external-project text, not a reverse dependency."
Condition (from the plan): valid only if both gates are green at the pin. Consequence: no new gate, no pin change.

### R6 - OWN-01, CTR-06 (W7-08 O-3): ownership assignments
Question: who is the single semantic owner for each multi-owner domain from A8-005, the Decision System (A4-013) and vendor replaceability (A4-046)?
Ruled: "A. Assign owners from the existing ownership_manifest.json (FINAL, 35+19 rows, 5 fixed substrates; REPLACEABLE_NOT_YET entries stay recorded) and add the missing three rows by a qualification record."
Consequence: one Operator-approved owner list, then D rows; the ownership manifest is regenerated only if its drift gate requires it.

### R7 - CTR-03 (W7-08 O-4): 140 pseudo-contract dict sites
Question: what makes "no pseudo-contract dicts" PASS?
Ruled: recommended "A for sites proven opaque by the audit and B only for the rest". A: "Classify each of the 56 modules as boundary-contract (must be typed) or opaque payload (documented, narrow exception) and ratify the census, with the number fixed by the gate." B: "Type every semantic site (C, new pin M3'')."
Consequence: a ratified opaque-exception list; every other site is typed in product code (M3''). Option C (accept the ratcheting pin as the criterion) is not taken.

### R8 - CTR-05 (W7-08 O-5): cohesion criterion
Question: which testable criterion defines "narrow and cohesive"?
Ruled: "B. Qualitative independent-auditor judgement with a recorded rubric, no automated gate", plus "A. Per-contract limits ..." as a non-blocking census (recommendation text: "B plus A as a non-blocking census").
Consequence: B closes by D only; no numeric N is introduced as a requirement.

### R9 - REL-03, SEC-01, SEC-09 (W7-09 O-1): Decision-03 / D03-A
Ruled: "(a) Architecture part = in-repo single-node, single-writer claim (consistent with OD-AF-26 R1/R2); multi-instance and live-provider behaviour is sub-row B under X-1 (OD-AF-27); strict-production hosts without an artifact store get a responsibility statement plus fail-closed gate (A1 as proposed). Criteria unchanged."
Consequence: the A parts of SEC-01 / REL-03 / SEC-09 can reach PASS by D+E; B stays OPEN under PROD-Q.

### R10 - REL, A4-034 (W7-09 O-2): three retry budgets
Ruled: "(a) Designate `contracts/retry_budget.py` the single owner; record the other two as implementations of that contract (not independent mechanisms) in owner document and register, after the independent auditor confirms by import graph. D only."
Consequence: doc only; M3' pin kept for this item. If the auditor's import check does not confirm derivation, the plan's fallback (b) needs a new ruling (not decided here).

### R11 - SEC-05 (W7-09 O-3): AW-7C PHYSQ replay authorisation
Ruled: "(b) Authorise nothing: report "not executable on this environment"; SEC-05 stays OPEN (honest, no weakening)." Recommendation form: (b) applies if no Linux substrate exists.
Consequence: the row A part of SEC-05 stays OPEN at W8 if no qualified Linux substrate exists. Option (c) (move to X-2) is rejected as weakening.

### R12 - SEC-09, REL-08..11 (W7-09 O-4): owners, A7-033 chain
Ruled: "(a) A part: ARCH-FREEZE (T-B7-PROMOTE-SEC / -REL); B part: PROD-Q (as mapped); chain consumer PRD-11 owned by the PRD family (W7-15)."
Consequence: removes OWNER_MISSING; no scope change.

### R13 - SEC-07 (W7-09 O-5): flag 6 and owner document
Ruled: "(a) Approve closing not-established items as named bounded limitations, and designate a new owner document `SECURITY_ARCHITECTURE.md` plus the existing satellite as the pair."
Consequence: SEC-07 can reach PASS by D.

### R14 - DEBT-04, DEBT-05 (W7-09 O-6): dispositions of undisposed entries
Ruled: "(a) Batch decision on a register list prepared by D (entry, complete vs exclude, reason, evidence); exclusion only where the entry is outside the frozen scope per the spec." Entries needing product code (ABSENT D7-R006..R008, D8-R010) are decided per entry.
Consequence: the "= 0" rule stays literal; only dispositions move.

### R15 - TYP-04 (W7-11 O-TYP-1): hasattr probing under OD-AF-11
Ruled: "(b) Within OD-AF-11 scope hasattr counts: the ceiling stays 3 and is ratcheted; each of the 3 sites is listed with a capability-probe justification in a ruling record; any new hasattr fails the existing ratchet. Sites outside the frozen surfaces (rag/vectorstore) are outside the freeze scope, as OD-AF-11 already says."
Consequence: D + E only; the auditor checks while enumerating that no site selects behaviour by probe result (otherwise option (a), C, new pin, needs a new ruling). Blanket exemption (c) is rejected.

### R16 - TYP-05 (W7-11 O-TYP-2): ratchet counts (Q-TYP05-02)
Ruled: "(a) Confirm the counts as the TYP-05 baseline and the recorded reduction as the TYP-05 target; record the confirmation (D)."
Consequence: baseline JSON governance/qualification/typ_ratchet_baseline.v1.json is NOT edited; its note "counts await Operator confirmation before merge" is superseded by this record.

### R17 - PRD-09 (W7-11 O-PRD-1): DR-9 decision source
Ruled: "(a) The Operator signs DR-9 as written as a register row (next free OD-AF id); the PRD architecture/live split then rests on an Operator decision."
Consequence: DR-9 (OD-HIST03-A) is re-signed by the Operator through this record and its register row; the EDER-F-0196 review trigger is discharged; no criterion changes. PRD-09 closes on the census (E+D).

### R18 - PLG-01 (W7-12 O-1): 25 *Evaluator Protocols versus PDC-D5-R005
Ruled: "A (recommended): `eval.Evaluator` is the sole D5-R005 contract. The other 24 are domain policy/decision ports owned by their domains, outside D5. Record an inventory (25 Protocols, owner domain each) as the evidence, keep the EX-D5-01 wording (groundedness not claimed)."
Consequence: D only, pin M3' kept; criterion unchanged.

### R19 - PLG-03 (W7-12 O-2): provider discovery owner
Ruled: "A (recommended): ratify as implemented. Evidence is the 6 `test_r020_*` nodes (pdc_x/d1, P4)." Owner: `intergrax/core/plugins/discovery.py`; `vendor_knowledge` and `rag/bootstrap/entry_point_load.py` are delegating consumers that keep only domain checks.
Consequence: row goes PASS after the E run and the record; no code.

### R20 - PLG-04 (W7-12 O-3): provider selection owner (A4-016, A4-020)
Ruled: "A (recommended): (i) `runtime/wiring/llm_resolver.py` is the owner; the Tier-3 module is a delegating facade, pinned by NT-WB-01/03 (existing tests). (ii) switches over integration providers are recorded as a scoped limitation owned by the Integrations owner (EBH-2F), with an inventory of the switch sites in the record, provider activation staying behind `LLMAdapterRegistry`/`require_capabilities`."
Consequence: D plus E; the switch-site inventory is prepared before the record is closed (the plan notes it was not yet enumerated).

### R21 - CFG / STA / CTL (W7-05b)
Pending, not ruled. Scope (A4-024/025/030, A4-016, W3-06 R5/R6, CFG-08 gate extension, 7 agents/ imports, PDC-D2-R005, D8-R007) is to be drafted after the M3'' scope is fixed. Nothing in this record decides it.

## Variant A (return under I-2)

Variant A is approved: work returns to W6/W7 under invariant I-2 for the class T/C changes below, followed by a new pin M3'' (re-certification FREEZE/FULL and an independent re-audit of the W7 rows). The Operator records M3'' in a later record; this record does not set it.

- T: TEN-12 delta re-pin; TYP-01/03 Q2-D2 gate; TYP-06 ratchet; REG-04 minimality gate; OWN-05 guards; (conditional) SEC-03.
- C: TEN-01 bridge assert (+A8-017 per R1); PLG-07 skill factory beyond-manifest check; CFG R8 package_wiring ollama default; (conditional) CTR-03 typed sites (R7), BND C-1..3, REL-10.

## No weakening

No acceptance criterion is weakened by any ruling. Where an option is narrower (R2, R3, R5, R8, R11, R13), the criterion text is unchanged and the open part stays visibly recorded on its own row or stays OPEN.

## Not decided here

R21; the M3'' pin value; any PASS claim, qualification status, FRZ row status, ENTRY or CLOSED; any change of code, test or gate by this record itself.
