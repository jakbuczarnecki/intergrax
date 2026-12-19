# EDER pre-G2 Operator decisions Q1-Q4 (AFS-W2-03-P26)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md, AFS-W2-03.
Source of the questions: `EDER_PRE_G2_CODE_CHECK_AFS_W2_03_P25.md` (PR 1988), section "Operator questions" and the five OPERATOR-DECISION rows.

## Nature and scope of this record

- This is a chat decision recorded by the orchestrating session. It is not a handwritten signature and not an Operator-tier register entry.
- It covers only these five rows: EDER-D-0005, EDER-D-0364, EDER-D-0371, EDER-F-0067, EDER-F-0116. It covers none of the other EDER groups and none of the other 21 rows of the P25 check.
- Nothing is changed in the EDER register, the Operator decision register, specifications or governance files. The register states named below are only described. `EXCEPTION_ACCEPTED`, `ACCEPTED_*` and `DEFERRED_*` are Operator tier (EDER_DECISION_RECORD_AFS_W2_03_P5.md, line 13); an agent session cannot set them.
- Register lifecycle vocabulary in force (P5 record): INGESTED, TRIAGED, VERIFYING (not allowed by the register test), CLOSED, plus the Operator-tier states above.

## The quote

Date 2026-12-14, Operator in chat:

> "Zatwierdzam punkty 1-4 zgodnie z rekomendacja, kontynuuj autonomicznie"

English: "I approve points 1-4 as recommended, continue autonomously."

The four points and recommendations were presented to the Operator in the wording recorded below under "Decision". The Operator approved them as recommended.

## Q1: EDER-D-0005 (FRZ-DEBT-03, "temporary compatibility seam = 0")

- Decision: do not require removal of the 169 inventoried shims. Specification W3-15 stands as written: inventory and block new ones.
- Source recommendation: P25 states no proposal for Q1; it only asks whether removal is required before G2 or whether the inventoried public compat facades are classified as not "temporary", and notes that W3-15 says only "inventoried and new ones blocked". The chat recommendation (no removal) therefore resolves the open question; it is not in conflict with P25, but P25 did not carry it as a proposal. Flagged for transparency.
- Evidence: `check_compatibility_seam_inventory.py` lists 169 seams, all owner T-IGX-051-H; gate `test_rw_debt03_compatibility_seam_inventory.py` passed (P25 row D-0005).
- Exact limits, NOT accepted: the 169 shims are not declared removed, not declared "not temporary", and FRZ-DEBT-03 is not declared met at "= 0". No new shims are permitted; the block-new gate stays mandatory. No claim is made about final acceptance (AFS-W7-10).
- Register state that would follow: a scoped acceptance, i.e. `EXCEPTION_ACCEPTED` (or an `ACCEPTED_*` value) with an acceptance record naming this limit. Setting it is Operator tier only. Until then the row stays TRIAGED (route R5, owner AFS-W3-15; AFS-W7-10).
- Outstanding: the Operator-tier PR with the acceptance record; W3-15 delivery of inventory and block-new; AFS-W7-10 final acceptance.

## Q2: EDER-D-0364 and EDER-D-0371 (contractor CREATE path, Decision 03)

- Decision: keep the contractor CREATE path scoped, with an explicit statement "live qualification NOT QUALIFIED". No code before G2 for the independent anchor backend.
- Source recommendation: P25 Q2 proposal: "keep scoped". Same as the chat wording; no difference.
- Evidence: `compose_history_continuity_authority` (`_shared/history_continuity_composition.py`) has no production caller (D-0364). `GovernedProviderInvocationDispatchGate` (governed_contractor host, `provider_invocation_lifecycle.py:146-197`) has no history-continuity predicate; shipped path `production_external_work_composition.py:196` (D-0371). PROD-Q is closed by the Operator as scoped; Decision 03 is "NOT IMPLEMENTED" (P25).
- Exact limits, NOT accepted: no claim that the CREATE path is qualified, live-qualified or history-continuity-guarded. No choice of anchor backend or trust domain is made. Decision 03 stays NOT IMPLEMENTED. The scoped label must stay visible wherever the path is described.
- Register state that would follow: `EXCEPTION_ACCEPTED` (scoped) for both rows with an acceptance record containing the NOT QUALIFIED statement. Operator tier only. Currently D-0364 is INGESTED, no owner; D-0371 is not changed here.
- Outstanding: the Operator-tier acceptance PR; the NOT QUALIFIED statement placed in the relevant record; a later Decision 03 ruling (backend and trust domain) if the path is ever to be qualified.

## Q3: EDER-F-0067 (IIAC role separation)

- Decision: accept `process_enforced` independence as an explicit limitation. No mechanical enforcement (T-ENF-5) is required before G2.
- Source recommendation: P25 Q3 proposal: "accept the label" (as a permanent scoped label). The chat wording says "explicit limitation" without the word "permanent". Difference flagged: this record does not state permanence; the acceptance covers the current campaign and any later change of that scope is a new Operator decision.
- Evidence: `verify_iiac_role_separation.py` proves recorded-id consistency, not authorship; independence is process_enforced (P25). Register closure_condition allows an Operator-accepted scoped label (settlement table row F-0067).
- Exact limits, NOT accepted: independence is not claimed to be mechanically proven, and authorship is not verified by script. No claim that the T-ENF-5 / IIAC-GOV-2 scripts work is done.
- Register state that would follow: `EXCEPTION_ACCEPTED` (scoped label) with an acceptance record. Operator tier only. Currently TRIAGED, no owner.
- Outstanding: the Operator-tier acceptance PR; the limitation wording in any record that relies on IIAC independence.

## Q4: EDER-F-0116 (ECS-S5-19-C01, dynamic engine loader)

- Decision: guard `intergrax/runtime/execution/context_engine_resolver.py:29` by code plus a negative test, before stabilization point S. Implemented separately as AFS-W3-22-P61.
- Source recommendation: P25 Q4 offered option 1 (guard the loader, product change "before G2", about one source file and one test) or option 2 (owner risk record), with no proposal. The chat decision picks option 1 and sets the deadline as "before stabilization point S", whereas P25 says "before G2". Difference flagged and not resolved here: this record quotes both and does not decide whether point S precedes, equals or follows G2. The sequencing belongs to the owner of AFS-W3-22-P61 and the specification.
- Evidence: `engine_ref` (`sub_profiles.py:145`, `host_profile_slices.py:76`) is used when `engine_preset == "custom"` (`application_environment_context_composition.py:63-64`) and passed to `importlib.import_module` unguarded (`context_engine_resolver.py:29`). No shipped profile sets it. No negative test exists (COR_DRV_CLS_RECORD.md:66). Whether untrusted input can set `engine_ref` is NOT DETERMINED (P25).
- Exact limits, NOT accepted: option 2 (risk record) is not chosen. The unguarded loader is not accepted as a residual. The trust boundary question stays open. Nothing in this document is the guard; it is a decision record only.
- Register state that would follow: stays TRIAGED (group G-SECLOAD) until the code and test land and an independent read confirms them; CLOSED then follows the register's closure rules (agent closure with evidence is allowed by the guard only when the reader is not the author). No `EXCEPTION_ACCEPTED` is involved.
- Outstanding: AFS-W3-22-P61 (code and negative test); independent read; clarification of the "before S" vs "before G2" timing.

## Summary

| Q | Rows | Decision | Follow-on state (description only) | Who sets it |
|---|---|---|---|---|
| 1 | D-0005 | no removal of 169 shims | EXCEPTION_ACCEPTED, scoped | Operator tier |
| 2 | D-0364, D-0371 | stay scoped, NOT QUALIFIED | EXCEPTION_ACCEPTED, scoped | Operator tier |
| 3 | F-0067 | accept process_enforced limitation | EXCEPTION_ACCEPTED, scoped label | Operator tier |
| 4 | F-0116 | guard by code plus negative test (AFS-W3-22-P61) | TRIAGED until code lands; then CLOSED by non-author read | Agent with evidence, non-author reader |
