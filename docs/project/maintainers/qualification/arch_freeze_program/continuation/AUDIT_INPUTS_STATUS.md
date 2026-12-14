# Audit inputs status (AFS-PREP-H)

**Status: PREPARED.** No acceptance, audit verdict, signature or PASS is claimed. Measured at `development` `e0520bc7dd421e4dfa442d50dfbfc774dd099374` (2026-12-14); ladder rungs G2, R, FCS, M3 are NOT SET. Specification: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) ("AFS spec"). Inputs: [`W5_W6_READINESS.md`](W5_W6_READINESS.md), `W4_W4E_READINESS.md` (branch `af-prep-e1`, PR 1972, read with `git show`).

## 1. Enterprise Campaign inputs to the W4-01 audit

**Are they preconditions?** No. The AFS spec wins and names none of them.
- AFS spec, `#### AFS-W4-01` (line 761): `Depends: AFS-G2-02; AFS-W2-02 (D08), AFS-W2-06` (line 767); Q2 distinctness only (line 766). `AFS-G2-01` (line 731) and `AFS-G2-02` (line 743) list no `ECS-*` task; `grep ECS-S ARCH_FREEZE_DELIVERY_SPECIFICATION.md` has 0 hits. The only Campaign coupling is "Enterprise Campaign product work" landing before G2 (lines 33, 94, 609-610, AFS-W3-23), which concerns product changes, not these four records.
- `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` names them only as a soft input: line 79 ("PT-Q02 (needs only G2; consumes EC inputs from S3 and S5)"), line 1395 (A.8, row "Â§10 PT-Q02 inputs (EC-09, EC-14, EC-16, A4-003/A4-004)" = ECS-S3-09, ECS-S3-15, ECS-S5-32, ECS-S5-33), line 173 (external inputs are "consumed, not scheduled"). Line 648: "EC PRODUCT COMPLETE never waits on a freeze audit". `W4_W4E_READINESS.md` calls them "required inputs" from that section 10; that wording is stronger than the AFS spec and is corrected here: **they gate nothing in W4-01 or G2; they are useful audit evidence only.** Gating inputs of W4-01 are G2-02 (not set), W2-02 D08 and W2-06 (see the W2 records).

**State of each (tracked records on `development`; read only, no Campaign file changed).**

| Task | Record (path under `qualification/enterprise_campaign/`) | Last commit | Status words quoted | Missing |
|---|---|---|---|---|
| ECS-S3-09 | `ECS-S3-09/W4_ACCOUNTING_RECORD.md`; verdicts `INDEPENDENT_VERDICT_5..8.md`, `V_AUD_*` | `2172be0a0` (2026-12-12, PR 1723) | "The item acceptance is NOT met while the open items below remain."; "The literal acceptance clause is NOT MET"; 36 exact blockers; verdicts `CONFIRMED` 139, `CONFIRMED_SCOPED` 35 | the exact blockers' inputs (e.g. D-2, H11 re-affirmation) and a closing verdict; 12 rows listed for S5 tasks |
| ECS-S3-15 | `ECS-S3-15/EVIDENCE.md`; `V_AUD_INDEPENDENT_VERIFICATION_4.md` | `377135e9c` (2026-12-12, PR 1712; delta `939d1c273`) | "Verdict: PASS (four LOW findings, none blocking)" at `f55c0bc86`; 143 TRIAGED / 924 INGESTED / 6 CLOSED; verdicts 1, 2 were FAIL | nothing for the item as recorded; PASS is bound to `f55c0bc86` (re-check if the register changed later) |
| ECS-S5-32 | `ECS-S5-32/CAMPAIGN_C_DOSSIER.md`, `INDEPENDENT_VERIFICATION.md` | `6e6779371` (2026-12-13, PR 1867) | "Overall verdict: NOT ACCEPTED (as closure of Campaign C); the dossier itself is ACCURATE and REPRODUCIBLE"; "2/2 findings dispositioned" NOT MET; "replay gate green" NOT MET (5 failed of 114 at `3b6cfd043`) | dispositions of both findings (exact blockers), a green replay, owner tasks (all planned) |
| ECS-S5-33 | `ECS-S5-33/GATE_RUN_RECORD.md` | `c78e69d7b` (2026-12-10, PR 1468) | "Gate PASS on the stated revision" (`a29a917f6`), exit 0 on 3 commands | a rerun at G2 (the record is scoped to its revision); no independent review recorded |

## 2. Independent auditor and reviewer allocation (AFS spec)

Rules: Q2 (line 72): the four audit results PT-Q02 (W4-01), ECAP-2C (W7-03), PT-VBN (W7-04), W8-INDEP-CONFIRM (W8-03) are pairwise distinct sessions; the certifier is distinct from the activation delegate. C-AUD (line 126): verdict bound to an exact SHA, recorded in the audit register. V-AUD (line 137): signed report with SHA, scope, per-item verdict and independence statement. MEP-AF2 v2.1 section L asks only for "at least two" auditor sessions; the AFS spec (four) is stricter and wins. MEP line 554: an audit sub-session starts only on the Operator's confirmation. "Producer" below means the sessions that wrote or ran the audited change. No spec text requires a human auditor; human-only items are repository settings (W2-10, owner action in W4E-03) and reserved decisions (OD-AF-12, M3 confirmation W6-12).

| Task | May not be the auditor | Must be distinct from | Session id recorded in | Human | Session |
|---|---|---|---|---|---|
| W4-01 PT-Q02 | producers of `a73d15ab3..G2` (implementers, orchestrator) | W7-03, W7-04, W8-03 auditors (line 766) | audit report header (independence statement); orchestrator keeps the used-id list (E1) | no | to be assigned |
| W4-02 RB-2 | implementer or validator author (certifier); the certifier (delegate) | certifier != activation delegate (Q2, `C-DEC; C-AUD`) | IIAC-GOV-1 manifest `implementation_session_id`, `auditor_session_id`, `certifier_session_id`; gate ACT-N10/N17 | OD-AF-12 and RB-2 roles reserved to the Operator | to be assigned |
| W4E-04 ENFA | implementers of W2-10/11, W4E-01/03 | no named pair; Q2 | audit report header (V-AUD) | no (settings change is owner-only, not part of the audit) | to be assigned |
| W5-05 PT-AUD-DOC | implementers of W5-03, W5-04 (the 88 hunks) | no named pair; Q2 | review report header | no | to be assigned |
| W6-02 BA | planner, implementer, executor, signer (line 998) | no named pair | audit report header | no | to be assigned |
| W6-04 Q05 | implementers of W5-01/02; the replay executor ("counter 0, independent") | no named pair | verdict record (V-AUD) | no | to be assigned |
| W6-05 Q06 | producers of STATE-X, TRACE-X changes | no named pair; Q2 | verdict record | no | to be assigned |
| W6-06 Q07 | producers of TENANT-X, PROD-Q, MCP changes | no named pair; Q2 | verdict record | no | to be assigned |
| W6-08 | producers of the HIST-85 worker dispositions and ENT-AUDIT runs (independent re-judging) | no named pair | sample verdict and run record | no | to be assigned |
| W6-11 B6 | the M3 pinner and executor of the EBH-7 replay (independent B6) | no named pair | B6 verdict and M3 pin record | no for B6; W6-12 M3 confirmation: deciding authority | to be assigned |
| W7-03 ECAP-2C | producers; the PT-Q02 auditor "without exception" (MEP L) | W4-01 (line 1134); and the other two by Q2 | ECAP verdict report header | no | to be assigned |
| W7-04 PT-VBN | producers of VBN and the SQLite annex | W4-01, W7-03, W8-03 by Q2 | 7 per-artefact verdicts, each with SHA = M3 | no | to be assigned |
| W8-03 | producers; the three other auditors | W4-01, W7-03, W7-04 (line 1265) | verdict report header | no | to be assigned |

No machine check compares the four audit reports with each other (E1); the orchestrator keeps the id list.

## 3. PT-Q02 finding R7: `test_evol_x_real_repo_fresh_clone.py` (one run, measured)

- Command (bounded, background): `igx_bounded.py run --name prep-h-fresh-clone-b --limit 2400 -- python -m pytest -q tests/unit/governance/test_evol_x_real_repo_fresh_clone.py --basetemp D:/t/h1 -rA --no-header` at `e0520bc7d`, free RAM 5.8 GB at start. Two earlier launches are not results: `prep-h-fresh-clone` exited 4 (my added `-p no:cacheprovider` is rejected by this repo's pytest config: `Unknown config option: cache_dir`, 0 tests ran), so the name was reused with suffix `-b`.
- **Result: exit 124 (timeout at 2400 s, ended 11:51 UTC). The run is incomplete.** The log holds 7 progress dots, no `F` and no `E`; pytest never printed its summary, so no node ids were reported and there are no passed/failed/error counts. 15 nodes are collected (`--collect-only`, 15 tests); 8 were not reached. Each node runs fresh clones and took about 5.7 min on average, so 15 nodes need roughly 85 min: the path-length problem of R7 is gone (the tests run), the time is the problem.
- Node ids of the 7 dots are inferred, not reported: in file order they are `..activation_verifies_in_a_fresh_autocrlf_true/false/input_clone`, `test_w4_f01_handoff_bytes_are_crlf_in_every_checkout_mode`, `test_w4_f01_a_tampered_handoff_still_fails_act_n08_in_every_checkout_mode`, `test_real_preflight_in_a_fresh_autocrlf_true_clone_reports_only_certifier_blockers`, `..false_clone_matches_the_crlf_clone`.
- KR-08 `nodes` in `known_red_register.v1.json` (15): 13 in this file (3 activation, 4 preflight, 2 da01, 4 da02 params), plus `test_iiac_activation_gate.py::test_canonical_policy_is_in_force_and_verifies` and `test_iiac_negative_guards.py::test_n12_policy_is_in_force_only_with_valid_activation_evidence` (other files, not run here). The 2 `test_w4_f01_*` nodes of this file are not in KR-08.
- **Reds not in KR-08: none observed** (no red among the 7 completed nodes; 8 unmeasured, so absence is not shown for them). Exact comparison with KR-08 is **not possible**: it needs a complete run. The 5 inferred activation/preflight nodes that passed are KR-08 nodes (expected red only on a product-path change after the audited SHA); that is consistent with the register note, not a confirmation.
- Not closed: R7 stays open. Next step (not done, one run only): rerun with `--limit 7200`, `-v` and `--junitxml`, with an owner who accepts about 90 min; or run the file on CI.
