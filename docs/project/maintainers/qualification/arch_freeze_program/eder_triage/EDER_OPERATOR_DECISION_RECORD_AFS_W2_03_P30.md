# EDER Operator decision record, 2026-12-14 (AFS-W2-03-P30)

This record keeps the Operator's answer to the EDER P28 package in a tracked place and says what was done with it. It sets no
qualification status, closes no row and signs nothing. Register edits that need the Operator (accepted, superseded,
withdrawn, owner of an Operator-owned row) are in the second PR (`af-w2-03-p30-operator-register`); this PR holds only edits
the agent tier of the merge guard allows (fill from unknown or raise, never lower).

## 1. The decision, verbatim

Polish (original, as given to the orchestrator on 2026-12-14):

> "Rozstrzygam decyzje z opublikowanego pakietu EDER P28: Q1: A. Q2: B dla D-0065 i F-0196; C dla F-0204, jeśli istnieje możliwy do opublikowania dowód, w przeciwnym razie B. Q3: zweryfikuj read-only aktualny stan wskazanego procesu. Nie deklaruj jego zakończenia bez dowodu. Q4: A. Q5: A. Q6: A. Q8: A. D-0082: preferuję istniejący kanoniczny mechanizm walidacji skryptowej. Nie implementuj drugiego mechanizmu, jeśli obecny spełnia obowiązujący kontrakt. COMPAT-X: zatwierdzam call_bound.py po niezależnym potwierdzeniu klasyfikacji TRANSLATION_ONLY. Zrealizuj rekomendowane rozstrzygnięcia kart EDER C1–C7, zachowując indywidualne warunki, obowiązkowe dowody, niezależne audyty i istniejące ograniczenia. Nie akceptuj automatycznie nierozstrzygniętych ryzyk ani rzeczywistych defektów. Wykonaj autonomicznie wszystkie dozwolone zmiany rejestru. Zmiany wymagające Operatora zgromadź w jednym zbiorczym PR. Zakończ przygotowywanie pakietów i przejdź do ich rzeczywistej realizacji. Priorytetem jest zmniejszenie liczby 68 otwartych kryteriów oraz osiągnięcie G2, a następnie pełne zakończenie ARCH-FREEZE do AFS-W8-08."

English translation:

> "I decide the items of the published EDER P28 package: Q1: A. Q2: B for D-0065 and F-0196; C for F-0204 if publishable evidence exists, otherwise B. Q3: verify read-only the current state of the named process. Do not declare it finished without evidence. Q4: A. Q5: A. Q6: A. Q8: A. D-0082: I prefer the existing canonical script-validation mechanism. Do not implement a second mechanism if the current one meets the binding contract. COMPAT-X: I approve call_bound.py after independent confirmation of the TRANSLATION_ONLY classification. Carry out the recommended resolutions of the EDER cards C1-C7, keeping the individual conditions, the mandatory evidence, the independent audits and the existing limitations. Do not automatically accept unresolved risks or real defects. Carry out autonomously all permitted register changes. Collect the changes that need the Operator in one combined PR. Finish preparing packages and move on to carrying them out. The priority is to reduce the 68 open criteria and to reach G2, then to complete ARCH-FREEZE fully through AFS-W8-08."

Recommendations the Operator saw in chat next to the cards: EDER-F-0015 is not accepted (docs rows are to be added instead); the owner task for EDER-D-0040 and EDER-D-0419 (card C7) is AFS-W2-03.

Q3 measurement (read-only, by the orchestrator, 2026-12-14T17:04:50+01:00): last boot 2026-12-11T02:29:18+01:00; no process with pid 65368; every running pytest tree was created on 2026-12-14; the entry HK-01 dates from commit `2a7aec93d`, 2026-11-08T11:59:36+01:00.

Limits that apply to every row (from the decision itself): individual conditions, mandatory evidence, independent audits and existing limitations stay; an unresolved risk or a real defect is never accepted automatically.

Question numbers are those of `EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.md`: Q1 EDER-D-0016 on the terms of EDER-D-0171; Q2 EDER-D-0065, EDER-F-0196, EDER-F-0204; Q3 EDER-D-0083; Q4 EDER-D-0163; Q5 EDER-D-0660; Q6 EDER-D-0104, EDER-D-0109; Q8 EDER-F-0005.

## 2. What this PR does to the register

`EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl` (built by `build_eder_agent_edits_p30.py` from the unconditional edits and the survivor raises of `EDER_P28_AGENT_EDITS_PROPOSED.jsonl`, applied by `apply_eder_agent_edits_p30.py`; every row is checked byte-for-byte against the row it was prepared for) fills `frz_arch_freeze_impact` from `UNKNOWN` and, only for the rows named in section 2a, `needs_independent_audit` from `tbd` (to `no` or `yes`, each with its class as `needs_independent_audit_reason`); every other `tbd` stays `tbd` with its AUDIT_NEED_UNDECIDED blocker. No value is lowered, no criterion is written, no owner is set. The triage tool (`ec_register_triage.py`) derived the state after the edits: three rows moved from INGESTED to TRIAGED (INGESTED 502 to 499, TRIAGED 337 to 340); no row moved to an Operator-tier state. Evidence lines are appended to `current_head_evidence` on D-0083, D-0082, F-0204, D-0163, D-0660 and F-0005.

### 2a. Audit-need classes (correction of the first PR A build)

The first build set `needs_independent_audit` `tbd` -> `no` on 240 rows from the P28 proposal, without a reason. `no` removes the independent G6 auditor from the closure of a row (register README, Move to CLOSED); it is therefore set only where the row's own subject decides it, and every edit carries its class in `needs_independent_audit_reason`:

- Y1 (yes): the row's subject is an independent audit or its absence, an independent acceptance or certification claim, or a READY FOR AUDIT state; closure needs the independent G6 auditor. Rows: D-0202, D-0203, D-0224, D-0257, D-0259, D-0262, D-0267, D-0277, D-0284, D-0288, D-0390, D-0400, D-0403, D-0417, D-0435, D-0455, D-0456, D-0457, D-0458, D-0514, D-0517, D-0524, D-0528, D-0532, D-0533, D-0548, D-0549, D-0551.
- Y2 (yes): proposed by the P28 package for a row whose closure needs an independent audit (raise only).
- N1 (no): the register entry of a delegation or operator-decision record identifier (D-0597 to D-0631); closing it links or names the record; no audit, acceptance, certification or qualification claim.
- N2 (no): a plan, limit, ordering or authority boundary with no such claim: D-0182, D-0251, D-0258, D-0333, D-0335, D-0338, D-0343, D-0355, D-0415, D-0416, D-0420, D-0421, D-0422, D-0424, D-0425, D-0471.
- N3 (no): a wording, citation or placeholder defect with no such claim: D-0184, D-0233, D-0434, D-0446, D-0459, D-0596.

All other rows of the first 240 (including every "does not close X" or "scope only" row that touches a qualification, certification or FRZ claim) stay `tbd`. Judging them is the owner's or the reviewer's step, and the Operator's decision keeps independent audits.

Severity is NOT edited here. `severity_source` is an enum (`AUDIT_FINDING`, `REGISTER_TOKEN`, `OWNER_RATED`, `NONE`, `register_schema.json`) and none of its values is true for a rating made by an agent; the schema also says the register never infers a severity. The 26 severity edits of the P28 proposal (fill from UNRATED or raise) are therefore deferred to the Operator PR, where the Operator (or the owner) is the rating authority: D-0047, D-0048, D-0049, D-0057, D-0059, D-0079, D-0162, D-0166, D-0178, D-0179, D-0185, D-0190, D-0191, D-0192, D-0201, D-0202, D-0203, D-0206, D-0236, D-0285, D-0296, D-0371, D-0442, D-0443, D-0459, F-0117. The 232 conditional impact edits wait for the named review that makes each condition true (they follow the supersession, not-a-debt and closure confirmations in the second PR). Rows with owner OPERATOR are not touched here. No owner was set from the specification in this PR: the only rows with a clear owner task are EDER-D-0040 and EDER-D-0419, and both are owned by OPERATOR (second PR).

EDER-D-0085: no wrong commit sha is present in the register row at this head (the P27 correction removed the old sha from the whole register; the old sha does not occur in `register.jsonl`). Nothing to correct; the row stays TRIAGED.

## 3. D-0083 (HK-01, hung process tree)

Evidence recorded on the row (not a closure): the Q3 measurement above shows a host boot on 2026-12-11, after the entry HK-01 (commit `2a7aec93d`, 2026-11-08); a process that existed before the boot cannot exist after it; pid 65368 is not listed; every running pytest tree is from 2026-12-14. The closure condition asks for a tracked, dated Operator note that the tree has been terminated and that no such process is listed. The measurement was made by the orchestrator, not by the author of this record, and the Operator's note is this decision ("Q3: verify read-only ... do not declare it finished without evidence"). The row is NOT closed here: closure needs a reader who is not the author of this evidence, and it is listed for that review.

## 4. D-0082 (Q-12, delegation validators)

The Operator prefers the existing canonical script-validation mechanism and no second mechanism. Part (1) of the Q-12 text names `scripts/enterprise_audit/iiac_baseline_promotion.py`; its delegated path is `verify_delegated_record` and `_verify_delegation` (lines 203-259, manifest check 262-295). By line:

- the delegation is read from `Delegation: <path>@<40-hex sha>`, path under the decisions prefix, sha an ancestor of HEAD (lines 211-214);
- it needs an operator signature line (a blank or template text is refused, lines 219-223) and all labelled fields (224-228);
- same delegation id (232), same decision id OD-ENT-01 (233), same policy (238), SHA-256 of the signed text equal to the record minus its two signature lines (239), same record path (245);
- designated session equal and not an implementer (249-252), signature time inside the validity window starting at the operator signature (259).

This meets the delegation rule of Q-12 part (1): an operator-signed delegation line is REQUIRED and the delegate form `operator-delegate` is accepted only with it. `intergrax/platform/enterprise_audit/baseline.py` stays human-only on purpose (a change there would void the IIAC activation, ACT-N11). No second mechanism is implemented.

Gap, reported and not repaired: Q-12 parts (2) and (3) name `scripts/qualification/evol_x_closure_publication_preflight.py` and the IIAC activation gate. The preflight still matches only the literal `Approved <id>: operator @ <ts>` (lines 400-401, 910); the activation gate file named in Q-12 is not at `scripts/enterprise_audit/iiac_activation_gate.py` at this head. Those are MATERIAL or Operator-reserved paths; the row stays open for them, and the closure condition (a tracked, SHA-pinned decision record linked on the row) is met by this record only for part (1).

## 5. F-0204 (delegation record)

The row's source names `.tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md` (sha256 `5264bca38037664e5cfb03cf847305648c5611ea44ca37427406426c7321bdab`), a gitignored session artifact. It was looked for read-only in this worktree and in the main checkout: `.tmp/session/cert-campaign` does not exist in either. No file with that name was found. Nothing authentic can be published; the decision's fallback applies: option B (accepted limitation), which is in the second PR. No record was reconstructed.

## 6. Q4: D-0163 (W1-PROD-ADR outcome)

Option A: the architecture review exists and is `docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md` (Accepted, retain). This record states it as the outcome of W1-PROD-ADR: the invoker tenant guard retained at `5df074fcb` is retained as final, with scope the runtime tool invoker only. Plainly: the guard (`intergrax/runtime/nexus/tools/invoker.py:664` and `:681-702`) is a MISMATCH guard. It refuses a call when a non-blank tenant of the request differs from the projected tenant. A blank or missing projected tenant is NOT refused, so a request is not stopped by this guard when the projected tenant is absent. Test: `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48`. The tenant default (open EDER-F-0136) is a separate product change and stays open. This is not a closure of D-0163: the line `EBH_7_OPERATOR_DECISION_REGISTER.md` W1-PROD-DELTA (L9) is an Operator-tier document and is changed in the second PR; a non-author reviewer closes the row. D-0166 stays TRIAGED (section 9).

## 7. Q5: D-0660 (graceful drain)

Option A: the graceful worker shutdown with host drain is commissioned (PDC lane PDC-P6). The lane tests passed at the head used for the P28 package (`EDER_P28_GATE_RUNS.txt`: xd_05 2 passed, rw_recovery 3 passed). The row's closure condition (the test passes at an exact SHA with the log or JUnit committed) is evidence for a reader; the row is not closed here.

## 8. Q8: F-0005 (tier boundaries)

Option A: the AST gates are the canonical tier-boundary mechanism; import-linter is not adopted (a new tool is a reserved decision). The gates, by id: `scripts/maintenance/check_intergrax_no_applications_imports.py`, `scripts/maintenance/check_agents_no_tier3_imports.py`, `scripts/maintenance/check_closed_world_tier_gate.py` with `tests/unit/architecture/test_closed_world_tier_gate.py`, and `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py`. The claim is tied to the WP-1 seam results by the closed-world gate. Closure of the row needs a reader.

## 9. D-0166 residual list (draft, for the Operator; nothing here approves a scoped closure)

D-0166 (OD-EBH7-SCOPE-RESIDUAL) depends on D-0163, D-0164 and D-0165, which are still open. The B6 blocker register states 0 open RPL concerns and says OD-RPL-G2 and OD-EBH7-SCOPE-RESIDUAL are not approved globally (`EBH_7_B6_BLOCKER_REGISTER.md` L3, L18). Residuals to name before an approval is asked:

1. D-0164 (W1-PROD-ADR completion record, AUTHORIZED not COMPLETED): open; now answered in part by section 6, a non-author reviewer must confirm.
2. D-0165 (RPL-REL-SQLITE-DUCKDB, AUTHORIZED not COMPLETED): open; needs the contract and behaviour tests on sqlite and duckdb at an exact SHA.
3. D-0163: the tenant-guard outcome of section 6; blank projected tenant not refused.
4. OD-RPL-G2: not approved (B6 register L18).
5. Normative RPL gaps still present at B6: none is listed in the register at this head; the Operator decides whether "none" is accepted when 1-3 are closed.

## 10. Unmatched or open

EDER-F-0015 is NOT accepted (left open, docs rows to be added). COMPAT-X `call_bound.py`: approved only after an independent confirmation of the TRANSLATION_ONLY classification; no edit here. D-0166: stays TRIAGED.
