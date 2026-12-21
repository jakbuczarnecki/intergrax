# AFS-W7-05: CE-02 closure record (requested by ADR-PDC-02)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Status: facts record. It writes no verdict, no status and no Operator decision. It does not re-pin any SHA and does not mark any
FRZ row. Whether the CE-02 initiative is closed is a rating that stays with the independent audit and the Operator.

Why this record exists: [ADR-PDC-02](../../../architecture/ADR_PDC_02_CONTEXT_TRIM_FIDELITY_AND_MEMORY_RETENTION.md) states
that CE-02 "has a qualification suite (`tests/qualification/ce_02`) but no closure record" (Context, second bullet) and decides
that PDC "closes CE-02 by requalifying `tests/qualification/ce_02` at the PDC audit SHA plus adversarial durable-compaction
round-trip tests" (Decision, second bullet). This record collects what the repository holds for that decision.

## 1. Source: the PDC-P7 audit of domain D2 (IA-D2)

Source: [`PDC_P7_D2_AUDIT_REPORT.md`](../../platform_domain_completeness/PDC_P7_D2_AUDIT_REPORT.md); machine-readable twin and logs in
`docs/project/maintainers/qualification/iiac_evidence/PDC-X/D2/` (`iiac_audit_d2_findings.json`, `test_matrix.txt`, `logs/`).

- Audited SHA `c08efe46a74a20595468d8d8bf06eab2dca5f573`; audit execution SHA `b7889220607b462195308fa186f4ba66fb78f3a8`
  (the only differences from the audited SHA are governance tickets and one documentation file).
- Auditor: a clean session that implemented, signed and certified nothing of D2 (report header). Overall verdict of that audit
  as written there: PARTIAL (IIAC manifest value CONDITIONAL).
- CE-02 rows as that audit rated them:

| Requirement | Audit verdict | Basis quoted from the report |
| --- | --- | --- |
| PDC-D2-R010 (token budget and hard window; matrix text before this PR: "CE-02 has no closure record") | PARTIAL | "ce_02 21 passed, deterministic and window math tested; but tool_calls payload is outside every budget count (probe P5)"; finding F-D2-01 |
| PDC-D2-R011 (hard trim keeps identity and linkage) | PASS | M1 and M2 mutants killed; end-to-end linkage tests pass; findings F-D2-01, F-D2-17 |
| PDC-D2-R012 (durable compaction semantics) | PASS | "Round trip, restart, protected-region, drift and corruption tests pass (4 tests); reuses the CE-02/UCL path; negative cases use broad except escapes"; finding F-D2-18 |

- The run of `tests/qualification/ce_02` in that audit: 21 passed (run 1, `logs/run1_d2_ce01_ce02.log`). The round-trip tests are
  `tests/qualification/pdc_x/d2/test_d2_compaction_roundtrip.py`.
- That audit's run is the only recorded `ce_02` requalification this record cites. It was not repeated for this record.

## 2. R010 repair after the audit, and what is and is not independently confirmed

- Repair commits (history): `4397bfea03` "count tool-call payloads in the hard window budget, drop oldest first (T-IGX-041-B)" and
  `45e4eb6495` "word-boundary retry classification and tool_calls in the token estimator".
- The independent global audit IA-GLOBAL ([`PDC_INDEPENDENT_AUDIT.md`](../../platform_domain_completeness/PDC_INDEPENDENT_AUDIT.md),
  audited start SHA `cba32d2479cd134911d2fdf4fb1db4587c8a94d8`, delta SHA `969cbd964c679d563b02e55f065b452d46fdf90b`) lists
  "F-D2-01 estimator half" and "F-D2-01 hard budget counts tool_calls/name/tool_call_id" as VERIFIED_FIXED, by code reading
  (`base_llm_adapter.py:650-668`, new `context/budget/message_token_cost.py`) and named tests. It marks its own verification of
  other items "static" or "author-reported" where that applies.
- The planning-ledger half of F-D2-01 stays open as exception EX-D2-05
  ([`PDC_EXCEPTION_REGISTER.md`](../../platform_domain_completeness/PDC_EXCEPTION_REGISTER.md) row EX-D2-05; cited in
  [`PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md`](../../PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md)): `context/planner.py`
  sizes plan-record figures content-only.
  Update (AFS-W7-13): the sizing half was changed after this record by commit `2a1f68886` (T-IGX-051-C, merge of PR #1003):
  `context/planner.py` now sizes each ledger figure with `message_token_cost` (content plus tool-call payload; a code comment cites
  EX-D2-05), and `AFS_W3_12_TRUST_ISOLATION_RECORD.md` records the RED-at-parent / GREEN-at-head runs for that commit. That is code
  and a scoped test result, not an independent audit. Whether the planner enforces the window, the exception row text and the
  rating are not decided here.
- Not found: a per-domain D2 re-audit of the R010 repair, a re-issued per-row verdict for PDC-D2-R010, or a `tests/qualification/ce_02`
  run by an independent auditor after the repair. IA-GLOBAL replaced the per-domain re-audits (its section 1 table records that
  `DELEGATION-PDC-CLOSE.md` decision 2 did so). The Operator has no confirmation of an independent re-audit of the R010 repair
  beyond that global audit; this record does not supply one.

## 3. Ownership pointer (correction of "R14")

- DP-38 assigns CE-02 and FRZ-HRN-08 to PDC-X; ADR-PDC-02 is the decision. FRZ-STA-06 and FRZ-REC-04 are the FRZ rows the ADR names.
- OD-AF-29 R21a and R21g write "carried by FRZ-DEBT-04 (R14)". R14 is OD-AF-28 R14 (DEBT-04, DEBT-05 dispositions of
  undisposed register entries). The register list prepared under R14
  ([`AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`](AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md)) contains no CE-02 entry: PDC-D2-R010,
  PDC-D2-R011 and PDC-D2-R012 are not among its rows. The "(R14)" pointer therefore does not reach a CE-02 disposition. The
  owner pointer for CE-02 is DP-38, ADR-PDC-02 and this record. Whether FRZ-DEBT-04 should also carry CE-02 is not decided here.
- `PDC_DOMAIN_REQUIREMENTS_MATRIX.md` row PDC-D2-R010 reads "PDC-P7-D2 replay of ce_02 (CE-02 closure via PDC)". That file is generated
  by `scripts/qualification/pdc_x_requirements.py`; it was not edited for this record, and this record is the pointer from that row.

## 4. Open facts

- OPEN: an independent re-audit of the R010 repair at the final pin, and a `tests/qualification/ce_02` run at that pin.
- OPEN: EX-D2-05 (planner ledger half), as written above; the sizing fix `2a1f68886` exists in the code (see the update in section 2),
  and the exception row and its independent confirmation stay OPEN.
- Findings F-D2-18 (broad `except` escapes in the R012 negative tests) and F-D2-17 (hard-budget drop order, repaired by `4397bfea03`) are
  carried as listed in the audit report; this record re-rates none of them.
