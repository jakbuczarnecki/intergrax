# II-W0-02 re-verification at the candidate baseline (IIS-W0-02)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-02; C-DOC / V-DOC).

This record re-verifies the documentary closure of II-W0-02 (OD-II-W0-A-CLOSURE-01, formal G6 `II-W0-A-FORMAL-G6-01`). It does not redo the work and does not change any closure, gate, register cell or qualification status (Operator-reserved).

## 1. Candidate identity

- Baseline: `origin/development` = `a9ba9e0cde9717280e968b96738730945a12389d`.
- Checked tree: the baseline tree plus this record only (no other path differs from the baseline). The PR head is not named here, because a record cannot contain its own head.
- Accepted document: `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-02_CAPABILITY_CONTRACT.md`.
- Accepted blob (register row II-W0-02 and `II-W0-A_CLOSURE_MATRIX.md` line 12): `9a9d58e43d1d43b6d883ddda9f8452ee2154a371`.
- Blob at acceptance (`git rev-parse 00ae3f6b5:<path>`, audited candidate): `9a9d58e43d1d43b6d883ddda9f8452ee2154a371`.
- Blob at publication (`git rev-parse a6e3a6e63:<path>`): `9a9d58e43d1d43b6d883ddda9f8452ee2154a371`.
- Blob now (`git rev-parse HEAD:<path>`): `9a9d58e43d1d43b6d883ddda9f8452ee2154a371`.
- Delta: none (identical blob). Commits touching the file: `a6e3a6e63` (integration), `3a3bfcb70` (implementation).

### Pin table

The accepted record pins exactly three things: its own blob (matrix and register), its source baseline commit (record header) and the architecture blob (record sections 3 and 4). Pinned documents: 2 blobs and 1 commit; 3 of 3 UNCHANGED, 0 DRIFT.

| Pin | Pinned | Current | Status |
|-----|--------|---------|--------|
| Accepted record `II-W0-02_CAPABILITY_CONTRACT.md` (blob) | `9a9d58e43d1d43b6d883ddda9f8452ee2154a371` | `9a9d58e43d1d43b6d883ddda9f8452ee2154a371` | UNCHANGED |
| `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md` (blob at source commit vs now) | `c89c4ccb9e253108de70b126c62c1c206063ab83` | `c89c4ccb9e253108de70b126c62c1c206063ab83` | UNCHANGED |
| Source baseline commit `79e978feb280614e35daf2c8f09d83c9634ed348` | commit object exists, ancestor of the baseline (`merge-base --is-ancestor` exit 0) | same | UNCHANGED |

No pin is DRIFT, so no drift analysis is needed. The record also cites, without a blob pin, `UEA-INV-012` and `UEA-INV-022` (`UNIFIED_EXECUTION_ARCHITECTURE.md`) and `II-INV-04` (architecture). These sources were not blob-compared (nothing pinned to compare against); only the existence of each cited identifier was checked (step 7) and it is not claimed as a drift comparison.

## 2. Procedure and results

| # | Command | Exit | Result |
|---|---------|------|--------|
| 1 | `git rev-parse HEAD:<record path>`, `git rev-parse 00ae3f6b5:<path>`, `git rev-parse a6e3a6e63:<path>` | 0 | all three equal the accepted blob |
| 2 | `git rev-parse 79e978feb:<architecture path>` and `git rev-parse HEAD:<architecture path>` | 0 | both `c89c4ccb9e25...`, equal to the pin |
| 3 | `git cat-file -t 79e978feb`; `git merge-base --is-ancestor 79e978feb HEAD` | 0; 0 | commit exists; ancestor of the baseline |
| 4 | `python -I <scratch script>` comparing the record against the current architecture (below) | 0 | 12/12, 9/9, 5/5 match |
| 5 | grep for invented consumption-API names in `intergrax/` and `agents/` (raw command below) | 1 (no match) | 0 hits |
| 6 | grep for `IntelligenceRunId` in `intergrax/` and `agents/` (raw command below) | 1 (no match) | 0 hits |
| 7 | grep for `UEA-INV-012`, `UEA-INV-022` in the UEA document; grep for `II-INV-04` in the architecture (raw commands below) | 0; 0 | identifiers present (`UEA-INV-012` lines 384, 644, 1024; `UEA-INV-022` lines 497, 1034; `II-INV-04` architecture lines 243, 261) |
| 8 | `ls intergrax/intelligence` | 2 | directory absent (no Intelligence package) |

Raw commands for steps 5-7 (shown outside the table so that the alternation bar is literal):

```text
grep -rnE "IntelligenceRunId|IntelligenceConsum|ConsumptionContract|IntelligenceGoal|GoalConsumption|UniversalIntelligence" intergrax agents --include=*.py   # exit 1
grep -rnE "IntelligenceRunId" intergrax agents                                                                                                             # exit 1
grep -nE "UEA-INV-012|UEA-INV-022" docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md                                                              # exit 0
grep -n "II-INV-04" docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md                                                                          # exit 0
```

### Inventory and responsibility-matrix check (step 4)

The scratch script (under the session scratchpad, not committed) extracts the current canonical tables and compares them with the record, comparing the first three columns of each row text-exactly for the section 7.2 and 13.2 tables, and semantically (not text-exactly) for the II-OPR-01 bullets:

- Architecture section 7.2 (logical records: name, required information, binding and invariant) against record section 4: 9 rows against 9 rows, all equal.
- Architecture section 13.2 (consumers: consumer, uses, keeps) against record section 6: 5 rows against 5 rows, all equal.
- Architecture II-OPR-01 bullet list against record section 3: 12 bullets against 12 rows, in order. This comparison is semantic, not text-exact: the record rewords some bullets (row 2 "Product-owned domain acceptance criteria" for "domain acceptance criteria, which remain product-owned"; row 12 "Explicit partial, failed or blocked when not verified" for "an explicit partial, failed, or blocked result when the goal is not verified"; the others only change case, articles, commas or drop "and"). Each row names the same requirement; no difference in meaning was found.
- Architecture section 11.1: six families `REF-II-01..06`, equal to record section 7 IDs.
- Record section 5 (current versus proposed fields, four field groups) restates rows of sections 3 and 4 (goal and criteria, permission and principal, plans, outcome) with the same owners; it has no counterpart table in the architecture. It was read against sections 3 and 4 and is consistent.

Count classification in the record: section 3 has 9 EXISTING_DOCUMENTED and 3 PROPOSED_LOGICAL (rows 9, 11, 12); section 4 has 7 EXISTING_DOCUMENTED and 2 PROPOSED_LOGICAL (collaboration envelope, progress evidence); section 6 has 4 EXISTING_DOCUMENTED and 1 PROPOSED_LOGICAL. Reading the counts from the tables above, they are unchanged from acceptance because the file blob is identical.

## 3. Acceptance clause: definition, scope, non-goals and adoption contract

Result: PASS (documentary), by comparison of the accepted record with the current architecture (blob `c89c4ccb...`, identical to the pinned one).

- Definition (record section 1) against architecture section 6.1 "Behavioral sequence" (steps 1-6, lines 436-446) and section 7.3 "Control and authority flow". The record's "Accepted Goal -> Plan -> Execution -> Evidence -> Verification -> Outcome" is a summary or paraphrase of those steps, not a quotation; the architecture lists nine numbered steps (steps 7-9: failure handling, authority and budget re-check, feeding experience), which the summary deliberately leaves out. The roles in the record's section 1 (Intelligence proposes and plans, Governance permits, Execution admits and owns lifecycle, domain owners keep acceptance criteria) agree with steps 1-6 (step 1 admission and criteria binding, step 3 validation through existing owners, step 4 canonical Execution, step 6 verification) and with the section 7.3 participants (host, Execution Engine, Cognition, Governance, Nexus, ToolRuntime, verification owner).
- Scope and non-goals (record section 2) against architecture line 742 ("Products do not build their own general goal loop. No new public API or class is introduced before W1 reconciles existing types. The contract does not replace Execution admission or Governance permissions.") and section 13.2 (line 941: "Product domain semantics stay in the product. No private general harness is added..."). Non-goals 1 (no new API, type, `IntelligenceRunId`; the last also in architecture line 523), 2 (no consumer lifecycle, no implicit permission), 3 (no duplicated domain acceptance) and 5 (no private harness, no competing admission) are covered by these statements; the `IntelligenceRunId` ban is covered by line 523.
- Adoption contract and non-claim (record section 6 closing line 76 and non-goal 4, line 18: no adoption or production authorization for future domain applications). The architecture assigns program acceptance of the consumption contract to II-AC-01, II-AC-02, II-AC-12 (line 744), and II-AC-12 is "Adoption: stable SFX/SEF consumer contract and reference adoption proof" (line 909). The reference-adopter proof is planned for W2 and W8 (section 13.2). II-AC-12 therefore stays open; this record does not satisfy or close it, and the specification names it only as the final acceptance of the task, not as met.

## 4. Oracle results

- Positive oracle (deterministic and intelligent requests expressible without transferring authority or duplicating domain criteria): PASS (documentary). The accepted record is unchanged; its sections 8 (REF-II-03 deterministic request) and 9 (REF-II-02 intelligent request) keep admission with Execution, permission with Governance, and acceptance criteria with the product; every consumed element maps to the 12 current II-OPR-01 bullets (step 4) and the current section 7.2 and 13.2 tables, which are identical to the record's copies.
- Negative oracle:
  - Implicit permissions: PASS. Record section 10 rejects them (denied unless Governance explicitly authorizes); the current architecture II-OPR-01 still states that the contract does not replace Execution admission or Governance permissions, and `II-INV-04` (no inferred authorization) is present (step 7).
  - Private product harnesses: PASS. Record section 10 rejects them; current architecture section 13.2 says no private general harness is added in any consumer.
  - Consumer-owned lifecycle (closure-matrix negative case): PASS. Record section 10 rejects it (Execution retains lifecycle); architecture line 742 and section 13.2 give no consumer a lifecycle, and `UEA-INV-012` (identity preserved across pause/resume) is present.
  - Duplicated domain acceptance (closure-matrix negative case): PASS. Record section 10 rejects it; architecture II-OPR-01 keeps domain acceptance criteria product-owned and section 13.2 lists business acceptance among what consumers keep.
  - Invented runtime API: PASS. The architecture still says no new public API or class is introduced before W1 reconciles existing types; in the current tree there is no `IntelligenceRunId`, consumption-contract or goal-consumption type in `intergrax/` or `agents/` (steps 5, 6) and no `intergrax/intelligence/` package (step 8). Other classes whose names contain "Intelligence" exist (`intergrax/contracts/runtime_intelligence/`, `PreventiveIntelligenceEngine`, `IntelligencePackage` in `consumer_contracts.py`); they belong to predictive, preventive and adaptive-search domains and none implements the II-OPR-01 consumption envelope, so they are not an invented consumption API. This is a name-pattern search, not a semantic proof of absence.

## 5. Carried accepted limitations (all non-blocking, source: `II-W0-A_CLOSURE_MATRIX.md`)

- F-W0A-43: premature older-candidate publication; resolved with history preserved (corrective publication `a6e3a6e631d1e72aaeb779a189fa331fc5542938`).
- F-W0A-44: itemized evidence limitations (item (1), the historical diff-check EOF, is resolved at integration range exit 0; remaining: BOM/CRLF exports, workspace preservation not independently proven, historical Q07 at `a6e3a6e` 1894/45/1w); partially resolved.
- F-W0A-45: historical non-reconstructable qualification-binding limitation.
- F-W0A-46, F-W0A-47: resolved through immutable Git reconstruction.
- F-W0A-48: resolved through subsequent independent checks.
- Package residual (matrix row II-W0-02): W1 port mapping not executed.

## 6. Deferred runtime duties (X-22)

The documentary closure carries no runtime test. Mapping the II-OPR-01 fields to existing types and ports, the negative suite on unauthorized effects, and binding REF-II-01..06 to runnable manifests (record section 11) are deferred to IIS-W1-04 and IIS-W4-04 (X-22). Nothing in this record claims them as satisfied.

## 7. Regression and risk (specification fields)

- Regression (Execution, Cognition, Governance, host and AW contracts): no adjacent or affected-domain check was selected or run. The accepted blob, the architecture blob and the source commit are identical to the pinned ones and this change adds one documentation file with no code, so no contract of those domains can be affected by it.
- Risk and rollback: the specification risk is contract ambiguity propagating to consumers. The contract is unchanged and no new API was introduced; the record is documentation only and rollback is reverting this one file.

## 8. Limitations of this re-verification

The comparison is textual against the current canonical tables; it does not prove runtime admission or permission behavior. Unpinned cited sources (UEA, II-INV) were checked for identifier existence only. The register row was read, not edited. No status cell, gate, closure or qualification status was changed.

## 9. Independent review: PENDING

A party other than the producer of this record must review it. No review result is claimed here.
