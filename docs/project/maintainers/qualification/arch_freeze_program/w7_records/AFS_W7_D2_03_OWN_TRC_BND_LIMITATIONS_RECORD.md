# AFS-W7-17 D2-03 - OWN-02 census classification, ProofReceipt limitation (TRC-06, OWN-01), BND-04 named exception, BND-06 A8-022 limitation

Item: AFS-W7-17 (package D2). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Rulings cited (all in `OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md`, published in a separate PR): ruling 1 (ProofReceipt), ruling 2 (Q-WA-10), ruling 3 (A8-022), ruling 4 (OWN-02).
Code reference: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`; `git diff 62568be1..2f641205cc -- intergrax tests scripts` is empty, so file:line citations below are valid at M3''''.
Sources of the gaps: audit reports `a5b2cfc0` (BND/OWN/TYP) and `afaf9c12` (TRC-06).
Status: record of rulings and facts. No row is marked PASS; no qualification status is claimed; no acceptance criterion or `_RATIFIED` entry changes.

## 1. FRZ-TRC-06 and FRZ-OWN-01: two ProofReceipt models (ruling 1)

Ruling 1: the two ProofReceipt models stay as distinct documented names; the provenance fields (source revision, dirty state, environment fingerprint) are an X-1 limitation of FRZ-TRC-06. Findings: EDER-F-0152 (EQOA-A4-043), decision DP-05, A4-039. Docs only.

Facts:
- Model 1: `intergrax/contracts/execution_evidence/receipt.py:26` `class ProofReceipt(BaseModel)` (same module also defines `ProofReceiptV2` at l.57).
- Model 2: `intergrax/proofs/receipts/contracts.py:30` `class ProofReceipt(BaseModel)` (same module defines `ProofReceiptResult` at l.18).
- The matrix row FRZ-TRC-06 lists ProofReceipt provenance (source revision, dirty state, environment fingerprint) as documented-not-implemented. `EDER_DECISION_MAP.json:437` maps EDER-F-0152 to DP-05.
- `AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md` l.44 states A4-039 is not part of R6; `enterprise_campaign/ECS-S5-*/COR_DRV_CLS_RECORD.md` leaves the receipt-model owner decision open. Ruling 1 is the decision that was missing.

Recorded limitation (FRZ-TRC-06, label X-1 limitation): provenance of a proof receipt (source revision, dirty state, environment fingerprint) is not implemented in either model and is not part of the FRZ-TRC-06 claim. The claim of FRZ-TRC-06 is what P12 trace_x (743 passed, `.tmp/proof/w7-05/m3pppp-evidence/P12.xml`) and the q30 `frz_trc_06` node cover. The audit found no other gap on the row ("P12 already covers the rest of the row"); this record does not grade it.
Recorded naming (FRZ-OWN-01): the two models keep distinct documented names: the execution-evidence receipt contract (`contracts/execution_evidence/receipt.py`) and the proof-receipts contract (`proofs/receipts/contracts.py`). Neither is merged or renamed. No single semantic owner is named for "ProofReceipt" as a bare name; each module owns its own model.
Row state: TRC-06 `OPEN - D` until the matrix row and the requirement trace carry the limitation text. The matrix row is edited by this package (`operator_decision` cell, see section 6). `ARCH_FREEZE_REQUIREMENT_TRACE.md:106` (status PASS, historical) belongs to package D1: cross-package edit, see the final report. OWN-01 stays `OPEN - D` until its re-audit; the other OWN-01 evidence (ENT-A-OWN-01..03, R6 owner list, 6 `test_d8_taxonomy_gate` cases) was graded green by the audit.

## 2. FRZ-BND-04: Q-WA-10 named exception (ruling 2)

Ruling 2: the five `_DEMO_PROOF_EXCEPTIONS` modules in `test_wa_integrations_shared_leakage.py` stay a named exception. Docs only.

Facts (`tests/unit/architecture/test_wa_integrations_shared_leakage.py`):
- The gate (NT-BND-04 extended to `agents` and `applications`, NT-RW-WA-01, EQOA-A2-009 / A5-001) forbids production `agents/` and `applications/` modules from importing `intergrax.integrations._shared` (l.19-20).
- `_DEMO_PROOF_EXCEPTIONS` (l.24-30) lists five modules, "until `PT-G01` owns the exception list and replaces it (Q-WA-10)":
  1. `applications/attestation_demo/host/factory.py`
  2. `applications/attestation_demo/host/integration_wiring.py`
  3. `applications/attestation_demo/host/tool_wiring.py`
  4. `applications/local_workspace_application/model_runtime_proof/runner.py`
  5. `applications/local_workspace_application/model_runtime_proof/runtime.py`
- All five paths sit under `applications/attestation_demo/` or `applications/local_workspace_application/model_runtime_proof/` (Tier 3); the tuple's own comment calls them "demo and proof modules".

Recorded exception (FRZ-BND-04): the five modules above are a named, bounded exception to "private implementation leakage = 0". The exception list is exactly the tuple above; any other `agents/` or `applications/` module importing `integrations._shared` fails the gate. Adding a module to the tuple is a change to this exception and needs its own record. The wording "until PT-G01 owns the exception list" stays in the test; ruling 2 settles the open question Q-WA-10 as "stays a named exception", not as a time-limited one.
Row state: `OPEN - D` until the matrix row carries the exception text (section 6) and the independent audit re-grades the row.

## 3. FRZ-BND-06: A8-022 MCP-SERVER-X limitation (ruling 3)

Ruling 3: A8-022 MCP-SERVER-X is outside FRZ-BND-06, recorded as a limitation. Docs only.

Facts:
- `ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:456`: EQOA-A8-022, LOW, EQO-W4-03 / EC-09, owner "MCP-SERVER-X owner / PROD-Q", `OWNER_DECISION_REQUIRED`.
- NT-BND-06 `tests/unit/architecture/test_rw_gates_transport_semantics.py` covers the queueing, hosting, message_bus and mcp/http transport patterns (audit a5b2cfc0; graded in ci full).
- MCP-SERVER-X has its own qualification area `tests/qualification/mcp_server_x` (183 passed at the M3'''' tree with the `mcp` extra: `.tmp/proof/w7-05/m3pppp-evidence/P21_mcpx.log`). That run is evidence for MCP-SERVER-X, not for a FRZ-BND-06 mapping.

Recorded limitation (FRZ-BND-06): A8-022 (MCP-SERVER-X FRZ mapping and owner) is outside FRZ-BND-06; FRZ-BND-06 makes no claim about the MCP server implementation's ownership of runtime semantics beyond the transport patterns its gate covers. No FRZ mapping is created for MCP-SERVER-X by this record (WP12-Q16 option A, which would need the X-A8-022 check and an audit, is not taken).
Row state: `OPEN - D` until the matrix row carries the limitation (section 6) and the independent audit re-grades the row.

## 4. FRZ-OWN-02: census classification (ruling 4)

Ruling 4: the 111 contract-census groups are classified as distinct responsibilities by a classification record; no `_RATIFIED` change.

Facts:
- Gate: `tests/unit/architecture/test_rw_gates_contract_census.py` (NT-OWN-02-1). Two `intergrax` classes with the same annotated field set (three fields or more) form a duplicate group. `_RATIFIED` is empty (l.19-20); the baseline file `tests/unit/architecture/rw_gates_contract_census_unratified.txt` freezes the groups present when the gate landed ("NOT ratified, they may only shrink").
- The baseline holds 111 groups (111 non-empty lines): 93 pairs, 11 triples, 3 groups of four, 2 of five, 2 of seven members.
- Neither file is edited by this record. The gate still fails any new duplicate group and any stale baseline line.

**Correction (OD-AF-41 ruling 8, 2026-12-21):** the 11 S1 groups below are not distinct responsibilities. Ten have identical fields and bodies; `ExecutionBoundaryExportProfile` differs only in its docstring and field descriptions. They are accepted duplicates, a named bounded exception (baseline may only shrink). The sentence that follows stands for the other 100 groups only.

Classification (ruled): the 111 groups are distinct responsibilities, not duplicate owners of one responsibility. The inventory of every group, with the structural pattern observed per group, is `AFS_W7_D2_03A_OWN02_CENSUS_CLASSIFICATION.md`. The pattern codes, counted per group (a group can carry several):

| Code | Meaning | Groups |
| --- | --- | --- |
| S1 | members share the class name but live in different modules | 11 |
| S2 | at least one member is a contract-layer class (`/contracts/` path) or a `Port` / `Protocol` class (port or contract beside its implementation or sibling projection) | 57 |
| S3 | members belong to different top-level packages under `intergrax/` (different domain owners) | 47 |
| S4 | none of S1-S3: members in one package, different class names | 42 |

Basis of the classification and its limits:
- The classification is the ruling (ruling 4) applied with the structural inventory as evidence; the pattern codes are mechanical (path and class-name rules, stated above), not a semantic review of 111 groups.
- Groups with code S1 (11) share a class name in two modules; they are the groups where a copy could hide an owner overlap. They are listed in the appendix and carry no extra finding here; an independent re-audit may sample them first.
- Same field set is a structural coincidence of `dataclass` / Pydantic fields (the gate keys on `name:annotation` pairs); it does not imply shared responsibility or shared lifecycle.
- PDC-D8-R017 and D8-R018 (each artifact contract defined once; one class named `ArtifactRef`) are gated separately (`test_each_artifact_contract_is_defined_exactly_once`, `test_only_one_class_named_artifact_ref_exists`, P4.xml) and are not changed by this classification. The five-class artifact-ref group at `rw_gates_contract_census_unratified.txt:43` stays in the baseline.
Row state: `OPEN - D` until the matrix row carries the pointer (section 6) and the independent audit accepts the classification. No rule makes the classification a PASS.

## 5. Open items that this record does not close

| Row | Item | Class |
| --- | --- | --- |
| OWN-02 | independent acceptance of the classification | `OPEN - D` (audit) |
| TRC-06, OWN-01 | ProofReceipt provenance implementation (not claimed; X-1 limitation) | recorded limitation, not an open task of the freeze |
| BND-04 | PT-G01 ownership of the exception list | recorded: stays a named exception |

## 6. Matrix pointers written

`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, column `operator_decision`, rows FRZ-TRC-06 (l.385), FRZ-OWN-01 (l.287), FRZ-OWN-02 (l.288), FRZ-BND-04 (l.279), FRZ-BND-06 (l.281): "OD-AF-38 ruling N; record `w7_records/AFS_W7_D2_03_OWN_TRC_BND_LIMITATIONS_RECORD.md` section M". No other cell of these rows changes.
