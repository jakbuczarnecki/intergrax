# AFS-W7-05 D1: HARNESS-FINAL records (scorecard, node table, external audit list)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.

Status: these are carried-forward records, not certifications. **Re-certification at M3^5 pending** for every section below.
Nothing here marks a FRZ-HRN row PASS or changes a status. Source record:
`docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (bound to START_HEAD `7bf97076`, code
baseline `3f799c13e27bf06c27eda661219c23fbd0db8e9e`, qualification evidence `6c084678fdd63617b2c5c051a3355315a938538c`).

## 1. A-Z scorecard (carried forward from section 4 of the source record)

Re-certification at M3^5 pending. Classification as read at the baseline above; 24 rows read `ENTERPRISE QUALIFIED`, 2 rows
read `OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE`.

| Cap | Capability | Source classification | Residual named by the source |
|---|---|---|---|
| A | Canonical execution | ENTERPRISE QUALIFIED | 0 production bypass (harness_01) |
| B | ToolRuntime | ENTERPRISE QUALIFIED | invoker allowlist closed |
| C | Plugin runtime | ENTERPRISE QUALIFIED | no vendor branch in core |
| D | Plugin trust | ENTERPRISE QUALIFIED | fail-closed admission |
| E | Session persistence | ENTERPRISE QUALIFIED | split agent/task documented |
| F | Context engineering | ENTERPRISE QUALIFIED | legacy fallback non-prod only |
| G | Sandbox | ENTERPRISE QUALIFIED | dev profiles isolated |
| H | Background execution | ENTERPRISE QUALIFIED | harness-only runner documented |
| I | Scheduling | ENTERPRISE QUALIFIED | enterprise one-shot semantics |
| J | Observability | ENTERPRISE QUALIFIED | does not mint execution truth |
| K | Evidence | ENTERPRISE QUALIFIED | INV-12 satisfied |
| L | Governance | ENTERPRISE QUALIFIED | separation gates |
| M | Memory | ENTERPRISE QUALIFIED | mem qual suites |
| N | Agent / multi-agent | ENTERPRISE QUALIFIED | topology governance to GOV-X2 scope |
| O | HITL | ENTERPRISE QUALIFIED | INV-27 |
| P | Artifacts | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | global retention/versioning to STATE-X |
| Q | Secrets | ENTERPRISE QUALIFIED | tenant refs |
| R | RAG / search | ENTERPRISE QUALIFIED | tenant filters |
| S | Model runtime | ENTERPRISE QUALIFIED | CONFIG-X vendor matrix later |
| T | Runtime inspection | ENTERPRISE QUALIFIED (`inspect_01`) | not all domains expose reads |
| U | Runtime control | ENTERPRISE QUALIFIED | transport parity partial to CTRL-X; see R21g in `AFS_W7_D1_R21_RULING_RECORDS.md` |
| V | Host/API/SDK/MCP | ENTERPRISE QUALIFIED | Tier-3 Nexus imports = 0 |
| W | Developer experience | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | plugin scale testing |
| X | Capability catalog | ENTERPRISE QUALIFIED | STRONG baseline |
| Y | Resilience | ENTERPRISE QUALIFIED | unified CB ops to CTRL-X |
| Z | Enterprise security | ENTERPRISE QUALIFIED | dev auth bypass non-prod only |

OPEN - E: no row above was re-run as a scorecard at M3'''' or M3^5. The cells that point at a later owner (P to STATE-X, S to
CONFIG-X, U and Y to CTRL-X) are carried, not closed.

## 2. Per-mechanism node table (FRZ-HRN-03..07)

Source: `enterprise_campaign/ECS-S3-09/FRZ_HRN_03_07_NODE_MAP.jsonl`, collected at `e1214d12ed70fa8330d3bbb82dfb12d964986ebf`.
The source record states that the HRN-04 assignment is the producer's own (the source record section 7 names no test) and that
HRN-07 has no test (SUPERSEDED). Re-certification at M3^5 pending.

| Mechanism (test directory under `tests/qualification/`) | HRN-03 | HRN-04 | HRN-05 | HRN-06 | HRN-07 | Run at M3'''' (local evidence) |
|---|---|---|---|---|---|---|
| `harness_01` | 127 | 70 | - | - | - | P9a: 127 passed |
| `harness_02` | - | 18 | - | - | - | P9b: 18 passed |
| `plug_03` | 18 | - | - | - | - | 18 passed |
| `plug_04` | 4 | - | - | - | - | 4 passed |
| `host_01` | - | 14 | - | - | - | OPEN - E (not run) |
| `ce_01` | - | - | 15 | - | - | OPEN - E (not run) |
| `sched_01` | - | - | 20 | 20 | - | OPEN - E (not run) |
| `bg_01` | - | - | 22 | 22 | - | OPEN - E (not run) |
| `session_01` | - | - | 26 | 26 | - | OPEN - E (not run) |
| Row total | 149 | 102 | 83 | 68 | 0 | |

- The map is a collection at `e1214d12`, not a result. A node present there may have been renamed or removed by M3''''.
  OPEN - E: a collection at the final pin closes that.
- The M3'''' runs that did execute (harness_01, harness_02, plug_03, plug_04) cover HRN-03 fully by node count (149 of 149) and
  HRN-04 partly (88 of 102; host_01 missing). HRN-05 and HRN-06 have no executed node at M3''''.
- HRN-07: 0 nodes; the checklist row text (no open external-audit debt) rests on the list in section 3.

## 3. External audit (DeepSeek) findings list

Re-certification at M3^5 pending.

- The original external audit text is not in the repository. A search of the qualification tree finds only: the roadmap statement
  that such findings only motivate work (`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` line 28), the row text FRZ-HRN-07 ("No open DeepSeek harness audit
  debt; vendor name in LLM config only - SUPERSEDED"), and `enterprise_campaign/ECS-S5-27/followup_dw3/DW3_INDEPENDENT_VERIFICATION.md:71` (FRZ-HRN-07 "STILL BLOCKED").
  OPEN - D: the source text, or an Operator statement that it is withdrawn, is needed to enumerate findings one by one.
- The only classification in the repository is section 15 of the source record. It is a gap reconciliation, not a per-finding
  list, and carries no SHA per item:

| Item (source record section 15) | Classification in the source | Owner |
|---|---|---|
| HARNESS_TOP_TIER_GAP_AUDIT baseline PARTIAL rows | CLOSED - current-head evidence (W4-W8, SCHED-01, CE-01, EBH-3/4, TR-01, SESSION-01) | HARNESS |
| CE-02 compaction initiative | TRACKED FREEZE DEBT | CE-02; assigned to PDC-X by ADR-PDC-02 and DP-38; closure record `AFS_W7_05_CE02_CLOSURE_RECORD.md`; the earlier "FRZ-DEBT-04 (R14)" pointer is not borne out, the R14 list holds no CE-02 entry |
| Runtime Invariant Service roadmap GAP | CLOSED - current-head evidence (`intergrax/runtime/invariants/`) | HARNESS |
| Global backup/restore | TRACKED FREEZE DEBT | STATE-X |
| Cross-platform tenant | TRACKED FREEZE DEBT (as the source classified it) | TENANT-X; since closed: `TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md` records TENANT-X-FINAL CLOSED / independently accepted at `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558`. The source row is a historical classification and is not re-rated here. |

- Section 16 of the source: IN-SCOPE BLOCKER 0, ENVIRONMENT/TEST ISSUE 0, unclassified 0 (as of the baseline).
- The matrix delta for FRZ-HRN-07 ("a per-finding list with disposition and SHA ... no per-finding list exists and the row has
  no SHA") is therefore not met by this record: this list has dispositions per item and no SHA per item.

## 4. OD-AF-42 restatements (rulings 3 to 9; narrowing, not evidence)

Source: [OD-AF-42](../operator_decisions/OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md) (Operator, 2026-12-21). Full text with file, line and test evidence:
`docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`, section "OD-AF-42 restatements (AFS-W7-05)". No row of section 1 changes
classification and no FRZ-HRN row changes status; re-certification at M3^5 stays pending.

- Row N (topology governance) and row Y (unified circuit breakers): outside freeze scope. What works: bounded topology execution with a mandatory slot
  MSE check; three separate circuit breakers (integrations, RAG retriever, LLM adapters). What does not: governed topology proposal and acceptance; one shared breaker.
- Rows T (inspection) and X (capability catalog): library capabilities; no production host wires `RuntimeInspectionService` or the capability discovery composition.
- INV-4: limited to hash verification of the model input; no declared reconstruction level per request (gap outside the freeze).
- INV-17: the agent-turn surfaces of CE-01 section 5; other model calls are in the gate inventory (`tests/qualification/ce_01/test_ce_01_model_call_site_inventory.py`).
- INV-23: vendor names allowed in contracts; vendor SDK types prohibited.
- INV-30: residual risk accepted by the Operator for the freeze: no sandboxed parse or content scanner for RAG (size limit only) and no visibility check in
  shared context (a reader sees all keys).
