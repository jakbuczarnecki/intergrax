# Enterprise Execution Scale & Resilience — W5 Parent Recertification (HARNESS-W5-R1)

**Status:** CLOSED — independent exact-SHA audit accepted
**Task:** HARNESS-W5-R1 — Typed Observability Transport & Current-HEAD W5 Recertification
**Audited implementation SHA:** `5a87046ba6b5dc46ffb3693417b4d2bf96a561c5`
**P0 baseline:** `307a871c059f150a6b744e39135a737399467e88`  
**Accepted architecture:** ADR Option A — `ADR_HARNESS_W5_OBSERVABILITY_TRANSPORT_CONTRACT.md`, semantic authority `ADR-OBS-005.md`

**W5 implementation SHA:** `5a87046ba6b5dc46ffb3693417b4d2bf96a561c5`
**Current closure-sync baseline (docs-only):** `41bfa6c40ea3b4a15e2c8ef3d432ef578bb82f1c` (at HARNESS-W5-CLOSURE-SYNC task start)
**Post-W5 HEAD delta classification:** Marketplace/GAP-02 qualification and test evidence only (`S24_GAP_02_QUALIFIED_MARKETPLACE_TOOL_CERTIFICATION.md`, `tests/unit/tools/**`); **no W5 semantic file changes** — no post-closure W5 semantic drift.

## Canonical program state

| Item | State |
|------|--------|
| HARNESS-W4 | CLOSED |
| HARNESS-W5 | CLOSED |
| HARNESS-W5-R1 | CLOSED |
| HARNESS-W6 | CURRENT |
| SCENARIO-GATE | BLOCKED |

## Transport topology

### Before (D1 blocker)

```text
ObservabilityExportPayload
→ envelope_from_observability_export_payload (OtlpEventExportSink)
→ OtlpTransportPort.export(object)
→ isinstance / envelope_from_runtime_event + type: ignore
→ OTLP SDK
```

### After (R1)

```text
RuntimeEvent
→ runtime_event_to_deliverable
→ ObservabilityExportPayload
→ DeliverableEvent
→ EventSinkPort → BoundedEventSink
→ RuntimeEventExportSink → EventExportSinkPort (OtlpEventExportSink)
→ OtlpTransportPort.export(ObservabilityExportPayload)
→ OtlpTransport / CollectorTransport (private payload → LogRecord)
→ external collector
```

**Canonical semantic owner:** `ObservabilityExportPayload`  
**Composition owner:** `intergrax/applications/_shared/runtime_event_delivery_wiring.py`

## Contract / owner inventory

| Contract | Owner layer | Primary consumers |
|----------|-------------|-------------------|
| `ObservabilityExportPayload` | contracts | export bridge, transport port |
| `DeliverableEvent` | contracts | `BoundedEventSink`, `RuntimeEventExportSink` |
| `EventSinkPort` | contracts | `RuntimeEventBus`, `BoundedEventSink` |
| `EventExportSinkPort` | contracts | `RuntimeEventExportSink`, `OtlpEventExportSink` |
| `EventExportSinkFactoryPort` | contracts | `ObservabilityExportSinkFactory`, app wiring |
| `OtlpTransportPort` | contracts | `OtlpEventExportSink`, `OtlpTransport`, `CollectorTransport` |

## Closed-world transport callers (HEAD)

| Kind | Symbol |
|------|--------|
| Production adapter | `OtlpTransport.export` |
| Production adapter | `CollectorTransport.export` |
| Export bridge | `OtlpEventExportSink.export` → `transport.export(payload)` |
| Composition | `runtime_event_delivery_wiring._create_export_transport` |
| Test fakes | W5-E/F/G/H `FailingTransport` / `FailingCollector` / `SlowTransport` |
| Gate | `RecordingTransport` in architecture gate |

## Strong typing / weak-seam scan (W5 transport scope)

| Check | Result |
|-------|--------|
| `OtlpTransportPort.export` semantic `object` | **0** |
| Transport `isinstance` / `getattr` / `hasattr` on input | **0** |
| Transport input `type: ignore` | **0** |
| `contracts/observability_export` → runtime import | **0** |
| D1 residual OBS-EXPORT-TRANSPORT-CONTRACT-D1 | **0** |

`runtime_event_to_otlp_log_record` — **diagnostic/test helper**, not canonical transport contract.

## Fixture reconciliation (TASK_PROGRESS + COMPLETION → STEP_EXECUTION)

| File | Correction |
|------|------------|
| `test_enterprise_scale_resilience_w5_c_event_export.py` | `COMPLETION` → `STEP_EXECUTION` |
| `test_enterprise_scale_resilience_w5_d_exporter_composition.py` | same |
| `test_enterprise_scale_resilience_w5_g_profile_activation.py` | same |
| `test_enterprise_scale_resilience_w5_h_final_qualification.py` | same |
| `test_otlp_transport_adapter.py` | same |
| `test_distributed_observability_transport.py` | same |

W5-B uses `TASK_COMPLETED` + `COMPLETION` — **legitimate**, unchanged.

## W5 replay matrix (current-HEAD)

| Suite | Result |
|-------|--------|
| W5-A backpressure | PASS |
| W5-B bus integration | PASS |
| W5-B2 composition wiring | PASS |
| W5-C event export | PASS |
| W5-D exporter composition | PASS |
| W5-E OTLP adapter | PASS |
| W5-F distributed transport | PASS |
| W5-G profile activation | PASS |
| W5-H final qualification | PASS |
| W5-H1 OTLP dependency | PASS |
| ADR-OBS-005 / P1B-R3 (r2, r3, contract) | PASS |
| Event bus import boundary | PASS |
| R1 typed transport gate | PASS |
| Combined batch A (106 tests) | 0 failed |
| Combined batch B (106 tests) | 0 failed |

Evidence logs: `.tmp/session/harness-w5-r1/`

## Observability ≠ execution truth

| Plane | Role | W5 evidence |
|-------|------|-------------|
| A | Durable execution / evidence truth | Unchanged — export does not mint `ExecutionId` or governance |
| B | Observability delivery/export | Typed payload only; failures → metrics / isolated errors |
| C | Subscribers | Handlers run independent of export success |

`CriticalEventDeliveryError` — raised only from `RuntimeEventBus` (P1B-R3 suites green).

## Lifecycle

`close_application_runtime_event_delivery` → bus → bounded sink → export bridge → `EventExportSinkPort` → `OtlpTransportPort.close()`; flush before shutdown; double combined batch exposes no orphan workers.

## Pluginability / replaceability

Custom `OtlpTransportPort` implementing `export(ObservabilityExportPayload)` substituted via `OtlpEventExportSink` without `OtlpTransport` / `RuntimeEvent` on transport seam — gate `test_replaceable_recording_transport_receives_canonical_payload`.

## FRZ evidence (scoped — all OPEN globally)

Primary FRZ-OBS-01..07: W5 spine + correlation field preservation on transport path — contributed, not closed.  
Supporting FRZ-CTR/TYP/PLG/RPL/EXE/GOV/REG: typed transport removes object seam (FRZ-TYP-03, FRZ-CTR-03, FRZ-REG-02/06/09 mechanical gate). Global QUAL-X closure pending.

## Unresolved findings

| ID | Classification |
|----|----------------|
| _(none)_ | IN-SCOPE BLOCKER = **0** |

## Closure record

```text
HARNESS-W5-P0 = CLOSED @ 307a871c059f150a6b744e39135a737399467e88
HARNESS-W5-R1 = CLOSED @ 5a87046ba6b5dc46ffb3693417b4d2bf96a561c5
HARNESS-W5 = CLOSED @ 5a87046ba6b5dc46ffb3693417b4d2bf96a561c5
OBS-EXPORT-TRANSPORT-CONTRACT-D1 = CLOSED @ 5a87046ba6b5dc46ffb3693417b4d2bf96a561c5
NEXT: HARNESS-W6 = CURRENT (roadmap/checklist SSOT); HARNESS-W5-CLOSURE-SYNC docs commit is not W5 implementation evidence.
```

---

Note (EQO-A remediation, as of 2026-11-17): evidence-custody statement only. The record text above is unchanged (append-only note). This note supplies none of the missing facts, adds no acceptance stamp, audit SHA, closure, PASS, verification or independence claim and changes no status; the roadmap remains the status owner. Lines of this record and roadmap rows are cited as they read at `origin/development` `44d1e5d105beb9b62d0a12e693066b0b26c125eb`. Quotations omit the markdown emphasis of the source.

- Status of this record: L3 reads "CLOSED — independent exact-SHA audit accepted"; L5 names the "Audited implementation SHA" `5a87046ba6b5dc46ffb3693417b4d2bf96a561c5`. Apart from L3 and L5, no line of this record contains the word "audit" (case-insensitive), so the record names no auditor session, audit report or audit SHA. Whether such an artefact exists elsewhere is not stated here.
- Roadmap (wording quoted, not asserted here): ledger row L1964 (`HARNESS-W5`) quotes "combined W5 batch A = 106/106; combined W5 batch B = 106/106".
- What this record cites: L116-L117 report "Combined batch A (106 tests)" and "Combined batch B (106 tests)" with 0 failed, and L119 names the log directory `.tmp/session/harness-w5-r1/` (excluded by `.gitignore` line 19). It names no log file.
- Published by this change under `docs/project/maintainers/qualification/iiac_evidence/EQO-A-DBC-HELD/logs/harness-w5-r1/` (byte copies, scan CLEAN, see `docs/project/maintainers/qualification/iiac_evidence/EQO-A-DBC-HELD/EVIDENCE_MANIFEST.md`): `v11-batch-a.log` (2642 bytes, sha256 `464e96b23dc216efbeefd280e27dbe3f9dec7e3b23468097e26b92de7720ea1d`, last line `106 passed, 3 warnings in 32.62s`) and `v12-batch-b.log` (2642 bytes, sha256 `0cc6b83c3e1621837fa7c825f61df72f9943a68959222e40b3173c9fec58fec5`, last line `106 passed, 3 warnings in 33.98s`). The files are UTF-16 console captures; they list no run set of test files (two test files appear only as warning sources in the warnings summary, at `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py` and `tests/unit/runtime/observability/exporters/test_distributed_observability_transport.py`), name no commit and carry no exit code. That they correspond to "batch A" and "batch B" of L116-L117 rests on the file names only.
- Related finding: EQOA-A2-044 (EQO-A Campaign A dossier, PR #589), register row `EDER-F-0073` in `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (as the register reads at the head named above: owner_ref `HARNESS`, owner_status `SINGLE_PROPOSED`; the owner vocabulary is confirmed, the row-level owner is not, and no person is assigned).
- This note does not establish that the published files are the runs behind L116-L117, at which commit they were made, or that an independent audit took place or did not take place. It adds no closure or independence claim.

**Evidence retention (ECS-S3-05, EQOA-A2-044):** the run logs were written under the gitignored `.tmp/` and the logs of the original runs are not retained in the repository. The counts in this record are implementer-reported and cannot be independently verified from retained evidence (C1); no replay is claimed.
