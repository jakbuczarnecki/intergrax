# T-IGX-098-A — EC04-DELTA-02 Package 0 architecture and governance recovery

## Scope

EC04-DELTA-02 Package 0 (R01, R19): remove rejected GCA production delta from commit `23393b4ab` via path-scoped inverse diff on five files; restore `build_registry_projection()` as sole projection materialization; register corrective owner ticket bindings per OD; preserve OTLP/P2C/R6 and historical evidence.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package 0)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — EC04-DELTA-01 consolidated OD registrations (OPERATOR_DECISION_REGISTRATION.md).

## Write set

```text
agents/external_contractor_adapter/external_contractor_adapter_agent.py
agents/external_contractor_adapter/strict_host_dependency_injection.py
applications/governed_contractor_application/host/factory.py
applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py
applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py
governance/tickets/T-IGX-097-B.md
governance/tickets/T-IGX-098-A.md
governance/tickets/T-IGX-098-B.md
governance/tickets/T-IGX-098-C.md
governance/tickets/T-IGX-098-D.md
governance/tickets/T-IGX-098-E.md
docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/**
intergrax/applications/_shared/memory_provider_admission.py
```

## Operator signing delegation (write-set expansion, R01)

Commission date: 2026-12-04 (Europe/Warsaw), operator chat with the ARCH-FREEZE orchestrator, 2026-12-04T17:32+01:00.

Prior operator decision on T-IGX-098-A (question and answer verbatim, Polish):

> Zatwierdzasz rozszerzenie zakresu T-IGX-098-A o `memory_provider_admission.py`?

> Tak, zatwierdzam

English rendering: "Do you approve extending the scope of T-IGX-098-A with `memory_provider_admission.py`?" - "Yes, I approve".

Designated session: a fresh, independent signing session (local_53a6111a-3335-4833-b9c5-ee6082e87e39) started by the
ARCH-FREEZE orchestrator. Scope: record the already granted approval of adding
`intergrax/applications/_shared/memory_provider_admission.py` to the write set, so that R01 can remove the production
nexus import reported in the EC04-RESUME-06 checkpoint. Expires upon recording this decision. Assurance:
`process_enforced`.

## Write-set expansion approval (R01)

Write-set expansion approved: operator-delegate @ 2026-12-04T17:34:30+01:00
Delegation: governance/tickets/T-IGX-098-A.md@96bd2e9be6f7df51b4fc67b1ae71d243c2cafeda
Delegate session: local_53a6111a-3335-4833-b9c5-ee6082e87e39
Decisions: add intergrax/applications/_shared/memory_provider_admission.py to the write set (operator: "Tak, zatwierdzam", 2026-12-04T17:32+01:00). No new test file approved; proof is the existing test tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py.

R-2 attestation supplied by the designated session (local_53a6111a-3335-4833-b9c5-ee6082e87e39):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Adjacent tier-boundary regressions on restored GCA paths; `uv run ruff check` on write set; `git diff --check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

GCA STRICT re-implementation (Package B); OTLP transport (Package A); COMPAT/REPLAY/W4/EDER execution batches.

## Lifecycle state

in_progress

## Checkpoint

- EC04-DELTA-02 Package 0: inverse diff parent `7c9b1eb5` for five GCA files; GCA residual OPEN; AUD-EC04-06 process finding — nominal T-IGX-097-B write-set split to T-IGX-098-B/C/D/E.

## Owner checkpoint — EC04-RESUME-06 (R01 architecture recovery qualification; not independent acceptance)

- **Session:** `INTEGRAX | ENTERPRISE CAMPAIGN | PRE-FCS | EC04-RESUME-06` @ `2026-12-01T09:39:59Z` (START_UTC; publication worktree `ii-w0-c-dev-push`).
- **Recovery evidence:** `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/ARCHITECTURE_RECOVERY_PACKAGE_0.json`; corrective commit `5dff31b5558b77c74af5a8a49c4b8345351ce8d4` (on `development` ancestry @ `0813df985a11eb7f199bf340b7d5ad56b161fcc8`; baseline verified; no production reimplementation).
- **Rejected candidate:** `23393b4ab5af0142fa60da58946b39273de84395` (parent `7c9b1eb5f28ed891e6eab8c05f5a49f01fb630a1` confirmed).
- **Architecture disposition:** four removed mechanisms absent in production `.py` @ `5dff31b` and `HEAD`; `build_registry_projection` sole materialization in `strict_sanctioned_external_work_registry_projection.py`.
- **Mandatory pytest (scoped):** `test_ebh_4_r1_nexus_encapsulation_gate.py` + `test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py` → **13 passed**, **1 failed** (exit **1**): `test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero` → `intergrax/applications/_shared/memory_provider_admission.py` (pre-existing; out of Package 0 write set; not repaired in-session).
- **Adjacent D4:** `test_prod_q_r1_r7_d4_strict_production_gca_launcher.py` → **26 passed**, exit **0** (~5.6s).
- **Scoped gates:** ruff on five GCA production paths → exit **0**; `git diff --check` → exit **0**; `uv` @ `C:/Users/XPS/.local/bin/uv.exe` (session PATH for subprocess).
- **R19 / G6 / IIAC / Package 0 formal close:** unchanged / open; no independent R01 acceptance claimed.