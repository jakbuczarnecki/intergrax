# T-IGX-098-A — EC04-DELTA-02 Package 0 architecture and governance recovery

## Scope

EC04-DELTA-02 Package 0 (R01, R19): remove rejected GCA production delta from commit `23393b4ab` via path-scoped inverse diff on five files; restore `build_registry_projection()` as sole projection materialization; register corrective owner ticket bindings per OD; preserve OTLP/P2C/R6 and historical evidence.

## R19 definition

Reconstructed from the sources named below; it is an inference, not a quoted source definition. Adopted for this ticket by EC orchestrator decision D-S3-2 (2026-12-04), under the Operator delegation recorded by that orchestrator.

R19 is the governance-recovery requirement of EC04-DELTA-02 Package 0:

- (a) corrective owner ticket bindings are registered per operator decision: observability `T-IGX-098-C`, compat/replay `T-IGX-098-B`, W4 `T-IGX-098-D`, EDER `T-IGX-098-E`, strict GCA `T-IGX-097-B`, each with its own write set and approval line (finding AUD-EC04-06);
- (b) the recovery preserves OTLP/P2C/R6 work and historical evidence: commit `5dff31b55` removes only the rejected GCA delta, and the EC04-DELTA-01 run records stay unaltered.

Not part of R19: R01 architecture qualification, GCA strict re-implementation (Package B), any G6/IIAC/FRZ or EQO verdict.

Sources: this ticket (Scope), `ARCHITECTURE_RECOVERY_PACKAGE_0.json`.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package 0)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00

Approval reference: EC04-DELTA-01 consolidated OD registrations (OPERATOR_DECISION_REGISTRATION.md).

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

quality_gate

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

## EC checkpoint — EC-P-07 recorded as no-op (static evidence at `3f24b7bdb`; tests not replayed)

- **Decision:** EC orchestrator D-S3-1 (2026-12-04): no code change, no new ticket.
- **Fix already on `development`:** commit `8eee4fa9d` (Ref `T-IGX-076-A`, checkpoint `EC04-R01-UNBLOCK-01`) removed the `intergrax.runtime.nexus` import named as failing in `EC04-RESUME-06`; `coordination/enterprise-campaign/0003-r01-architecture-recovery-gate/REPORT.md` records the later R01 gate run.
- **Static check:** `memory_provider_admission.py` has no `runtime.nexus` reference; the five Package 0 GCA files show no diff between `4c522ac1d` and `3f24b7bdb`.
- **Pending:** pytest/ruff/`igx_gov ticket` replay on an exact SHA and a distinct-session verifier before `quality_gate`.
- **R19:** defined above; independent exact-SHA audit not run. No G6/IIAC/FRZ claim.

## EC checkpoint — verification replay for quality_gate (executor run; not independent acceptance)

- **Subject:** commit `9d45d98946a4c8c4ed69c0eed12dc3828c553f8c`, tree `912d8dcfec2d028cc89572719191ffbd28b0b352` (merge of `development` @ `938d71c66`, including the `T-IGX-097-B` change to `strict_external_work_authoritative_factory_injection.py`).
- **Pytest (one run):** 122 passed, exit 0: Nexus encapsulation gate 8, plugin ABI gate 6, D4 strict GCA launcher 26, session/memory admission set 69, `test_strict_host_dependency_injection.py` 13. This supersedes the 1 failure recorded in `EC04-RESUME-06`; that RED state was not replayed in this session.
- **Static:** `ruff check` on `memory_provider_admission.py` and the five GCA files passed; `git grep` for the four rejected mechanisms in `intergrax/`, `agents/`, `applications/` returned no match; `git diff --check` of this ticket's change is clean.
- **R19 (a):** `T-IGX-097-B` and `098-B..E` each carry at least one `Approved:` line.
- **Open:** distinct-session verifier replay, R19 independent exact-SHA audit. No G6/IIAC/FRZ or Package 0 close claim.
