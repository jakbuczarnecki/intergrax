# T-IGX-098-C — EC04-DELTA-02 Package A observability (OTLP / P2C / R6)

## Scope

EC04-DELTA-02 Package A (R02–R04). OD-EC-03-05 A: real OTLP SDK transport witness, P2C seven-node contract, R6 sandbox root lifecycle fixes. Owner ticket distinct from T-IGX-097-B GCA scope.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package A)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — OD-EC-03-05 A.

## Write set

```text
intergrax/runtime/observability/exporters/otlp/otlp_transport.py
tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py
tests/unit/runtime/observability/test_otlp_http_transport.py
tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py
tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py
applications/governed_contractor_application/host/strict_production_serving.py
governance/tickets/T-IGX-098-C.md
```

## Checkpoint — EC04-CONTROLLED-FALLBACK-04 (R02–R04)

R02/R04 witness: `test_otlp_transport_adapter.py` local HTTP+gRPC collectors; `LogRecordExportResult.SUCCESS` in `otlp_transport.py`. R03: P2C 7/7. R04: `create_governed_contractor_process_app` factory shutdown oracle.

## Owner checkpoint — EC04-CONTROLLED-FALLBACK-05

- **R02:** loopback hostname no longer forces insecure=True; gRPC collector witness uses explicit http://127.0.0.1:{port} (SDK 1.45.2).
- **R04:** normal startup reopens durable store before manual session.close(); factory shutdown asserts STORE_QUERY_FAILED on contending writer while composition-owned store remains open.
- **R04 residual:** startup-failure path still releases writer lease only after session.close() — product ownership boundary unchanged (no T-IGX-098-C production fix authorized).
## Owner checkpoint — EC04-CONTROLLED-FALLBACK-06 (A)

- **R02:** restored SDK-owned gRPC `endpoint` resolution (removed local scheme strip + explicit `insecure=False` default); HTTP exporter unchanged. Mandatory: `test_otlp_transport_adapter.py` + `test_otlp_http_transport.py` → **32 passed** combined run exit **0**.
- **R04:** `test_factory_shutdown_does_not_close_composition_owned_store` — final `reopen` + `close` after composition owner `session.close()` (post-writer STORE_QUERY_FAILED oracle).
- **R04 residual:** startup-failure automatic lease release not proven (`create_governed_contractor_strict_production_asgi_app` builds before proper lifecycle cleanup boundary); not authorized for product fix in this ticket.
- **R03:** prior P2C **7/7** witness reused (no transport delta invalidation requiring re-run this batch).

## Owner checkpoint — EC04-FINISH-02 (A)

- **R02:** HTTP+gRPC collector witnesses decode protobuf `ExportLogsServiceRequest` (path `/v1/logs`, `service.name`, scope `intergrax.runtime.event_delivery`, body/attrs vs canonical event identities, safe-envelope + forbidden-sentinel negatives); terminal HTTP **400** and gRPC **INVALID_ARGUMENT** → `OtlpTransportError`; bounded unused-port HTTP failure witness; gRPC constructor passes `endpoint` unchanged without forced `insecure=True`. Mandatory: `test_otlp_transport_adapter.py` + `test_otlp_http_transport.py` → **31 passed**, exit **0**.
- **R03:** P2C seven-node `test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` → **7 passed**, exit **0** (re-run this batch; recording transport on `OtlpTransportPort` only).
- **R04:** unchanged / open (no Package A closure).

## Owner checkpoint — EC04-FINISH-03 (A)

- **R02:** collector witnesses inject `TaskProgressPayloadV1.message` forbidden sentinel pre-export and assert absence on decoded protobuf with canonical identity oracles; bounded failure elapsed oracle via `time.monotonic()` (≤3s at `timeout_seconds=0.5`); gRPC SDK constructor `endpoint` unchanged for http/https/bare host with `"insecure" not in kwargs`; typed protobuf helpers (`ExportLogsServiceRequest`, `Iterable[KeyValue]`); HTTP `server_close` on collector teardown. Mandatory: `test_otlp_transport_adapter.py` + `test_otlp_http_transport.py` → **33 passed**, exit **0**.
- **R03:** P2C **7/7** reused @ `bc4a79afd` (no transport delta).
- **R04:** unchanged / open (no Package A closure).

## Owner checkpoint — R02-PILOT-01 (EC04 R02 independent-receipt readiness)

- **Session:** `INTEGRAX | ENTERPRISE CAMPAIGN | OTLP | R02-PILOT-01` @ `2026-12-01T05:38:12Z` → `2026-12-01T05:42:05Z` (UTC).
- **R02:** bounded unused-port HTTP failure witness holds `SO_EXCLUSIVEADDRUSE` bound socket (no listen) through transport configure/export/close (`timeout_seconds=0.5`, `OtlpTransportError`, elapsed ≤3s); prior HTTP+gRPC collector, forbidden-sentinel, fail-closed, and gRPC `insecure` constructor oracles unchanged.
- **Mandatory pytest:** `test_otlp_transport_adapter.py` + `test_otlp_http_transport.py` → **33 passed**, exit **0** (~6.7s post-fix, worktree `ii-w0-c-dev-push`).
- **igx_gov ticket:** superseded by EC04-RESUME-04 closeout (same worktree; `uv` on PATH).
- **R03/R04:** unchanged / open (no Package A closure; no independent R02 acceptance claimed).

## Owner checkpoint — EC04-R03-PILOT-02 (qualification closeout, not independent acceptance)

- **Session:** `INTEGRAX | ENTERPRISE CAMPAIGN | P2C | R03-PILOT-02` @ `2026-12-01T08:03:24+01:00` → `2026-12-01T08:07:50+01:00` (Europe/Warsaw).
- **R03:** P2C seven-node qualification tightened — `in_flight_count()==0` asserted immediately after HTTP response inside active `TestClient` (success: `p2c_01`/`p2c_03`/`p2c_05`; inner failure: `p2c_04`; deny/tenant mismatch: `p2c_02`/`p2c_06`). In-flight occupancy during execution preserved (`p2c_01` inner delegate). Recording `OtlpTransportPort` fixture unchanged; real admission path intact.
- **Mandatory:** `uv run pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py -q` → **7 passed**, exit **0** (~98s); `uv run ruff check` same file → exit **0**; `git diff --check` → exit **0**.
- **Pilot authorization:** OD-DEVOS-DELIVERY-PILOT-02 published on T-IGX-099-A (EC04-R03 architect selection) before implementation.
- **R04 / Package A / G6 / IIAC:** unchanged / open; no independent R03 acceptance claimed.

## Owner checkpoint — EC04-RESUME-04 (R02 independent-receipt readiness, not independent acceptance)

- **Session:** `INTEGRAX | ENTERPRISE CAMPAIGN | OTLP | EC04-RESUME-04` @ `2026-12-01T08:17:45Z` (START_UTC; publication worktree `ii-w0-c-dev-push`).
- **Candidate under test:** `development` @ `6e66435be9d3138f4c0fd79706783faa141b144c` (baseline `b0f10c1809a3ee777b7f391100926cfd5ac007d8`; R02-PILOT-01 `50949a09198f4528f8eab28b3d01eb70c895cf76` on ancestry; no OTLP reimplementation).
- **Checkout isolation:** workspace root `af-w3-ff-02-import-authority` retains foreign long_running dirties; R02 delivery edits only in `ii-w0-c-dev-push`.
- **R02 mandatory pytest:** `test_otlp_transport_adapter.py` + `test_otlp_http_transport.py` → **33 passed**, exit **0** (~3.7s).
- **Scoped gates:** ruff on write-set Python → exit **1** (`I001` on `test_otlp_http_transport.py`, pre-existing; no contract delta authorized); scoped pyright on write-set → **27** pre-existing test typing findings; `git diff --check` → exit **0**.
- **R03:** P2C **7/7** witness reused @ `fd114a9f4` / `bc4a79afd` (P2C not re-run; no transport invalidation).
- **R04 / Package A / G6 / IIAC:** unchanged / open; no independent R02 acceptance claimed.

## Owner checkpoint — EC04-RESUME-05 (R02–R03 qualification gates, not independent acceptance)

- **Session:** `INTEGRAX | ENTERPRISE CAMPAIGN | PRE-FCS | EC04-RESUME-05` @ `2026-12-01T09:22:41Z` → `2026-12-01T09:25:13Z` (UTC; publication worktree `ii-w0-c-dev-push`).
- **Baseline / candidate:** `development` @ `93308b083956f1b5b5843596f1bd7685ae81b70c` (measurement window end `2026-12-01 12:31:07 CET`; workspace root `af-w3-ff-02-import-authority` unchanged — delivery edits only here).
- **R02:** cleared **I001** (ruff) and **27** scoped pyright findings in authorized test modules (typed mocks/`OtlpLogsJsonPayload`, collector handlers, SDK export stubs) — product OTLP unchanged; oracles and test count unchanged.
- **R02 gates:** scoped ruff + pyright on authorized paths → exit **0**; pytest **33 passed**, exit **0** (~2.7s).
- **R03:** fresh P2C `test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` → **7 passed**, exit **0** (~20s).
- **R04 / Package A / G6 / IIAC:** unchanged / open; no independent R02/R03 acceptance claimed.

## Lifecycle state

ready_for_audit

## Operator decision — OD-EC-R04-LIFECYCLE-REPAIR-01 (2026-12-02)

Operator authorization (verbatim; recorded from the current Operator message):

> Zatwierdzam OD-EC-R04-LIFECYCLE-REPAIR-01 dokładnie w przedstawionym zakresie.
>
> Autoryzuję rozszerzenie zakresu T-IGX-098-C o plik:
>
> applications/governed_contractor_application/host/strict_production_serving.py
>
> Celem jest dostarczenie rzeczywistej funkcjonalności automatycznego zwalniania zasobów po błędzie inicjalizacji GCA STRICT, z zachowaniem pierwotnego wyjątku, istniejących zasad własności zasobów oraz poprawnego zachowania podczas normalnego uruchamiania i zamykania aplikacji.
>
> Samodzielnie zarejestruj decyzję zgodnie z obowiązującymi zasadami i opublikuj kolejną specyfikację wykonawczą na development.
>
> Zadanie musi obejmować pełny cykl RED/GREEN, implementację, testy regresyjne, niezależną weryfikację, poprawienie wykrytych błędów oraz autoryzowaną publikację.
>
> Nie zlecaj kolejnych audytów EC-0005. Zachowaj jego ograniczenia formalne i skoncentruj się na dostarczeniu funkcjonalności R04.
>
> Zachowaj wszystkie obowiązkowe bramy jakości i zasady bezpieczeństwa. Po każdej iteracji przedstaw ROADMAP PROGRESS, pokazując rzeczywisty przyrost postępu.

### Effective scope and precedence

The Operator explicitly approves exactly one additional production path in T-IGX-098-C: `applications/governed_contractor_application/host/strict_production_serving.py`. The existing R6 test and ticket paths remain authorized. This prospective extension supersedes only the previously recorded lack of authority to fix R04 automatic startup-failure cleanup in that file. Historical residuals and evidence remain immutable. No extension to shared lifecycle, admission, governance, GCA runtime authority, OTLP, CI, hooks, dependency declarations or other product paths is authorized. The existing operator-batch digest remains N/A; no new plan approval or delegated signature is inferred.

The assigned implementation must prove RED before the production change and GREEN afterward: a ready strict serving session releases its owned durable continuation writer lease on application-initialization failure, without caller-side manual close before the assertion, preserving the original exception and existing lifecycle ownership. Preserve successful startup/shutdown, fail-closed readiness/admission, and externally owned composition resources. Use the existing lifecycle owner and failure-preservation conventions, not a bypass, replacement store, permissive policy or new lifecycle subsystem. Test regressions, correct in-scope review findings and obtain an actual distinct-session candidate-bound verifier PASS before eligible product publication. All binding quality, independent review, security and publication gates remain unchanged.

Publication: existing guarded DIRECT_DEVELOPMENT route under the effective OD-DEVOS-DELIVERY-RESUME-01 and OD-DEVOS-AUTONOMY-01 scope, subject to all applicable gates and current runtime eligibility. The Coordinator records the Operator's actual decision and issues a new File Exchange specification; the Executor implements, verifies, obtains independent evidence and publishes eligible changes. No alternate publisher, no retrospective authorization and no formal EQO/IIAC/G6/Package A closure are granted.

Recording baseline: `6838182811cf40fe891136b8192057c3cfb1a32b` (remote development at decision reconciliation). This is transcription of the direct Operator authorization, not a new approval by the Coordinator or a certification. Existing lifecycle text and previous checkpoints are retained; R04 implementation and acceptance remain open.
## Owner checkpoint — EC-0007 (R04 strict GCA startup lifecycle repair, CP02 GREEN)

- **R04:** strict_production_serving.py — bounded failure cleanup via canonical StrictProductionServingSession.close() on host construction and lifespan-attachment failure; 
aise_primary_with_cleanup_errors preserves startup sentinel when secondary cleanup fails.
- **R6 witnesses:** strengthened 	est_launcher_owned_startup_failure_releases_writer_lease; added 	est_launcher_owned_lifespan_attachment_failure_releases_writer_lease and 	est_launcher_owned_startup_failure_cleanup_failure_preserves_both_errors — pre-finally durable store reopen and competing-writer oracle.
- **Mandatory pytest (executor):** R6 + D4 + P2C → **39 passed**, exit **0** (~24s).
- **Scoped static:** 
uff check (fixed import order) + pyright on production path → **0 errors** on strict_production_serving.py.
- **Open:** CP01 RED commit artifact, fresh-session W4.3 verifier PASS, T13/prepublication gates, Operator D0-3 product publish, immutable REPORT.md — acceptance remains open.

## Documented deviation - R04 CP01 chronological RED (EC D03)

- **Requirement:** OD-EC-R04-LIFECYCLE-REPAIR-01 (above) requires RED before the production change.
- **Fact:** no chronological pre-GREEN RED artifact exists. The EC-0007 REPORT records RED reproduced on baseline production in `ec0007-red-repro` @ `63014862` and states chronological RED `NOT_SATISFIED`.
- **Compensating evidence:** EC-0009 CP01 replay on `6ccbef3afd911194a70c7c769299a6759b9dd867` with `strict_production_serving.py` restored from `80118c8c`: 2 failed on assertions, `pytest.main` return code 1; the same nodes pass on the untouched candidate; the distinct verifier session obtained the same result.
- **Disposition:** accepted as a documented deviation (campaign decision D03, confirmed by the EC orchestrator under Operator delegation, 2026-12-04). No code change. No G6, IIAC, FRZ or Package A closure.
- **EC-0009 acceptance state:** `file_exchange_accept.py` on `origin/development` @ `3f24b7bdbba173e84004735a81b23fd6ae892cbd` returned exit 2, `OPEN: CI_MISSING:File Exchange,POST_GATE_PENDING:file-exchange-report-publication-governance,PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`. EC-0009 is not recorded as accepted; R04 acceptance continues in successor File Exchange tasks.

## Operator decision (delegated) - EC S4 Phase B (2026-12-04)

Recorded by the S4 stream from the Enterprise Campaign orchestrator `local_cf58ff93-5d16-4a1a-a7f5-e05275945c7c` (operator delegated to EC orchestrator, Operator chat 2026-12-04; relayed, not verbatim): D-S4-2 scoped G6 audit commission, IIAC applicability judged by the auditor; D-S4-3 this ticket moves to `ready_for_audit`.

## Independent audit commission - R02 and R03 (EC-P-16)

- **Commissioned by:** EC orchestrator (commissioning only; no verdict is claimed here).
- **Auditor:** a new chat started by the Operator, role `independent-quality-auditor` (`agent-env/rules/intergrax-independent-audit.md`, `docs/project/technical/devos/INDEPENDENT-REVIEW-HANDOFF.md`). Not an implementer, tester, reviewer or verifier of the subject, not the S4 or orchestrator session, not a sub-agent of those.
- **Exact SHA / tree:** `3f24b7bdbba173e84004735a81b23fd6ae892cbd` / `2e79c9ba4c8f0b11914236ec1f3202d91f1d53f2` (push Regression gate run 47370371311: success). If the audited paths drift, the auditor records it and re-runs on the new SHA.
- **Method:** detached worktree at the exact SHA (`/igx-worktree`), no product edits, real exit codes, one pytest process at a time.
- **Output:** verdict PASS / PASS-SCOPED / FAIL with findings, auditor-owned record under `docs/project/maintainers/qualification/`. The auditor states whether IIAC (`IIAC-2026-11-05.1`, IN_FORCE) requires a manifest for this scope.
- **No promotion:** no ARCH-FREEZE, EQO, PROD-Q-R1 or global certification effect.
- **Scope R02:** real OTLP SDK transport witness (HTTP and gRPC collectors, protobuf decode, forbidden-sentinel absence, fail-closed errors, bounded failure, gRPC endpoint passed without forced `insecure`).
- **Scope R03:** P2C seven-node contract (`in_flight_count()==0` after response, occupancy during execution, deny and tenant mismatch).
- **Paths:** `intergrax/runtime/observability/exporters/otlp/otlp_transport.py`; `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py`; `tests/unit/runtime/observability/test_otlp_http_transport.py`; `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`.
- **Claims to replay:** OTLP pair 33 passed; P2C 7 passed; scoped ruff and pyright exit 0 (EC04-RESUME-05).
- **Excluded:** R04 and Package A closure. Delivery pilot sessions above are not independent receipts.
