# EC04 requirements R01-R20: source record

Literal text of the requirement definitions, in the original Polish. Source: the Operator prompt "EC-ACCELERATION-04 strict contract recovery" (2026-11-28), local Cursor session `4cf3956d-bdb5-4c0f-9168-0209d0f1b438`, SHA-256 of the transcript's first line `4a7c6505fad774e1639836e30acb5c7b5a3f5c4e4ac45af524ed9810da954415`. Recovered 2026-12-07.

This record is a historical source kept for provenance. Which of its elements bind the product is decided only by the [requirement trace](../../ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md#ec04-requirements). Wording about how work is organised, approved or published has no procedural force. The [product roadmap](../../ENTERPRISE_CAMPAIGN_ROADMAP.md) is the entry point.

## EC04-R01 — Candidate preservation
Source: poprzedni EC04 execution report oraz canonical governance.
Behavior:
Zachowaj istniejący lokalny diff, rozdzielając OTLP, GCA, test changes, unauthorized scope i unrelated workspace changes.
Acceptance oracle:
- zachowany checkpoint;
- exact changed-path inventory;
- brak utraty obcych zmian;
- brak publikacji obecnego niekwalifikującego GCA diffu.
Negative oracle:
GCA smoke uzyskany z production_mode=False pozostaje:
`INVALIDATED_STRICT_POSTURE_VIOLATION`

## EC04-R02 — Real OTLP SDK transport
Source: EC03_ROOT/OPERATOR_DECISION_PACKET.md, OD-EC-03-05.
Behavior:
Produkcja wykorzystuje aktualny kontrakt locked OpenTelemetry SDK, zachowując istniejący OtlpTransportPort.
Acceptance oracle:
- actual SDK export;
- correct LogRecord/ReadableLogRecord mapping;
- real serialization;
- successful collector response;
- explicit SDK export result;
- resource/scope/attribute preservation;
- correct timeout units;
- flush-before-close;
- idempotent close.
Negative oracle:
Rejected export i transport exception nie mogą skutkować fałszywym PASS ani silent event loss.

## EC04-R03 — P2C admission continuity
Source:
`tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`
Behavior:
OTLP event delivery nie blokuje prawidłowych admission executions.
Acceptance oracle:
Pełne istniejące P2C qualification: 7/7 PASS.
Negative oracle:
Zachowane fail-closed, identity, authorization i ownership-release assertions.

## EC04-R04 — R6 lifecycle
Source:
`tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`
Behavior:
Qualification fixture dostarcza istniejącą, prawidłową konfigurację OTLP.
Acceptance oracle:
4/4 istniejące R6 contracts PASS.
Negative oracle:
Production missing-endpoint refusal pozostaje aktywny.

## EC04-R05 — STRICT GCA runtime composition
Source: T-IGX-097-B, OD-EC-02-01.
Behavior:
Rzeczywisty external-contractor agent materializuje runtime przez kanoniczną konfigurację hosta.
Acceptance oracle:
- production_mode=True;
- exact application environment;
- exact dependency concurrency admission;
- actual application composition;
- actual agent registry;
- canonical governance service/boundary;
- brak LAB fallback.
Negative oracle:
Brak wymaganej strict composition lub dependency authority powoduje odmowę wykonania.

## EC04-R06 — GCA policy and identity provenance
Source: T-IGX-097-B, OD-EC-02-01.
Behavior:
Host-admitted policy, authenticated identity i revision-bound serving authority pozostają spójne przez runtime materialization.
Acceptance oracle:
- rzeczywisty policy bundle ID;
- zgodne revision/digest;
- policy decision provenance;
- actual tenant/principal;
- task/run/execution/attempt continuity;
- revision/artifact binding.
Negative oracle:
Missing lub mismatched authority nie może zostać zastąpione syntetycznym policy_bundle_id.

## EC04-R07 — GCA durable authority and ownership
Source: T-IGX-097-B.
Behavior:
Rzeczywisty agent wykorzystuje istniejące host-owned durable ports i stores.
Acceptance oracle:
- same-instance artifact-authorized agent;
- same sanctioned operation port;
- durable provider invocation authority;
- execution/receipt/bundle/continuation ownership;
- właściwy cleanup.
Negative oracle:
Brak zastępowania durable stores lokalnymi in-memory substitutes.

## EC04-R08 — Actual GCA behavior
Source:
`applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`
Behavior:
Rzeczywisty authenticated GCA wykonuje external_contractor.adapt w STRICT.
Acceptance oracle:
- health 200;
- actual agent listing;
- completed external_contractor.adapt;
- GCA smoke 3/3;
- explicit STRICT posture witness.
Negative oracle:
3/3 PASS z production_mode=False jest nieważne.

## EC04-R09 — Adjacent authority preservation
Source: T-IGX-097-B i canonical boundary gates.
Acceptance oracle:
- affected D4 PASS;
- affected AC3 PASS;
- missing/mismatched revision controls PASS;
- affected tier-boundary tests PASS;
- brak osłabienia wcześniejszych assertions.

## EC04-R10 — COMPAT-X exact membership settlement
Source:
EC03_ROOT/COMPAT_EXACT_DELTA.json oraz OD-EC-02-02.
Behavior:
Rozliczenie trzech nowych heuristic hits oraz jednego dodatkowego removed candidate.
Acceptance oracle:
- exact authorized membership;
- preserved classifier logic;
- existing COMPAT-X gates PASS;
- negative controls wykrywające extra path, hidden removal i balanced substitution.
Negative oracle:
Nie zmieniaj baseline ani classification heuristics w celu uzyskania PASS.

## EC04-R11 — REPLAY-X exact owner disposition
Source:
EC03_ROOT/REPLAY_UNSCOPED_PATHS.jsonl oraz PLAN_T-IGX-066-A.
Behavior:
Rozliczenie zatwierdzonych 26 production paths wyłącznie na podstawie owner provenance i ważnych witnesses.
Acceptance oracle:
- exact path membership;
- owner-ticket binding;
- valid regression evidence;
- mechanical exit contract PASS;
- actual counters recomputed;
- preserved DUP-X pin.
Negative oracle:
Nie kwalifikuj ścieżek z RED lub missing witnesses.
Nie rozszerzaj zakresu na nowe production deltas bez wymaganej autoryzacji.

## EC04-R12 — REPLAY-X stale row correction
Source: EC03_ROOT/REPLAY_SUMMARY.json.
Behavior:
Usuń wyłącznie autoryzowany stale scoped row:
`intergrax/runtime/__init__.py`
Acceptance oracle:
- potwierdzone byte-identical blobs;
- usunięta dokładnie jedna wskazana pozycja;
- zachowane pozostałe records;
- unchanged mechanical assertions.

## EC04-R13 — W4 actual owner delivery
Source:
EC03_ROOT/W4_186_ACCOUNTING.jsonl, OD-EC-02-03.
Behavior:
Wykonanie konkretnych autoryzowanych factual documentation corrections.
Acceptance oracle:
- 186 exact finding IDs;
- zachowane 34 wcześniejsze korekty/dyspozycje;
- wykorzystane 77 wcześniejszych obligation patches;
- rzeczywiście dostarczone autoryzowane korekty spośród 57 wcześniejszych missing-authorization records;
- exact blockers dla niedostępnego zakresu;
- brak nieautoryzowanych wyjątków i zmian BLOCKS.

## EC04-R14 — EDER steward application
Source:
EC03_ROOT/EDER_E02_PROPOSED_DELTA.jsonl, OD-EC-03-04.
Behavior:
Zastosowanie autoryzowanych DP-02-safe measured fields do jednego kanonicznego register.
Acceptance oracle:
- 1073 unique reg_id;
- verified before-values;
- deterministic after-values;
- reconciliation.json zgodny z register;
- independently reviewable delta.
Negative oracle:
Zero nieautoryzowanych zmian owner/person, impact, exception, lifecycle i meta-link holds.

## EC04-R15 — Risk-based evidence reuse
Source:
EQO_INTEGRATED_REQUALIFICATION_PLAN.md i IGX-SDD evidence reuse contract.
Behavior:
Zachowaj ważne historyczne dowody, rozliczając wpływ nowych zmian.
Acceptance oracle:
Każdy wykorzystany dowód ma disposition:
- REUSED;
- INVALIDATED;
- REEXECUTED;
- REVALIDATION_REQUIRED.
REUSED wymaga zgodności oracle identity, kodu, zależności, konfiguracji, środowiska, test inputs, provenance i qualification policy.
Brak pewności oznacza revalidation.

## EC04-R16 — Campaign C qualification
Source: EQO Campaign C canonical plan.
Acceptance oracle:
- 18/18 certification layers rozliczonych;
- rzeczywista klasyfikacja change-impact;
- autoryzowane targeted replays wykonane;
- FULL_REQUAL_REQUIRED zachowane tam, gdzie wymagane;
- formalne PT-Q gates pozostają u właściwego właściciela.

## EC04-R17 — W2/W3 closure readiness
Source: canonical WBS oraz B-1 plan.
Acceptance oracle:
- 13 W2 tasks;
- 12 W3 workstreams;
- 51 B-1 findings;
- DES/EXE/EVD/DIS/AUD/COR/DRV/CLS;
- rzeczywiste evidence albo exact blocker dla każdego elementu;
- acceptance artifacts zgodne z literalnymi kryteriami.

## EC04-R18 — Canonical roadmap accounting
Source: EQO_MASTER_COMPLETION_WBS.json.
Acceptance oracle:
- dokładnie 151 task IDs;
- exact dependencies;
- C01–C25 matrix;
- brak fikcyjnych status promotions;
- rozliczenie zmian względem poprzedniego checkpointu.

## EC04-R19 — Governance and publication
Source: existing DevOS governance i applicable owner tickets.
Acceptance oracle:
- authorized write-set;
- applicable approved plan digest;
- required gates;
- actual commit;
- correct Ref trailers;
- push do origin/development;
- verified remote SHA;
- preserved candidate ancestry.
Negative oracle:
Zero force push, gate bypass, self-approval i self-certification.

## EC04-R20 — Evidence and delivery measurements
Source: IGX-SDD EVC/DMC.
Acceptance oracle:
Jeden skonsolidowany raport zawierający wyniki wszystkich 20 requirements, rzeczywiste gate results, residuals, measurement sources oraz complete delivery_metrics.
Brakujące pomiary pozostają jawnie UNAVAILABLE.
