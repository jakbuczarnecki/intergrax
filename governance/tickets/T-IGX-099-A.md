# T-IGX-099-A | IGX-SDD functional delivery and qualification

## Scope

Delivery DevOS only. Prepare the digest-bound plan, then implement K1–K5 subject to approval. Independent empirical qualification precedes rollout. The baseline, exact owner paths, requirements R01–R12, publication modes, measurement rules and recovery criteria are in the plan.

## Plan digest

Plan digest: 059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020

Plan: governance/tickets/plans/PLAN_T-IGX-099-A.md

## Approved

Approved: operator-delegate @ 2026-11-29T14:45:49+01:00
Delegation: governance/tickets/T-IGX-099-A.md@b8c97c3083cda0af9ec1072e5ea029b112bfbc70

## Operator signing delegation

Commission date: 2026-11-29 (Europe/Warsaw), operator chat.

> Wyznaczam nową, niezależną sesję wyłącznie do podpisania w moim imieniu już udzielonej zgody na T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`. Mandat wygasa po zapisaniu tej decyzji.

Prior operator decision (verbatim):

> Zatwierdzam plan T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`.

Designated session: `/root/sdd_plan_signer` (fresh independent signing session). Scope: record the already granted approval of the exact plan digest above. Expires: “po zapisaniu tej decyzji” (upon recording this decision). Assurance: `process_enforced`.

R-2 attestation supplied by the designated session:

> I am a newly started Codex agent session, dedicated solely to recording the Operator’s previously granted approval of the T-IGX-099-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Test contract

K0 checks the plan digest, pre-plan lifecycle and strict ticket validation, owner diff and applicable pre-push gates. The implementation, independent paired trials and rollout use the test contract in the plan.

## Out of scope

Domain implementations, production configuration, external owner decisions, protection changes, weakening existing gates and certification by the implementer.

## Lifecycle state

plan_approved

## Checkpoint

K0 published digest-bound plan and ticket. K1 delivery controls (R01–R02) landed on development. K2 session ledger semantics (R03–R04) qualified in `test_sdd_delivery.py`. K3 evidence and scope gates (R05–R06) qualified in `sdd_evidence.py`. K4 publication binding (R07–R08) on push, publisher and stop hook. K5 EVC/DMC (R09): trial disposition, ledger-interval DMC, digest-persisted reports under `.tmp/session/sdd/`, `sdd report` finalize. K6 recovery: publication-only enrollment ownership transfer (`OWNERSHIP_TRANSFER` marker, `transfer-enrollment` CLI, Cursor prompt hook) qualified in `test_sdd_cursor_stop.py` for SDD-K6-CANARY-02 closeout without historical conversation reopen. K6 independent qualification and K7 rollout remain pending.

## K6 ownership transfer authorization

Authorized: operator @ 2026-11-30 (Europe/Warsaw), Cursor session `INTEGRAX | DEVOS | SDD | K6 | AUTONOMOUS RECOVERY AND FINAL CLOSEOUT` in workspace `D:\Projekty\intergrax`.

Scope: bind the current Cursor conversation to the completed SDD-K6-CANARY-02 continuation ledger at revision 7 in `k6-CANARY-CONT` for publication-only closeout. Preserve ledger revision history, contract digest, publication base `1b244609656843b48ba42d923a3c13b6d20203c6`, candidate `1cb1a167a505199ddc49f2feda712fc6eb9d4445`, and witnesses. No additional implementation under the Canary contract.

## Operator decision — OD-SDD-CONTROLLED-FALLBACK-01 (2026-11-30)

Decision recorded from the operator's explicit acceptance in the orchestration conversation. This is a scope-limited release of the roadmap suspension, not a new plan approval, delegated signature, independent verdict, or qualification waiver.

Operator authorization (verbatim):

> Wznowienie roadmap **Arch-Freeze**, **Enterprise Campaign**, **Adaptive Harness Evolution**, **Integrax Intelligence** w kanonicznym **DevOS / Cursor Direct Execution** z istniejącymi kontraktami architektonicznymi i pomiarami z kontekstu SDD.
>
> **Rozdzielenie**: rozwój funkcjonalny Integrax vs. kwalifikacja silnika **IGX-SDD** (SDD może być otwarte bez blokowania autoryzowanych pakietów funkcjonalnych).
>
> Brak **K7**, obejścia enrollmentów, osłabienia bram, nieautoryzowanych publikacji i pomijania **niezależnej akceptacji**.

### Effective scope and precedence

Once this decision record is published on trusted origin/development, the four named roadmaps may resume independent, already-authorized functional batches via their existing canonical DevOS / Cursor Direct Execution route. This decision supersedes only the blanket roadmap suspension in PLAN_T-IGX-099-A.md for those batches. The approved parent plan and digest remain unchanged. The earlier conditional SDD pilot authorization is not activated by this decision. K6 remains OPEN; K7 is NOT_AUTHORIZED.

Use architect-owned FSC, EXC, RCC, residual-driven deltas and proportional EVC/DMC as planning/reporting disciplines. Supply complete executable instructions, canonical ticket and pinned plan/delta references, exact write scope, tasks, dependencies, tests and the existing authorized publication route. The references alone do not authorize execution. For fallback batches do not emit DELIVERY_METHOD: IGX-SDD v0.2 or invoke SDD preflight/advance as if the corrected engine were qualified. Preserve every existing required or active enrollment and its publication controls; if these preclude fallback, report that exact residual and select other eligible work. No migration, ownership transfer, or removal of a required marker is authorized here.

DIRECT_DEVELOPMENT continues to require normal guarded development push; AUTHORIZED_INTEGRATION continues to require its existing trusted authorization and publisher, including any existing draft PR restriction. No new publication route or PR #815 mutation is authorized by this decision. Domain-specific scope, approval, external dependencies, independent acceptance and formal review requirements remain binding. Each domain architect resolves its current canonical register, ticket, plan and last independent verdict before issuing the maximal ready batch. Report actual accepted requirements/hour and delivery cost; no performance claim without comparable evidence.

### Qualification residuals

CONT publication and automatic continuation are reported by the executor; independent evidence acceptance remains pending. CANCEL oracle FAIL (reported followup to B; binding cancelled; B not implemented). Preserve both trials, ledgers and evidence, including .tmp/session/SDD-K6-CANARY-02/k6_cancel_reconciliation.json. No new live SDD enrollment or engine-driven domain pilot is authorized by this fallback. Further SDD qualification requires its own applicable authorized plan/ticket and independent review, separate from feature delivery. No K6 GO, K7 activation, retrospective certification, or gate waiver.

Recording baseline: dda4db140a4fccc04422d4dc90d84e7d9e45bdf7. Ticket lifecycle remains plan_approved. This record does not close T-IGX-099-A.

## Operator decision — OD-DEVOS-DELIVERY-SIMPLIFICATION-01 (2026-11-30)

Operator authorization (verbatim):

> Zatwierdzam OD-DEVOS-DELIVERY-SIMPLIFICATION-01.
>
> Autoryzuję konsolidację i uproszczenie istniejącego DevOS, wycofanie dodatkowych obowiązków metodycznych FSC/EXC/EVC/RCC/Delta/DMC w kontrolowanym profilu dostarczania oraz zastąpienie ich istniejącymi mechanizmami DevOS i minimalną automatyczną telemetrią.
>
> Autoryzuję przygotowanie odpowiednich zmian kanonicznych, wykorzystanie istniejących komponentów i implementację wyłącznie brakujących mechanizmów.
>
> Wszystkie obowiązkowe bramy jakości, uprawnienia, kontrola zakresu, niezależna akceptacja, istniejące wymagania enrollmentów i bezpieczeństwo publikacji pozostają zachowane.
>
> Nie autoryzuję rozbudowy silnika SDD, aktywacji K7 ani tworzenia kolejnego frameworka bez wykazanej konieczności.
>
> Pierwszym kryterium skuteczności będzie ukończenie rzeczywistego wymagania Enterprise Campaign R02.

### Effective scope and precedence

Upon guarded publication on trusted origin/development, this decision supersedes the additional FSC/EXC/EVC/RCC/Delta/DMC planning/reporting obligations in OD-SDD-CONTROLLED-FALLBACK-01 for the simplified direct delivery profile only. Existing approved tickets/plans or approved batches, domain-native acceptance oracles, required evidence, freshness, mandatory gates, independent review, lifecycle, scope, role and publication rules remain binding. The canonical skill defines the simplified procedure. Existing domain-specific records and required evidence are not removed or renamed.

The first controlled pilot is EC04 R02 under its existing T-IGX-098-C authority. This decision does not enlarge that write set, grant a new domain approval, accept R02, authorize G6/IIAC/FRZ, or release other paused work. All four roadmap sessions remain paused except for the expressly dispatched R02 pilot after publication. Any later expansion requires an actual pilot result and applicable authority. No required/active enrollment changes, no live SDD activation, no K6 GO, no K7, no change to the approved T-IGX-099-A plan/digest or lifecycle. Prior decisions and qualification evidence remain historical records. No new framework, publisher or gate exemption.

Recording baseline: d20a3eac1616115878421b658006b0d9433dd035. This decision records the Operator's direct authorization, not a delegated signature or independent verdict. The initial change is limited to this ticket, the canonical skill and the DevOS documentation hub; no SDD engine change. Existing guarded publication and mandatory validation apply.

## Operator decision — OD-DEVOS-DELIVERY-PILOT-02 (2026-12-01)

Operator authorization (verbatim):

> Zatwierdzam OD-DEVOS-DELIVERY-PILOT-02. Autoryzuję rozszerzenie uproszczonego procesu DevOS na jedno kolejne, już autoryzowane wymaganie funkcjonalne, wybrane przez architekta. Zachowujemy wszystkie obowiązkowe bramy jakości i niezależną akceptację. Wcześniejsze blokady CI pozostają jawne i nie stanowią podstawy do pomijania obowiązkowych kontroli. Nie autoryzuję dalszej rozbudowy SDD ani generalnego wznowienia czterech roadmap.

### Effective scope and precedence

Architect-selected functional requirement for this pilot extension: **EC04-R03** (HTTP → colocated execution admission continuity and immediate physical reservation release after request completion, success or failure), under existing T-IGX-098-C authority and OD-EC-03-05 A.

This decision extends only the controlled DevOS simplification pilot begun under OD-DEVOS-DELIVERY-SIMPLIFICATION-01 (EC04 R02). It does not amend the approved T-IGX-099-A plan, its digest, ticket lifecycle (`plan_approved`), SDD engine scope, K6/K7 posture, four-roadmap suspension except for this single dispatched R03 qualification batch, write sets of other tickets, independent acceptance, G6/IIAC certification, or mandatory quality gates. Prior CI residuals (IIAC, EVOL-X, NumPy consistency) remain explicit and are not grounds to bypass required controls.

Publication: record on trusted origin/development via existing guarded DIRECT_DEVELOPMENT push before R03 implementation begins. No new enrollment, publisher route, or gate exemption.

Recording baseline: b92ab716012377e722bb721698c9f198e9493ee3. Session: `INTEGRAX | ENTERPRISE CAMPAIGN | P2C | R03-PILOT-02`.

## Operator decision — OD-DEVOS-DELIVERY-RESUME-01 (2026-12-01)

Operator authorization (verbatim):

> Zatwierdzam OD-DEVOS-DELIVERY-RESUME-01. Autoryzuję wznowienie czterech roadmap: Arch-Freeze, Enterprise Campaign, Integrax Intelligence oraz Adaptive Harness Evolution, w uproszczonym profilu DevOS. Priorytetem jest maksymalne tempo dostarczania i zamykania rzeczywistych funkcjonalności. Zachowujemy wszystkie obowiązkowe bramy jakości, istniejące autoryzacje, enrollmenty, niezależną certyfikację oraz bezpieczeństwo publikacji. Nie autoryzuję dalszej rozbudowy SDD, aktywacji K7 ani obchodzenia kontroli. Autoryzuję czterogodzinny okres pomiarowy dla każdej roadmapy.

### Effective scope and precedence

Upon guarded publication on trusted origin/development, this decision supersedes only the limitation in OD-DEVOS-DELIVERY-SIMPLIFICATION-01 that restricted resumption of the four named roadmaps to the R02/R03 pilots, including prior canonical skill and DevOS documentation records that paused broader roadmap work. All other provisions of OD-DEVOS-DELIVERY-SIMPLIFICATION-01 and existing security constraints remain binding.

Resumption applies solely to existing, already-authorized domain work. No new SDD enrollments, no K6 GO, no K7 activation, no write-set expansion, and no waivers of mandatory gates. Formal acceptance of R02/R03 remains open; known CI blockers remain explicit and unresolved by this record.

Each of the four roadmaps starts its own four-hour measurement period only after this decision record is verified on trusted origin/development. The approved parent plan and digest, ticket lifecycle state, SDD engine, and canonical skill definitions remain unchanged except where this record explicitly supersedes the R02/R03-only resume cap above. No delegated signature, independent verdict, qualification waiver, or K7 authorization is implied.

Recording baseline: fd114a9f4b14a93c8dbc5f17e1ed7a5da7d5150a. This decision records the Operator's direct authorization. This record does not close T-IGX-099-A.

## Operator decision — OD-DEVOS-DEPENDENCY-RECOVERY-01 (2026-12-01)

Operator authorization (verbatim):

> Zatwierdzam OD-DEVOS-DEPENDENCY-RECOVERY-01. Autoryzuję przywrócenie wyłącznie pięciu deklaracji zależności NumPy, PyTorch i FastMCP w głównym pyproject.toml do stanu sprzed PR-ów #816, #817 i #818, zgodnego z istniejącym uv.lock. Autoryzuję niezbędny zapis tej decyzji i właściwego ticketu, obowiązkową walidację, commit oraz guarded push na development, a następnie publikację istniejącej decyzji OD-DEVOS-DELIVERY-RESUME-01. Nie autoryzuję aktualizacji pozostałych zależności, zmian SDD ani obchodzenia jakichkolwiek bram jakości.

### Effective scope and precedence

Limited dependency-declaration recovery only. Restore exactly five pins/ranges in the root pyproject.toml (NumPy, PyTorch twice, FastMCP twice) to match the existing uv.lock without regenerating the lockfile or updating transitive dependencies. SDD engine implementation, plan digest, ticket lifecycle, and mandatory quality gates remain unchanged. This record is outside SDD engine scope; it does not amend the approved T-IGX-099-A plan, activate K7, or waive independent review.

Reference restoration commit for declarations: 6d51fa2df6c48062f5ef680cd2dd99c59c5fe402. Expected post-correction pyproject.toml blob: 35cb13972ac3e97b44d49034938748082b316e28. Expected unchanged uv.lock blob: bde0efa0058bc7e70ee60afbd655bd9b1c3f8d5.

Publication: guarded DIRECT_DEVELOPMENT push on development after mandatory validation, including publication of the already-committed OD-DEVOS-DELIVERY-RESUME-01 record (41a35a9089bac1d2bc103eb02deac8049ec44574) when gates permit joint publication.

Recording baseline: local HEAD at ticket/authorship time 41a35a9089bac1d2bc103eb02deac8049ec44574; remote origin/development at d114a9f4b14a93c8dbc5f17e1ed7a5da7d5150a. Session: INTEGRAX | DEVOS | DEPENDENCY-RECOVERY-01. This decision records the Operator's direct authorization, not a delegated signature or independent verdict.
## Operator decision — OD-DEVOS-AUTONOMY-01 (2026-12-01)

### Accepted proposal (operator-approved scope)

The following scope was presented to the Operator and accepted by the verbatim reply below. It is the accepted proposal, not an Operator-written policy line.

- ChatGPT independently takes architectural, execution and receipt decisions within approved roadmaps.
- ChatGPT independently prepares technical authorizations, reconciles dependencies and organizes publication.
- Mandatory independent certifications are delegated to entitled agents without engaging the Operator on every occasion, with role separation preserved.
- Cursor autonomously implements, tests and publishes changes.
- The Operator decides only on material scope change, risk or security-policy decisions.

Operator authorization (verbatim):

> Akceptuję.

### Effective scope and precedence

Upon guarded publication on trusted origin/development, this decision grants a **standing autonomy mandate** for routine DevOS orchestration and certification **organization** within the bounds of existing approvals. It supplements **OD-DEVOS-DELIVERY-RESUME-01** and the simplified direct-delivery profile in the canonical DevOS skill; it does not amend the approved T-IGX-099-A plan or digest, ticket lifecycle (`plan_approved`), SDD engine scope, K6/K7 posture, material governance paths, IIAC validators, hooks, CI, branch protection, or domain-specific write sets.

The standing mandate applies only to work already authorized under the four named roadmaps (Arch-Freeze, Enterprise Campaign, Integrax Intelligence, Adaptive Harness Evolution) and other batches that already carry applicable ticket/plan authority. The orchestrator may transcribe commissions, prepare plans for approval when authority already exists, execute guarded publication, and **dispatch** separate certification or audit sessions under IIAC Amendment 01 R-1..R-6 and the **OD-DEVOS-AUTONOMY-01** extension in that amendment — without asking the Operator to restate routine consent formulas.

**Still Operator-only or external:** material scope or security-policy change; new plan digest approval where no prior approval exists; expansion of product write sets, enrollments, publishers or gate exceptions; K6 GO / K7 activation; retrospective legalization of unauthorized publication; any attempt to substitute a signature for a failed or missing independent control outcome; formal G6 / IIAC PASS / FRZ closure claims by the implementer or orchestrator session.

Each mandatory **independent certification or audit** must still be **performed** in a **separate, dedicated session** meeting R-2 and R-3. The standing mandate authorizes the orchestrator to **commission** such sessions, not to perform or attest them in the implementation session.

### Technical delegation verification (2026-12-01, implementer checkpoint)

Local environment supports **dispatch**, not synthetic independence:

| Mechanism | Distinct session / identity | Organizational G6 / IIAC sign-off |
|-----------|----------------------------|-----------------------------------|
| New Cursor chat with role `independent-quality-auditor` per `INDEPENDENT-REVIEW-HANDOFF.md` | Yes (new chat) | Eligible path for G6 findings; not IIAC activation alone |
| Cursor `Task` subagents `igx-reviewer`, `security-review` | Separate subprocess; `security-review` maps to `independent-quality-auditor` in `role_registry.yaml` | **No** — documented as tooling, not EVOL-X B6 or IIAC organizational independence |
| IIAC operator-designated signing (Amendment 01 R-6) | Requires new dedicated session per commission (R-2); chat commission + transcription | Replaces operator signature line only; does not waive auditor/certifier separation |
| `bugbot` / `security-review` | Tooling | Explicitly excluded from G6/IIAC PASS in `intergrax-independent-audit` rule |

**Gap:** No mechanical proof that a `Task` subagent is a "new" session vs continuation (assurance remains `process_enforced` per Amendment 01 section 4.4). EVOL-X / IIAC validators still do not recognize `operator-delegate` without separate mechanical enforcement (Amendment 01 section 3). Orchestrator may delegate **work** via Task and **instruct** a fresh chat for true G6/IIAC; it must not claim PASS from the implementer or orchestrator session.

Recording baseline: `252142c780c632432e346ac7e1d2b415316a9693`. Session: `INTEGRAX | DEVOS | AUTONOMY | AUTONOMY-01`. This decision records the Operator's direct authorization, not a delegated signature or independent verdict. This record does not close T-IGX-099-A.