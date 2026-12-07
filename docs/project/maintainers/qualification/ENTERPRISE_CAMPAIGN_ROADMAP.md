# Enterprise Campaign product roadmap

Canonical entry for the Enterprise Campaign (EC). It defines what the product must do and how that is proven. It defines no execution procedure; how work is performed and authorized is outside this document. Tickets, plans, coordination records, campaign instructions and earlier execution plans that it cites are **evidence and provenance only**: their product conditions are binding where this roadmap or its registers say so, and their instructions about who does the work, in what order, in which sessions, or how it is approved and published have no force.

Where sources disagree: this roadmap and its two registers ([requirement trace](ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md), [closure criteria](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md)) state EC scope and acceptance; domain architecture and accepted contracts keep semantic authority; the [parent program roadmap](../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md) keeps program status authority.

## 1. Final goal

All EC04 requirements R01-R20 are delivered in their product meaning, the enterprise findings in EC scope are settled, and the result is proven on the relevant revision with reproducible evidence, so that all closure criteria [C01-C25](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md) are met. The central product outcome: the strict production Governed Contractor Application (GCA) actually executes an authenticated run through the sanctioned, tenant-bound governance, execution, evidence and durable-state contracts, not merely starts or lists agents.

Two milestones:

- **EC product complete:** EC-01 to EC-25 accepted. Reachable independently of the freeze ladder.
- **EC closed:** EC-26 accepted. It needs the final candidate (FCS) and freeze candidate (M3) produced by ARCH-FREEZE.

EC closure does not imply ARCH-FREEZE closure, global FRZ promotion or admission of any live provider to production.

## 2. Scope and boundaries

In scope: EC04 R01-R20; the 151 source work items, 240 Campaign A findings and 1073 evidence-debt rows accounted in the registers; SCHED-01 evidence; TRACE-X residuals.

Owned elsewhere and only reused here: [ARCH-FREEZE](ARCH_FREEZE_ROADMAP.md) (freeze, 225 FRZ criteria, its product remainder, the G2/R/FCS/M3 ladder and PT-Q qualification gates), ENT-AUDIT-X, EVOL-X, IIAC and domain gates. One functionality has one implementation owner: where another roadmap owns it, EC consumes its result and evidence and does not build a second one.

Excluded: scenario tracks, new vendors, Docker migration, production configuration, live integration qualification (parent roadmap §2.0.3, Path B).

## 3. Architectural invariants

Invariants 1-30 of parent roadmap §1 are normative. The ones most exposed by EC work:

- Tier boundaries: `intergrax/` imports neither `agents/` nor `applications/`; `agents/` does not import `applications/`.
- Contracts over implementations; replaceable, configuration-selected providers; one owner per truth; no shadow or parallel mechanisms.
- Authority is explicit and typed. Governance is not execution; proposal is not permission; evidence is not authority; a child scope never widens.
- Fail closed. No synthetic authority, no LAB fallback in STRICT, no weakened roster resolution, no wildcard evidence exemption.
- Tenant isolation; fresh authorization; causal evidence before governed effects; bounded retry, resources and admission; durable recovery; compatibility; operability.
- From ARCH-FREEZE G2 the held paths are frozen product identity. An EC change to them lands before G2 or goes through ARCH-FREEZE's invalidation rules.

## 4. Canonical requirement sources

| Subject | Source |
|---|---|
| EC scope, tasks, acceptance | this document |
| R01-R20, 151 work items, 240 findings, dependencies | [requirement trace](ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md) |
| C01-C25 and campaign acceptance rules | [closure criteria](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md) |
| R01-R20 literal acceptance and negative conditions | [source record](enterprise_quality_oversight/eqo_closure/EC04_SOURCE_REQUIREMENTS.md) |
| R15-R18, R20 adopted definitions | [EC04 definitions](enterprise_quality_oversight/eqo_closure/EC04_DEFINITIONS_AND_PROGRAM_HYGIENE_T-IGX-133-A.md) |
| Rejected mechanisms from architecture recovery | [recovery package](enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/ARCHITECTURE_RECOVERY_PACKAGE_0.json) |
| Source work items, graph, status matrix | [WBS](enterprise_quality_oversight/eqo_closure/EQO_MASTER_COMPLETION_WBS.json), [DAG](enterprise_quality_oversight/eqo_closure/EQO_MASTER_DEPENDENCY_DAG.json), [matrix](enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md) |

## 5. Current implementation state

Static inspection of `development` at `8cde539138a572f1f40769ab906e75b509fa9bc9` (2026-12-07). No test was run for it; test results quoted below belong to the revision named. "Proven" means independent evidence exists on a revision whose relevant code is unchanged.

| ID | Subject | State |
|---|---|---|
| EC-01 | Architecture recovery | Implemented. Independent pass recorded at `893ad988b`; memory admission and GCA host files changed since, so revalidation is needed. |
| EC-02 | OTLP transport | Proven: independent pass (33 tests) at `33214c615`, OTLP code and tests unchanged. |
| EC-03 | P2C HTTP admission | Proven: independent 7/7 at `33214c615`. Remote CI was pending in that record. |
| EC-04 | Strict GCA lifecycle | Proven: verification pass recorded at `73591e5d2`, serving code and R6 test unchanged. Formal acceptance not recorded. |
| EC-05 | Strict materialization seam | Partial. Typed authority, host authorization boundary and governance pass-through exist; the authenticated smoke run was last recorded failing. |
| EC-06 | Durable replay, post-run governance | **Missing:** SQLite replay stores and post-run governance binding. Contracts, evaluation bridge, `ProductionGovernanceInputs` and the metrics store exist without a production consumer. |
| EC-07 | Strict GCA host composition | **Missing:** host composes no governance inputs, replay or metrics. Tenant binding exists. |
| EC-08 | Compatibility and replay | Partial. Last recorded 97 pass / 11 fail; one replay correction merged since; current result unknown. |
| EC-09 | W4 finding settlement | Partial. 186 findings accounted; 57-item owner subset: 26 delivered, 5 already corrected, 13 partial, 12 authority-blocked, 1 formal-blocked (predates later ARCH-FREEZE deliveries). |
| EC-10 | STATE-X citation gate | Existence gate delivered by ARCH-FREEZE; support-catalogue consistency and restore proof not verified. |
| EC-11 | Vendor routing | Delivered by ARCH-FREEZE; gate bans only `ollama` in the new test and one Ollama special case remains in the smart image loader. |
| EC-12 | FRZ coverage data | Delivery and test exist under ARCH-FREEZE; audit verdict not verified. |
| EC-13 | Audit report promotion state | Promotion computation and test exist under ARCH-FREEZE; rendered header not verified. |
| EC-14 | Evidence debt | Mechanical apply recorded (`9b456ca7c`, 1073 rows). Owner, audit and exception dispositions open. |
| EC-15 | Evidence reuse | Not established. |
| EC-16 | Campaign C | Not established; 18-surface historical matrix exists. |
| EC-17 | W2/W3 and Campaign B | Not established at the current revision. |
| EC-18 | Canonical accounting | Not established at the current revision. |
| EC-19 | Governance and publication (R19) | Partial; owner bindings recorded, publication conditions not yet verified against the original R19 text. |
| EC-20 | Four pre-existing regressions | Partial: two cases repaired (no clean process exit recorded); two owned by ARCH-FREEZE. |
| EC-21 | SCHED-01 | Evidence gap: 6 of 15 referenced files changed since the `433ff5fb9` pin. |
| EC-22 | TRACE-X residuals | Two open rows in the parent roadmap. |
| EC-23 | Consolidated evidence | Not established; earlier pass invalidated (AUD-EC04-07). |
| EC-24 | Baseline checks | Not established at the current revision. |
| EC-25 | Cross-cutting findings | Open, including BLOCKER-severity findings. |
| EC-26 | Post-freeze qualification and closure | Not started; ladder values not set. |

## 6. Remaining product tasks and acceptance criteria

"Independent" means the verdict is produced by someone other than the author of the change, on an exact revision. Existing code is not reimplemented: where only proof is missing, the task is the proof.

### Strict GCA product (R01-R09, R19)

| ID / source | Result and acceptance |
|---|---|
| EC-01 / R01 | The four rejected mechanisms (including the process-global builder) stay absent, `build_registry_projection` is the sole projection, Nexus gate 8/8, plugin ABI and D4 regressions pass on the current revision. |
| EC-02 / R02 | Real HTTP and gRPC protobuf collectors, canonical identity, redacted sentinel absent, HTTP 400 and gRPC `INVALID_ARGUMENT` fail closed, unused port fails within 3 s at 0.5 s timeout, SDK-owned gRPC endpoint, no forced insecure flag. Reuse existing proof while code is unchanged. |
| EC-03 / R03 | Seven-case admission contract: right tenant admitted and wrong denied, occupancy during delegate, zero in flight after success, failure and denial, recording transport only at the external port, the real admission path. |
| EC-04 / R04 | Launcher-owned lease released on failed startup or attachment, original and cleanup errors preserved, composition-owned store not closed, normal shutdown and reopen, strict non-durable setup fails. Remaining: recorded acceptance. |
| EC-05 / R05-R09 | Instance-scoped typed authority; real TOOL dependency-concurrency admission; immutable policy bundle kept distinct from live policy, with real bundle id and provenance; authoritative re-projection; the host's own authorization boundary and durable stores (same instances); tenant, principal, run and revision identity carried through; absent or mismatched dependency fails closed. |
| EC-06 / R05-R09 | `RunRecordStore` and `ReplayArtifactStore` backed by on-disk SQLite bound to an explicit path and non-empty tenant; no default or in-memory path. Reading after reopen works; foreign tenant, unknown run, unreadable row and use after close raise. A host-built loop saves the run record before post-run governance evaluates; a failed save, failed evaluation or BLOCK verdict fails the run; two governance authorities at once are rejected; the default without a binding keeps current behaviour. The durable module is classified in STATE-X and its closed-world gate passes. |
| EC-07 / R05-R09 | The GCA host composes governance from its own authorities (policy bundle, replay over the same trace database the loop writes, metrics, history, actions) with explicit durable paths; a missing path or tenant binding fails closed; a foreign tenant fails at the run-record write, before any metrics are read or saved. GCA host smoke 3/3 with a completed authenticated `external_contractor.adapt` run, plus injection and strict launcher regressions. |
| EC-19 / R19 | Governance and publication: the delivered result is on the integration branch at a verified revision, stays within the authorized change scope, keeps the candidate's ancestry and passes the required gates, with no forced history rewrite, gate bypass, self-approval or self-certification. Owner bindings for observability, compatibility/replay, W4, evidence debt and strict GCA are also correct, and OTLP, P2C and lifecycle results are preserved. |

Recorded limits of the EC-06 design: post-run governance is not armed on the UAEP path; persisted traces yield no replay steps; default execution policy sets no thresholds; the terminal event is published before the post-run verdict; no artifact metadata is written. Each is closed or explicitly accepted by the Operator before EC-07 is accepted.

R05-R09 are delivered jointly by EC-05 to EC-07; each is accepted separately against its own conditions in the source record: R05 strict runtime composition, R06 policy and identity provenance, R07 durable authority and ownership, R08 actual authenticated GCA behaviour in STRICT (smoke 3/3 with a STRICT posture witness), R09 preservation of adjacent authority controls.

Every requirement R01-R20 is accepted only when both its task-table condition and its literal acceptance and negative conditions in the [source record](enterprise_quality_oversight/eqo_closure/EC04_SOURCE_REQUIREMENTS.md) are met. A condition that names a one-time historical state (such as the R01 candidate checkpoint) needs its recorded evidence; it is not assumed met.

### Compatibility, findings and evidence debt (R10-R14)

| ID / source | Result and acceptance |
|---|---|
| EC-08 / R10-R12 | Exact compatibility-membership delta; inventory drift reconciled by its owner without weakening the classifier or repinning DUP-X; per-path production delta accounted including VBN, the two historical invalidation gates and all applicable mechanical gates green; negative controls for stale, cross-path and unauthorized residuals; five LKW residuals have a justified current disposition. |
| EC-09 / R13 | Each of the 186 findings is accounted by owner patch, decision, requalification or justified "no action", using the per-finding condition named in the trace. BLOCKS impacts and independent verdicts are retained. |
| EC-10 / R13 A3-018 | Every support module STATE-X names exists and the support catalogue agrees with the accepted verdict; the restore claim has real test evidence. |
| EC-11 / R13 A4-018 | No vendor SDK (`ollama`, `anthropic`, `google.genai`, `mistralai`, `cohere`) is imported outside sanctioned providers; captioning goes through the adapter contract; a negative control fails on violation. |
| EC-12 / R13 A6-005 | All 85 checks map at family level, no default mapping in certifying mode, pinned digests regenerated, no fabricated FRZ promotion; includes the A6-004 coverage-map extension. |
| EC-13 / R13 A6-008 | The audit report header states the promoted state actually achieved; negative tests show FULL or FREEZE is never promoted falsely. |
| EC-14 / R14 | Exact before/after delta with no unauthorized mutation, historical counts preserved, then every one of the 1073 rows dispositioned under the [evidence-debt rules](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md#evidence-debt-rows-c05) (including owner gaps and the rows requiring independent audit). |

### Qualification and closure (R15-R18, R20 and program obligations)

| ID / source | Result and acceptance |
|---|---|
| EC-24 / W0 | Baseline established on the current revision: findings and registers reconciled, the governance-fast failures classified by cause, A4-007 shown closed by a negative test or its remaining call site named. |
| EC-17 / R17 | W2 items (13), work areas WB01-WB12 and their 51 findings have evidence or an exact blocker; meaningful independence; negative tests; historical FAIL and BLOCKED verdicts preserved. |
| EC-15 / R15 | Every reused evidence item is `REUSED`, `INVALIDATED`, `REEXECUTED` or `REVALIDATION_REQUIRED`; `REUSED` only if oracle, code, dependencies, configuration, environment, inputs, provenance and policy are equal; doubt revalidates. |
| EC-16 / R16 | Campaign C before freeze: both findings disposed, all 18 surfaces classified with no `UNKNOWN`, targeted replays run, full requalifications bound to their owner or blocker. |
| EC-25 / X | Cross-cutting findings (including A4-003, A4-004, A2-001, A2-002, A2-025, A0-007, known-red rows and the open BLOCKS impacts) fixed or dispositioned per [finding rules](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md#finding-disposition-c01-c04). A part that needs post-freeze-candidate evidence is recorded and settled in EC-26. A2-025 is unverified: recorded as merged without any merge identity. |
| EC-20 | Four regressions verified with a real process exit code; runtime context and post-run tenant contracts unregressed; ARCH-FREEZE negatives confirmed by its evidence. |
| EC-21 | SCHED-Q1-Q15 on the current revision: one-shot durable resume through `HostTaskExecutionPort`; duplicate resume, lost fencing, restart and idempotency negatives; independent acceptance. |
| EC-22 | Independent disposition of both TRACE-X residuals on the current revision; no new trace mechanism. |
| EC-18 / R18 | 151 work items, dependencies and C01-C25 accounted exactly, changes since the previous checkpoint listed, no status promoted without evidence. |
| EC-23 / R20 | All 20 requirement results with real gate results, residuals, measurement sources and complete delivery metrics (unavailable ones marked); independent scoped acceptance. |
| EC-26 / W7-W9, C-05 | On the final candidate: change impact and targeted replay, full requalifications bound to ARCH-FREEZE evidence, final challenge on the freeze candidate, C01-C25 recorded with evidence revisions, closure record published. |

## 7. Technical dependencies

An arrow means the right side needs the result of the left side. It is not a schedule: analysis, design and fixes that do not consume the result may proceed.

```text
EC-01 -> EC-05 -> EC-06 -> EC-07 -> EC-08 (final revision)
EC-02 -> EC-03, EC-07
EC-01 -> EC-19
EC-10, EC-11, EC-12, EC-13 -> EC-09
EC-24 -> EC-17, EC-16
EC-01..14, EC-19, EC-20 -> EC-15 (final classification only)
EC-15 -> EC-17 -> EC-16
EC-16, EC-17, EC-24 -> EC-25
EC-15, EC-16, EC-17, EC-25 -> EC-18
EC-01..22, EC-24, EC-25 -> EC-23
EC-23 -> EC-26
```

The graph is acyclic. EC-04 and EC-14 depend on nothing except real code drift. EC-21 and EC-22 can be proven independently.

## 8. Required evidence

- Tests exercise the real composition and negative cases; external services may be faked only at their port, and the fake is disclosed.
- Every result records the command, the real exit code, the revision and tree, and the provenance. A hung process, a ticket label, an author's report or green CI alone is not acceptance.
- Evidence is invalidated when its inputs change (EC-15 rules); invalidated evidence is rerun, never carried over.
- Independent verification is required wherever an acceptance row or criterion says independent.
- A blocker is recorded exactly (what is missing, who owns it); it is never converted into a pass or a silent residual.

## 9. Test environment limits

Qualification uses the project's current environment. Where a result cannot be produced in it, the result is recorded as unavailable, not as passed.

## 10. Relations with other roadmaps

| Interface | Direction | Rule |
|---|---|---|
| Held paths and G2 | ARCH-FREEZE constrains EC | EC-05 to EC-08, EC-11 and EC-21 changes to held paths land before G2, otherwise through invalidation. |
| PT-Q02 | EC informs ARCH-FREEZE | EC-09, EC-14, EC-16 and the A4-003/A4-004 results are inputs. ARCH-FREEZE's own prerequisite for PT-Q02 is G2 only, so it does not wait for EC closure. |
| PT-Q05..Q13, FCS, M3 | ARCH-FREEZE to EC-26 | EC reuses these results; it does not rerun them. |
| EC-10 to EC-13, two EC-20 cases | ARCH-FREEZE owns delivery | EC verifies the residue named in section 5 and does not open a second implementation. |

Neither roadmap waits for the other's final closure.

## 11. Decisions reserved to the Operator

1. Production governance actions and limits for strict GCA. Source proposal: logging, alerting and blocking actions in that order, history window 20, default execution policy without thresholds.
2. Acceptance or closure of the recorded EC-06 limits.
3. Confirmation that R19 follows its original definition (an inferred wording was adopted earlier), with the owner-binding condition retained.
4. Confirming evidence-debt owners, any new accepted exception, any change to or from BLOCKS impact, and any accepted limitation of a finding.
5. Start of the items previously held back (A4-040, T-IGX-052-E and the related parts); until decided they are not started.
6. Any scope exclusion, weakening of a criterion, new vendor, paid cost, production configuration or live provider admission.
7. Freeze rungs, repository protection settings, IIAC entry into force and Path B qualification (decided within their owning roadmap).

Everything else follows from this roadmap, the cited contracts and the code.

## 12. Final completion conditions

EC is closed when all of the following hold:

1. EC-01 to EC-26 meet their acceptance with evidence on the relevant revision.
2. R01-R20 each have a satisfied acceptance condition.
3. All 151 work items, 240 findings and 1073 evidence-debt rows have recorded dispositions; no EC-owned mandatory blocker and no unclassified invalidation remains.
4. C01-C25 are all met under the [closure rule](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md#criteria).
5. All qualified code and evidence is on `development`.

If only external ARCH-FREEZE results are missing, the state is "EC product complete, closure blocked", with the exact missing items.
