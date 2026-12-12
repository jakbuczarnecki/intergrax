# ARCH-FREEZE Operator decision packet

State: `origin/development` @ 2f24e3782 (2026-12-07). Nothing here is decided or signed by this document.
Answer form: `D1 A, D2 B`. Decisions are recorded by the Operator in the decision register (ODR).
Paths are repo-relative. Short names: ROADMAP = `docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md`;
PROGRAM = `docs/project/maintainers/qualification/arch_freeze_program/`. Checked by reading code and documents; no tests were run.

## Current packet (2026-12-07, supersedes the sections below)

Answered by the Operator 2026-12-07: D1=A, D2=A, D10=A (product semantics; no Execution Environment or merge-policy change). Criteria and evidence: `ARCH_FREEZE_G2_ACCOUNT.md`.

| # | Operator item | Recommendation | Consequence if not done |
|---|---|---|---|
| O1 | Add `platform_proofs/scenarios/ai_incident_investigation/` to M-002 `allowed_paths` (exact files and reasons: G2 account section 4) | Add that directory only, not all of `platform_proofs/` | EX-L-01/11 stays red; G2 cannot be set |
| O2 | Apply rulesets PT-S01..S03 (GitHub settings, human only; ROADMAP:181) | Apply before the G2 candidate | G-10 open |
| O3 | Enterprise Campaign product changes relative to G2 | Require only the strict-path fix (#1016) and the PT-R02 fix (#1052) before G2; hold other product changes until after | Moving tree invalidates the candidate |
| O4 | Record D1, D2, D10 in the Operator decision register (outside M-002) | Record when merging 221-A/222-A | Acceptance may read them as undecided |
| O6 | D2 ceiling: `governance/qualification/typ_ratchet_baseline.v1.json:818` has `"object": 358`, decided 352 (measured 352; the file is outside M-002; line 10 metadata also names a pending 357) | Operator makes that one-line edit; no M-002 extension needed | W-16 stays open |
| O5 | `no_getattr` findings under protected paths, or any expected-red entry | Wait for the 226-A measurement | none yet |

## Removed (answered by merged work or an existing contract)

- D3 (Q-AB-02): `PROGRAM/OPERATOR_DECISIONS_2026-12-04.md:31`; variant E landed (`tests/qualification/compat_x/_compat_x_event_evolution_inventory.py:122`).
- D4 (Q-AB-04): same record `:31`; stop set implemented (`intergrax/agent_distribution/admin_service.py:237-243`).
- D5 (Q-AB-06/07): same record `:31`. **Delivery is still open**, see "Work that needs no answer".
- D6 (043-F scan extension): `governance/tickets/T-IGX-043-F.md:19-23` approved; gate landed.
- D8 (ruleset timing): ROADMAP:181 says PT-S01..S03 precede G2. The human action is still open, see A.
- D15 (SQLite touchpoint class): OD-EBH5-04, `docs/project/maintainers/qualification/EBH_5_ALLOWED_FIXED_SUBSTRATE_DECISIONS.md:23,31`: `intergrax/runtime/**/sqlite*.py` ports are FIXED_SUBSTRATE.

The ODR reserved list still names Q-AB-02..07; it does not record the 2026-12-04 answers that ROADMAP section 4 cites.

## A. Blocking G2

| # | Question | Options (first is recommended) | G2 clause |
|---|---|---|---|
| D1 | OD-AF-17: where the post-freeze ENT baseline JSON lives. It is not allowlisted today (`scripts/qualification/verify_ebh7_p03_immutable_evidence.py:25-37`) | A: add `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` to the exact allowlist, independent DP-60 review. B: candidate file under `qualification/`, accepted JSON in the first post-freeze change (`PROGRAM/MEP-AF2_v2.1.md:477-479`). This answer is the explicit "P-7: A" required by the 12-04 record `:34` | ROADMAP:107, :111, :227 ("before G2") |
| D2 | 051-G: confirm the ratchet counts (`governance/qualification/typ_ratchet_baseline.v1.json:5-21,813-821`). Method and TYP-05 target were decided 12-04 | A: `Any` 138, `object` back to the earlier pin 352 (remove 6 annotations), 24 string-keyed tables, 0 new. B: confirm 138 / 358 as committed (raises the `object` ceiling) | ROADMAP:67 (051-G before 078-C), :115 ("every W3 ticket landed") |
| D10 | EX-D5-03: bind promotion authorization to a promotion subject | A: subject section in a governance ticket, verified from committed state (below). B: the script reports readiness only and never grants | ROADMAP:81 (051-F), :115; residual is DEFER_ALLOWED = no |
| D12 | D5-R002: golden dataset content is never admitted | A: deliver a verifying loader and compose it (below). B: N/A with the #1022 gate. C: retire `GoldenDatasetAsset` | ROADMAP:81, :115; DEFER_ALLOWED = no |
| D14 | PT-G01 S9: construction gate | A: closed-world construction gate (below). B: downgrade the FRZ-BND-05 claim (needs a signed OD) | ROADMAP:109, :111 |

Operator action, not a decision: apply rulesets PT-S01, S02, S03 before G2 (ROADMAP:181; `PROGRAM/ARCH_FREEZE_NODE_LEDGER.md:247-249` shows none applied).

Also open under 051-F and not numbered here: EX-L-01/11 need `platform_proofs/`, outside M-002 `allowed_paths` (`governance/tickets/T-IGX-051-F.md:35`). G2 needs either authorization for that path or a recorded disposition.

## B. Needs technical analysis before the Operator decides

| # | Question | What must be established first |
|---|---|---|
| D13 | NT-PRD-08-2 / FRZ-PRD-08: runtime admission of PIS CREATE history | PIS topology (D03-B), continuity write protocol (D03-C), and whether the delivered inventory satisfies the row at freeze. No roadmap clause makes it G2-blocking |

## C. Later ladder stages

- D7 (044-F digests, PT-E05): no G2 clause; content landed, `quality_gate`, closes with the independent audit (PT-Q02) and RB-2.
- D9 (PT-D01 H18/H19, PT-D05, PT-D06 H04, PT-D07 H34, PT-R03, PT-V05/AR-13): ROADMAP:93 gates them at T-B7-LOCK-FREEZE-SHA / before the M3 pin.
- D11 (OD-AF-10): audit-dependent, after PT-Q02.
- Also later: OD-AF-12, FCS, OD-AF-14/M3, ENTRY, OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01/DS-ADM, OD-AF-11/18, WP12 Q15, PT-S04..S06.

## Work that needs no answer (M-002), all before G2

- D5 follow-up `T-AF2-RW-SUPPLY-STRICT` (no ticket yet): move the lab refusal into the shared strict launcher and refuse activation without composed trust admission. Today no product caller sets `require_composed_trust_admission=True` (`intergrax/applications/_shared/deploy_activate_pipeline.py:102,115-116`).
- D15: add the FIXED_SUBSTRATE entry for `sqlite_execution_metrics_store.py` in `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py` (3 red gates).
- D12 A, D14 A. D2 A: the 6 annotation removals.

## Architecture recommendations

### D10 - EX-D5-03 promotion binding (size S)

- Current: any ticket with an `Approved:` line authorizes, read from the working tree (`scripts/gates/check_mvp_promotion_gates.py:102-123`). `--promotion-ticket` only compares two caller-supplied strings (`:138-154`). `change_ticket_ref` is checked as non-empty (`intergrax/runtime/architecture/agent_promotion.py:62`).
- Gap: an approval for unrelated work authorizes any promotion; an uncommitted edit counts.
- Design: ticket class stays `governance/tickets/`. A `## Promotion Authorization` section holds exactly one line each of `Agent`, `Version`, `Source stage`, `Target stage`, `Authorized-by`. The gate takes the four subject values as arguments, reads the ticket with `git show origin/development:<path>`, requires exact equality, and denies on missing, duplicate or placeholder values. A plain `## Approved` block no longer authorizes a promotion.
- Limit: the script cannot prove who wrote the section; that rests on review of `development`. Pipeline wiring (EX-D5-04) stays out of scope.
- Write set: the gate script; `tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py`; `tests/qualification/pdc_x/d5/test_xd08_eval_pass_cannot_authorize_promotion.py`; `tests/qualification/pdc_x/d5_repair/test_d5r_promotion_and_gate.py`; `docs/project/technical/guides/AGENT_CREATION_GUIDE.md:2728`; 051-F ticket row.
- Tests: unrelated approved ticket denied; each of four fields mismatched denied; ticket absent on the ref denied; exact match granted.
- Operator authority: yes. The PDC exception register (`platform_domain_completeness/PDC_EXCEPTION_REGISTER.md:144`) reserves ticket class, subject field and verifier. ROADMAP section 11 does not list it.
- Implementable now: no mergeable part closes the row. The branch can be prepared and merged on `D10 A`.

### D12 - D5-R002 golden dataset admission (size S-M)

- Current: `GoldenDatasetAsset.verify_content` exists (`intergrax/runtime/architecture/evaluation_assets.py:17-38`); nothing reads `storage_ref`. The bundle check tests only digest presence (`intergrax/runtime/adaptive/governance_pipeline.py:72-80`). The one constructor names a file that is not in the repo (`scripts/release/phase_v_governance_report.py:268-277`). Eval runs take an in-memory `EvalDataset` (`intergrax/eval/typed_run.py:84-90`).
- Gap: no path from asset to bytes, so the digest is never enforced.
- Design: new `intergrax/runtime/architecture/golden_dataset_admission.py` with a `GoldenDatasetContentReader` protocol, a root-confined file reader, and `load_golden_dataset(asset, reader) -> EvalDataset`: read bytes, `verify_content`, parse strictly, require matching dataset id, version and scenario ids; any mismatch raises. Composed admission point: the Phase V report (run by `scripts/release/phase_v_closeout_gate.py:86`) loads every dataset in its bundle against a literal pinned digest.
- Write set: the new module; the report script; fixture `scripts/release/golden/core_v1.json`; the #1022 gate test (docstring and anchors); new unit tests; 051-F ticket row.
- Tests: tampered byte, unbound digest, path escape, missing file, id/version mismatch each fail; the report fails on a tampered fixture.
- Risks: the digest is over raw bytes, so keep the fixture single-line (no CRLF drift); the reviewer may ask for a runtime consumer beyond the release gate.
- Operator authority: none for A (a "fixed" disposition needs only independent acceptance). B or C need a decision.
- Implementable now: all of A.

### D13 - NT-PRD-08-2 history admission (size L)

- Current: the red-first requirement is delivered offline (`scripts/qualification/pis_create_provenance_inventory.py`, `tests/unit/architecture/test_rw_gates_production_only_bypass.py`). The dispatch gate persists intent and executes with no history check (`applications/governed_contractor_application/host/provider_invocation_lifecycle.py:157-201`). The continuity port exists (`intergrax/contracts/governance/history_continuity.py:442-520`), composes deny-only without activation, and has only a `local_deterministic` adapter.
- Gap: the ratified fresh/upgrade history admission (acceptance checklist `:204`) is not enforced at runtime.
- Recommended direction (deliver, do not except): a typed CREATE history verdict as a required dependency of the existing gate, evaluated before intent persistence for `create_work` only, backed by `read_head` / `advance`, deny when inactive.
- Write set: a contract under `intergrax/contracts/governance/`; `provider_invocation_lifecycle.py`; `production_external_work_composition.py`; tests for fresh, upgrade, restored/rolled-back store, inactive anchor, crash windows.
- Operator authority (after analysis): ratify D03-A/B/C and lift the stop in `PROD_Q_R1_R7_Q_LEGACY_HISTORY_PROVENANCE_AUTHORITY_DECISION_02.md` section 5. A production backend is blocked by the C10/C15 freeze; until it exists, enforcement denies production `create_work`.
- Analysis, in order: (1) is PIS/dispatch one global domain (per-process SQLite with replicas is the D03-B stop); (2) `advance` vs intent-write ordering; (3) independent ruling on matrix `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:922`.
- Implementable now: the three analyses only; no production code. Do (3) before G2: if it requires enforcement, a change after G2 reopens W3/W4.

### D14 - PT-G01 S9 construction gate (size S)

- Current: only Tier-2 is scanned, and only canonical-module imports (`tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py:24,90-91,194-209`). The re-export `intergrax/runtime/nexus/engine/runtime_context.py:7` bypasses the detector. No text defines S9 (`PROGRAM/continuation/PT-G01_GAP_DIAGNOSIS.md:19,28`).
- Design: closed-world AST gate over `intergrax/`, `agents/`, `applications/` (tests excluded). Constructor set: `RuntimeContext(...)`, `RuntimeContext.build`, `NexusLoop(...)`, resolving aliases and the re-export. Exact allowlist with reasons; unlisted and stale entries both fail.
- Allowlist seed (text census; the gate run confirms it): `intergrax/applications/_shared/runtime_config_bridge.py:320`; `intergrax/runtime/execution/{lab_reference_agent_runtime.py:121, environment_orchestration_materialization.py:71, debug_lab_nexus_loop.py:26,42}`; `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py:123`; `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py:158`; `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:200`.
- Write set: new `tests/unit/architecture/test_rw_gates_construction_ownership.py`; the BND-05 detector fix; 046-H ticket and ledger row. No product change.
- Tests: seeded rogue constructor per tier and per import form is reported; stale entry fails; clean tree green.
- Operator authority: none to add the gate (the ledger `:328` gives the definition to the campaign owner); only option B needs it.
- Implementable now: all of A.

## Freeze impact on parallel campaigns

Clause (ROADMAP:28, section 3 item 3): from G2 no change under `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock` and the IIAC paths (exact set: `scripts/governance/held_paths.py:7-28`). A product change after G2 returns the programme to W3/W4 (new RB). In addition ROADMAP:212 (N2) requires `git diff G2 R` to be docs only, so between G2 and R `tests/`, `governance/` and `agent-env/` merges must also wait. The guard is currently `INACTIVE` (`PROGRAM/held_path_freeze.v1.json`).

| Parallel work | Effect | Do |
|---|---|---|
| PR #1016 (EC-06 durable replay stores) | touches `intergrax/` (EC plan facts); EC roadmap `:35,176` | Land before G2 or wait for CLOSED. Needs SQLite touchpoint and STATE-X classification for new stores. Its ticket id T-IGX-184-A is already used on `development` (tenant fallbacks): renumber first |
| PR #1021 (T-IGX-185-A: EC-24, EC-01, EC-20, EC-08) | EC-08 compatibility/replay overlaps the single KR-15 compat_x re-pin | Merge before that re-pin, or wait until after R (tests) / CLOSED (held paths) |
| EC P5 / P6 / P7 (`EC_M003_CAMPAIGN_RUN.md`) | EC-11 and EC-21 are named in EC roadmap `:176` | Held changes before G2 or wait; docs-only evidence may continue |
| EXEC_CONTRACT_FINAL_SETTLEMENT, EXEC_ENV_DECISION_WAVE_1, PRODUCT_FIRST S7 | `scripts/`, `.github/` or product paths | Open code parts land before G2 or wait |
| DEVOS_TWO_LAYER_DOCS, DESKTOP_PROFILE, ROADMAP_NEUTRALITY | docs, or already on `development` | No hold beyond N2 for non-docs files |
| INTELLIGENCE_X | W1 onwards needs a post-freeze SHA | Waits; docs-only W0 may continue |
| ARCH-FREEZE open PRs and implementers (`ARCH_FREEZE_CLOSE_PLAN.md`) | predecessors of G2 | Merge, then the work above, then KR-15 re-pin, then `--pre-g2` |

Live PR state and diffs of #1016 / #1021 were not queried; their scope above comes from the local EC plan.

## Operator decision 2026-12-07: product freeze split (accepted in chat: "Tak, przyjmuję")

- Frozen from G2: `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock` (and the IIAC protocol file).
- Lands before G2: ARCH-FREEZE packages; Enterprise Campaign fixes (#1134, #1130); already open AHE fixes (#1133, #1138).
- Waits until ARCH-FREEZE CLOSED: new AHE features, including #1124, and any other new product feature.
- Not frozen: docs, tests outside the held paths, `platform_proofs/`.

### Deviation 2026-12-07: #1124 (AHE W8) landed before G2

- On development as 1c84252fb although the accepted split holds it until CLOSED (reported by the AHE orchestrator; merged from outside the AHE sessions).
- G2 is not set, so no RB is invalidated: AF treats `intergrax/runtime/adaptive/` and `scripts/qualification/ahe_w8/` additions as part of the G2 candidate; they must be green at the candidate. No revert unless the Operator asks.

### Pre-G2 queue from merge governance (2026-12-07)

- #1145 (scripts/governance follow-ups to #1135; Operator-tier; conflicting; ticket id T-IGX-322-A collides with #1137) and #1136 (review record for T-IGX-321-A; blocked on ticket state). Owner: merge-governance session; Operator decides whether they land; if so, before G2.
