# T-IGX-073-E — W2-RECOVERY-01: RW-PLAN, phase-check-3, PT-V04, Campaign B alpha

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Scope

Architecture mandate **W2-RECOVERY-01** on `development` @ `8aaa178a5d45736ed51efe7c03b638ce5e253e37`:

- Canonical **T-AF2-RW-PLAN** (`RW_PLAN.md` + machine `rw_plan.v1.json`).
- Strict **phase-check-3** validator (`verify_rw_plan_phase_check3.py`).
- **PT-V04** S1 baseline runner; repair pytest collection (`pytest-asyncio` vs pytest 9).
- **Campaign B** B-1/B-2 alpha evidence runner + manifest (diagnostic, non-certifying).

Does **not** set `SCOPE`, `G2`, `RW-PLAN-AUDIT` PASS, or `REV-MASTER` formal PASS.

## Historical approval record

Evidence only, no authority: W2-RECOVERY-01 architecture mandate, 2026-11-24. Migrated to mandate M-002 by T-IGX-181-A.

## Test contract

```text
python scripts/governance/build_rw_plan.py
python scripts/governance/verify_rw_plan_phase_check3.py
python scripts/governance/verify_arch_freeze_plan_traceability.py
python -m pytest tests/unit/governance/test_verify_rw_plan_phase_check3.py --collect-only -q
python scripts/qualification/run_pt_v04_s1_baseline.py
python scripts/qualification/run_campaign_b_w2_alpha.py --phase b1
python scripts/qualification/run_campaign_b_w2_alpha.py --phase b2
```

Evidence logs: `.tmp/session/w2-recovery-03/` (W2-RECOVERY-03); `.tmp/session/w2-recovery-02/` (W2-RECOVERY-02); `.tmp/session/w2-recovery-01/` (W2-RECOVERY-01)

## W2-RECOVERY-03 corrective scope (AF-W2-RECOVERY-03)

- Six source-backed CODE_FIX ownership mappings (TYP/RPL/TEN/FRZ-10) in `build_rw_plan.py`.
- Phase-check-3 accepts node-based FRZ-FRZ-10 ownership; emits `CODE_FIX_OWNERSHIP=39/39`.
- Campaign B runner: pytest node paths, output-arg handling, historical B-2 worktree, `HEAD_DIAGNOSTIC`, coverage metadata.

## AF-W2W3-SEMANTIC-CONSOLIDATION-01 (2026-11-24)

- PT-T01 canonical ownership for FRZ-TEN-02, FRZ-TEN-07, and audit conflict A4-006 (`owner_ticket` null; no T-IGX-044-A).
- Phase-check-3: explicit six-row ownership contracts, full SCOPE hard-predecessor set, PT-WA/PT-WB lane guards.
- PT-T01 matrix registry: explicit 18-NT inventory (non-tautological); source-file collectability naming corrected.
- Mechanical validation @ HEAD: `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `RED_FIRST_EVIDENCE=INCOMPLETE`, `RW_PLAN_AUDIT=NOT_PERFORMED`.
- Evidence: `.tmp/session/af-w2w3-semantic-consolidation-01/` (diagnostic execution only; not formal qualification).

## AF-W2-CLOSURE-01 (2026-11-27)

- AF-W2-CLOSURE-01 batch (docs, bindings, generator).

## AF-W2-CLOSURE-02 (2026-11-27)

- OP-B progressive evidence validation (
erify_rw_plan_phase_check3.py, uild_rw_plan.py, unit tests).
- Campaign B diagnostic matrix 28/28; targeted R04/R24/S03 @ baseline B; HEAD diagnostic R01a/R02/R05/R20.
- Indices: RW_PLAN_AUDIT_EVIDENCE_INDEX.md, SCOPE_PREDECESSOR_INDEX.md, CAMPAIGN_B_MISSING_CASE_MAP.md.

## AF-W2-CLOSURE-03 (2026-11-27)

- Campaign B evidence integrity (R04/R24/S03 log digests; HEAD diagnostic supplements).
- OP-B progressive red-first completeness for future `RED_AT_PREFIX` transitions (12 OP-B obligations).
- Owner ticket write-set: NT-BND-06-1, NT-DEBT-04-1, NT-TYP-05-2 test paths in plans + RW generator.
- Closure qualification pack; `development` publication.


## AF-W2-CLOSURE-04 (2026-11-27)

- Evidence reference binds OP-B rows to the cited GA2R JSON file (tracked, authorized path; duplicate FRZ rejection).
- Progressive OP-B execution contract: pin_sha, exit codes, log digests, git ancestry; seeded-red record enforcement (no test-name bypass).
- Campaign B diagnostic index reconciliation; SCOPE hard-predecessor count 12 (declarative fix).
- Targeted regression pack test_verify_rw_plan_phase_check3_op_b_closure03.py; development publication.

## AF-W2-FINAL-01 (2026-11-27)

- Final OP-B evidence contract corrections (`verify_rw_plan_phase_check3.py`): pin_sha=fix_commit, test blob identity, overlay, GA2R schema, seeded-red binding, pre-G2 OP-B gate.
- Operator decision **OD-AF-CLOSE-B6** (variant A) recorded; MEP-AF2 V5.2.1; Campaign B diagnostic acceptance record; RW-PLAN audit readiness indices.
- Targeted regression extension `test_verify_rw_plan_phase_check3_op_b_closure03.py`; `development` publication.


## AF-W2-GATE-BIND-01 (2026-11-27)

- Mandatory pre-G2 settlement: `verify_rw_plan_phase_check3.py --pre-g2` (`PRE_G2_OP_B_SETTLEMENT`) independent of plan `pre_g2_op_b_gate_enforce`.
- G2 qualification binding in `rw_plan_bindings.v1.json` `g2_entry_conditions` (MANDATORY_QUALIFICATION_COMMAND).
- MEP-AF2 V5.2.1 B6 wording; SCOPE predecessor index; audit prep dossier; `SOURCES.sha256` refresh; targeted regression `test_verify_rw_plan_phase_check3_pre_g2_gate.py`.

## AF-W2-SCOPE-CLOSE-01 (2026-11-27)

- Publish independent RW-PLAN-AUDIT round 2 PASS (AF-W2-INDEPENDENT-AUDIT-02 @ `73835a889fcebe4393113abd25d9cf9aeceda7c1`, AR-12-07).
- Settle PT-B01/PT-B02 as diagnostic `PREDECESSOR_CONTRACT_SATISFIED`; formal SCOPE milestone closure (`SCOPE_FORMAL_CLOSEOUT_RECORD.md`); 12/12 hard predecessors.
- **SCOPE=CLOSED**; **W2 scope milestone complete**; **W3_ENTRY=AUTHORIZED**; OP-B / red-first obligations preserved (`OP_B_PENDING=12`, `RED_FIRST_EVIDENCE=INCOMPLETE`, `G2=OPEN`).

## AF-W2W3-RESIDUAL-CLOSURE-01 (2026-11-24)

- Test environment: isolated writable UV env (`.tmp/session/af-w2w3-residual-closure-01/.venv`); main `.venv` tiktoken install ACL-denied; `uv sync --extra dev --extra dev-unit-cert --frozen` recovered FastMCP.
- FC-1: `test_reject_and_escalate_verdicts_are_recorded_through_materialization` injects `LoggingNotificationAdapter` on `HostOrchestrationLoopInitSpec`.
- Phase-check-3: strict matrix ownership (no arbitrary ticket fallback); full explicit metadata including `owner_ticket_family`; malformed SCOPE dependency entries rejected without `TypeError`.
- Regression: governance 297 passed; mechanical `CODE_FIX_OWNERSHIP=39/39`; FC-1 10 passed; TENANT+SUPPLY+MCP identity 98 passed; ruff pass on write-set.
- Evidence: `.tmp/session/af-w2w3-residual-closure-01/` (session artifacts only).

## AF-W3-OP-B-TYP-SETTLEMENT-01 (2026-12-01)

- Session: `INTEGRAX | ARCH-FREEZE | W3 | OP-B-TYP-SETTLEMENT-01`; `BASE_SHA` `0813df985a11eb7f199bf340b7d5ad56b161fcc8`; owner witness `T-IGX-078-C` (NT-WF-B01).
- FRZ-TYP-01 and FRZ-TYP-03: durable GA2R `RED_AT_PREFIX` with shared witness; prefix `db7821d4ac70d21178645e12de88072d78acec9a`, pin `2fbd21617f8271f256c0a6d1531c93a0bd747cbe`, overlay test blob `aef3922f3bc277df47121b4f4a8042e174b57eab`.
- Tracked logs `continuation/RED_FIRST_EXECUTION_FRZ-TYP-01-03_{prefix,pin}_*.log`; `OP_B_PENDING` mechanical 11→9; `PRE_G2_OP_B_SETTLEMENT` remains FAIL (nine remaining obligations).
- Not formal FRZ/G2/IIAC/G6 closure.

## AF-W3-OP-B-DEBT-SETTLEMENT-01 (2026-12-04)

- Session: ARCH-FREEZE orchestration task AF-A2 (implementer for `T-IGX-051-H`); `BASE_SHA` `0f842fab6941456dfa009c05116a8a9fc5d5fb5f`. This section is the evidence-publication checkpoint for `T-IGX-051-H`, whose write set excludes docs.
- `T-IGX-051-H` Part B: only the conditional carry of dependency-bot PRs open at the train cut. Part A merged by PR 662 (`bda5aceb5`), whose step 0 recorded no open dependency-bot PR and no `pyproject.toml`/`uv.lock` change; #631, #637, #638 and #639 were closed unmerged by the owner; Q-DEP-01 default is none. Nothing to carry.
- FRZ-DEBT-02: GA2R `RED_AT_PREFIX`, seeded red-first (manufactured on purpose, not a historical product defect). Seed `f45b6464ced54d12492a83807a48f1bdc8e4d748`, revert and pin `7c53ce65a27f2a4d5d3571451bc2f5d46269256f`, node NT-RW-DEP-01c with unchanged test blob; tracked logs `continuation/RED_FIRST_EXECUTION_FRZ-DEBT-02_{prefix,pin}_*.log`. Both seed commits must reach `development` without squash or rebase.
- FRZ-DEBT-03: stays `EVIDENCE_MISSING`. The dependency-ownership gate cannot detect a compatibility seam and the row has no seeded node of its own. `ESCALATION: architecture`, options: (1, recommended) a new ticket or a `T-IGX-051-H` amendment defining a compatibility-seam inventory gate node and rebinding the row; (2) Operator reassigns the seam part to the `PT-D02` / `PT-R` owners; (3) Operator explicitly accepts the dependency-shim framing.
- Publication test updates: `test_build_rw_plan.py` `EVIDENCE_MISSING` count 9→8; `test_verify_rw_plan_phase_check3_op_b_closure03.py` live settled-row helper now includes FRZ-DEBT-02.
- `OP_B_PENDING` mechanical 9→8; `PRE_G2_OP_B_SETTLEMENT` remains FAIL.
- Not formal FRZ/G2/IIAC/G6 closure.

## AF-A3 OP-B FRZ-SEC-06 publication (2026-12-04)

- Session: AF-A3, candidate branch `af-a3-051b`; owner witness `T-IGX-051-B` (Amendment A1, plan section 18, NT-SEC-06-1b).
- FRZ-SEC-06: durable GA2R `RED_AT_PREFIX`; prefix `14fdf861f02296ee1dac19832a1603c5291561dc`, fix and pin `51e31f5877c50d02626a2f0bbd8b557d890ea05c`, test blob `147f6428ba9dec9992a13490b72a916f32c4f169`.
- Tracked logs `continuation/RED_FIRST_EXECUTION_FRZ-SEC-06_{prefix,pin}_*.log`; one serialization edge T-IGX-051-B before T-IGX-043-C.
- Not pushed; integration is human and must keep these commits (no squash or rebase). Not formal FRZ/G2/IIAC/G6 closure.

## AF-L03 landing record: Decision 2 (2026-12-04)

- Session: ARCH-FREEZE task L-03, branch `af-l03-ledger`; the Decision 2 approvals and decisions are commit `8ce8ef28f`.
- Not bound now: the red-first log paths of the amendments of `T-IGX-043-A`, `T-IGX-051-H` and `T-IGX-051-G` are absent from `write_set.extra_paths` in `rw_plan_bindings.v1.json`. They are bound by the settlement note before the prefix runs:
  - 043-A: `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-PLG-05_prefix_<sha8>.log`
  - 051-H: `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-DEBT-03_prefix_<sha8>.log`
  - 051-G: `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-TYP-05_prefix_<sha8>.log`
- This record claims no PASS, closure or verification.


## AF-L03 pre-PR review fixes (2026-12-04)

- Independent pre-PR review of `af-l03-ledger` returned FAIL: nine relayed approval lines were not in the signing-delegate grammar.
- Reverted by new commits (no history rewrite). `T-IGX-043-A`, `043-J`, `051-C`, `051-F`, `051-G`, `051-H`, `052-E`, `052-I` and `065-A` carry their earlier approval state and a decision note; the 2026-12-04 digests are unsigned and wait for a signing delegate.
- This supersedes the approval statements of the earlier AF-L03 records. The amendment texts of `043-A`, `051-H` and `051-G` and their ledger rows are kept.
- The Lifecycle state text below names `integrate/af-batch-1` as not pushed. That is superseded: the three settlements landed on `development` with PR #827 (merge `10db2bee615f445aee11408252398ea1a2bd189b`). The section itself is left unchanged, because editing it re-validates the legacy approval line of this ticket.
- This record claims no PASS, closure or verification.

## OP-B settlement: FRZ-TEN-02 and FRZ-DEBT-03 (2026-12-05)

- FRZ-TEN-02 (T-IGX-078-D): GA2R `RED_AT_PREFIX`; prefix `b4bae128f714827004b951598b3a8c2855471038`, fix and pin `88a9b095a07fae357614d14e2d3624c8eaad433a`; static emitter gate only.
- FRZ-DEBT-03 (T-IGX-051-H): GA2R `RED_AT_PREFIX` from the merged seeded run; prefix `7e7bb3d7d7af02a7881e4df8882a3e4993b22af7`, fix and pin `3bbb3381cfb4224268434f408dc132c84db1bc2f`; binding moved to NT-DEBT-03-1c.
- Integration must keep these commits (merge commit, no squash or rebase). Not formal FRZ/G2/IIAC/G6 closure.

## OP-B binding note: FRZ-BND-06 red-first logs (2026-12-05)

- Settlement note under T-IGX-043-J amendment A1 section 11.4: both log paths are bound before the prefix run (prefix `4bb21af586b51c7b5f15d5564a3ccc52e46cd6c0`, pin `4fad6fe94883e46317235a2cdc1ee108b304cf6a`).
- This record claims no PASS, closure or verification.

## OP-B settlement: FRZ-TYP-05 (2026-12-05)

- FRZ-TYP-05 (T-IGX-051-G amendment A1): GA2R `RED_AT_PREFIX`; prefix `27f6eff4c87078df1b3cf720e8fbf944d5f8f595` with the test file overlaid from `00c9832a67da464095238d7998ba831fea68f680` (fix and pin); witness NT-TYP-05-3.
- Validator corrective: a declared test overlay is also honoured when the prefix holds an older version of the test file, only if the overlay commit holds the witnessed blob and lies between prefix and pin. RED `454be0611fb7914d5c33443a0f6094fc5a5be91f`, GREEN `6127b4814c78a71299dd970519494e63dbfe3553`.
- FRZ-BND-06 is not settled and stays EVIDENCE_MISSING. The tracked runs (prefix `4bb21af586b51c7b5f15d5564a3ccc52e46cd6c0`, pin `4fad6fe94883e46317235a2cdc1ee108b304cf6a`) witness only the queue adapter offender. The requirement covers hosting, queue, MCP and HTTP transport adapters; the gate scope signed in T-IGX-043-J 11.3 does not read HTTP adapters such as `intergrax/debug/router.py`, `intergrax/debug/app.py` or `applications/local_workspace_application/serving/fastapi_router.py`, which import `RuntimeEventPersistence` from a governed namespace.
- FRZ-DEBT-04 stays EVIDENCE_MISSING: T-IGX-051-F section 9.3 disposition is not recorded.
- Integration must keep these commits (merge commit, no squash or rebase). Not formal FRZ/G2/IIAC/G6 closure.

## OP-B binding note: FRZ-DEBT-04 red-first logs (2026-12-05)

- Settlement note under T-IGX-051-F amendment A1 sections 9.4 and 9.5: both log paths are bound before the prefix run (prefix `cfba6798fb530b0808c518b5493c9194c7f22073`, pin `489a1313b6df0ad9778a6663fdb33ae88ff9cd28`).
- This record claims no PASS, closure or verification.

## OP-B settlement: FRZ-DEBT-04 (2026-12-05)

- FRZ-DEBT-04 (T-IGX-051-F amendment A1): GA2R `RED_AT_PREFIX`; prefix `cfba6798fb530b0808c518b5493c9194c7f22073`, fix and pin `489a1313b6df0ad9778a6663fdb33ae88ff9cd28`; witness NT-DEBT-04-3; identical test blob, no overlay.
- Owner plan authority: `PLAN_T-IGX-051-F.md` section 9.5 assigns the settlement of this row in the ledger files to T-IGX-073-E (section 9.4 covers the log path binding). The FRZ-TYP-05 settlement above rests on `PLAN_T-IGX-051-G.md` amendment A2.
- Section 9.3 precondition: Operator decision of 2026-12-05, variant A, relayed by the ARCH-FREEZE orchestrator session, recorded as exception EX-D6-05 in `PDC_EXCEPTION_REGISTER.md` (owner T-IGX-051-B). PDC-D6-R024 stays PARTIAL and the F-D6-10 gap stays open; no rating is accepted and no PASS is recorded.
- This supersedes the earlier statements that FRZ-DEBT-04 stays EVIDENCE_MISSING. FRZ-BND-06 stays EVIDENCE_MISSING for the reason recorded above.
- Integration must keep these commits (merge commit, no squash or rebase). Not formal FRZ/G2/IIAC/G6 closure.

## OP-B binding note: FRZ-BND-06 amendment A2 red-first logs (2026-12-06)

- Settlement note under T-IGX-043-J amendment A2 sections 12.5 and 12.6 (mandate M-002): both log paths are bound before the prefix run (prefix R2 `020c88d86976130393db8cf0b025bf2f3cbb8c8d`, pin G2 `c14e15f49793555c125215e0bbad0606c271e560`).
- This record claims no PASS, closure or verification.

## OP-B settlement: FRZ-BND-06 (2026-12-06)

- FRZ-BND-06 (T-IGX-043-J amendment A2): GA2R `RED_AT_PREFIX`; prefix R2 `020c88d86976130393db8cf0b025bf2f3cbb8c8d`, fix and pin G2 `c14e15f49793555c125215e0bbad0606c271e560`; witness NT-BND-06-1 (`test_nt_bnd_06_1_transport_adapters_hold_no_runtime_event_semantics`); identical test blob `18919b8d9d01010e8b7b824d10785882ab9186e2`, no overlay.
- The prefix failure names only `intergrax/debug/router.py` and `applications/local_workspace_application/serving/runtime_event_metadata.py`.
- Owner plan authority: `PLAN_T-IGX-043-J.md` amendment A2 (sections 12.5, 12.6, 12.9) assigns the settlement of this row in the ledger files to T-IGX-073-E; authorization is mandate M-002.
- This supersedes the earlier statements that FRZ-BND-06 stays EVIDENCE_MISSING. Recorded rows now 20 RED_AT_PREFIX, 0 EVIDENCE_MISSING.
- Integration must keep these commits (merge commit, no squash or rebase). Not formal FRZ/G2/IIAC/G6 closure.

## Write set

- `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`
- `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`
- `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`
- `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/`
- `scripts/governance/build_rw_plan.py`
- `scripts/governance/verify_rw_plan_phase_check3.py`
- `tests/unit/governance/test_build_rw_plan.py`
- `tests/unit/governance/test_verify_rw_plan_phase_check3.py`
- `tests/unit/governance/test_verify_rw_plan_phase_check3_op_b_closure03.py`
- `tests/unit/governance/test_verify_rw_plan_phase_check3_pre_g2_gate.py`
- `governance/tickets/T-IGX-073-E.md`

## Review

No review of the migration yet; recorded by the reviewer of the T-IGX-181-A pull request.

## Lifecycle state

in_progress

State history (kept from the earlier one-line value, which the lifecycle parser could not read): AF-W3-OP-B-TYP-SETTLEMENT-01 settled FRZ-TYP-01/03 OP-B rows; AF-W3-OP-B-DEBT-SETTLEMENT-01 settled FRZ-DEBT-02; AF-A1 (T-IGX-043-A) settled FRZ-EXE-02; AF-A3 (T-IGX-051-B) settled FRZ-SEC-06; all three integrated on `integrate/af-batch-1` (AF batch 1, merges with --no-ff, not pushed). FRZ-DEBT-03, the remaining OP-B obligations (open rows BND-06, DEBT-03, DEBT-04, PLG-05, TEN-02, TYP-05) and G2 open.
