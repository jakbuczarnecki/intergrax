# T-IGX-043-E — EQO-A remediation code wave, gate slice of FC-2: production capacity maintenance gate script

## Scope

Gate-meaning change, split out of `T-IGX-043-B` (FC-2) after the independent delegate review. Master-plan node `PT-FC2-E`, lane 3 of the RW train, merging after `PT-FC2`. It edits one maintenance gate script, `scripts/maintenance/check_production_capacity_adapters.py` (AUDIT-IDEAL-30.4), so that it asserts the fail-closed behaviour that the FC-2 product part introduces: capacity wiring without a cluster is reported unqualified and an in-memory backend never yields a passed probe (DP-29). The script is run by `scripts/gates/check_audit_ideal_gates.py`. Plan evidence was read at `origin/development` `7960ae7f6c82da60ca9acdc0ceebf63810002a42` and re-checked at the RW train head `05699b633cdb1318c215f6529e449420efc1382c` (contains `PT-WA`): both scripts and every product file the plan cites are unchanged. By reading, the capacity script is already red independently of FC-2 (it calls the wiring with a boundary-less governance on a PRODUCT profile, which raises, and an existing test pins that raise); part 1 covers repairing it. Write set (`RW_PLAN.md` appendix A1 block `PT-FC2-E` lists the two scripts, firm, counts 0 product / 2 firm / 0 conditional; this ticket holds the sandbox script out, so its write set has counts 0 product / 1 firm / 0 conditional, see `.tmp/session/arch-freeze/w3-packet-2/043-E/INPUT_043-E_amend1.md`): the capacity script and the ticket and plan files; no product path, no test file.

**Authority:** this is a gate-meaning change. Master-plan node `PT-G01` owns `scripts/maintenance/check_*` and states that a gate meaning change is not delegable; the approval line of this ticket follows the Operator's decision recorded in the published transcription (item 5 of "What message 3 covers" and addendum 4, OD-AF-22 wave-packet route) on a wave packet that names this ticket as a gate-meaning item. If the owner of `PT-G01` absorbs this edit, this ticket is withdrawn.

**Ruling recorded:** `docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_ANSWERS_CODE_WAVE_TRANSCRIPTION.md` (an orchestrator transcription, not an Operator signature): the Operator's personal ruling accepts both parts as drafted and allows the sandbox part to be ruled out separately without affecting `T-IGX-043-B`; the merge order B, then A, then C, then F is confirmed. Addendum 4 (2026-11-17) keeps that ruling and routes the approval line through the wave packet. Milestone `M1` is treated as confirmed for the program by the same record.

**Part 1 in, part 2 held:** part 1 repairs and strengthens the capacity gate, which is red at the current head independently of FC-2 (by reading; not executed). Part 2, the sandbox gate script `scripts/maintenance/check_sandbox_policy_wiring.py`, is withdrawn from this ticket and held: by reading it is green at the train head (not a base red) and turns red only under a sandbox guard that `T-IGX-043-B` (amendment 3) does not add. Its future owner is the fixer ticket of the sandbox residual, decided before the wave audit `PT-Q02` (plan section 1). **Dependency:** the product part of `T-IGX-043-B` has no dependency on this ticket. This ticket uses names defined by `T-IGX-043-B` (`CapacityBackendPosture`, `CapacityQualification`) and is re-aligned if they change. Whether the two scripts are IIAC-material (the impact matrix lists them as category 2 by the default enumeration pattern) and whether `check_audit_ideal_gates.py` runs in CI (no `.github` reference found) are UNVERIFIED. Nothing in this ticket claims closure, PASS, FRZ promotion or independent verification.

## Plan digest

Plan digest: 5c1a3d11cf7da01b3b5ff27d2e444ee74ad1b61b2bda7a2e8eba06ec43258acd

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-043-E.md`](plans/PLAN_T-IGX-043-E.md). The digest was computed with `scripts/governance/plan_digest.py` on the plan text; it must be recomputed after any edit of the plan.

## Approved

Approved: operator-delegate @ 2026-11-18T09:48:29+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_STANDING_DELEGATION_RECORD.md@881428fb231f34215a67364aa5788a4f2f986e83
Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

## Test contract

One process at a time under the shared test lock; none run when this ticket was drafted:

- `uv run python scripts/maintenance/check_production_capacity_adapters.py` (first on the unedited script for the red-first record, then edited)
- `uv run pytest tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py::test_audit_ideal_30_4_production_capacity -p no:cacheprovider`
- `uv run python -m scripts.governance.igx_gov ticket` before push
- Reviewer check: `git diff --stat` lists exactly the capacity script plus this ticket and its plan.
- The full runner `scripts/gates/check_audit_ideal_gates.py` is not part of this contract (broad); it needs a separate Operator authorisation. The independent mutation check (plan section 5, E-3) belongs to the wave audit at the exact wave SHA by a session that did not implement or review it.

## Out of scope

Every product path (`intergrax/`, `agents/`, `applications/`), every test file, `scripts/gates/check_audit_ideal_gates.py`, all other `check_*` scripts, `.github/`, `pyproject.toml`, `uv.lock`, the roadmap, the FRZ checklist, IIAC records, GitHub settings, production configuration, Docker, FRZ promotion, and the product guards themselves (`T-IGX-043-B`).

## Lifecycle state

quality_gate

## Implementer session

Implementer session: local_76769e42-cc2e-41d7-9cd1-274e79847690

## Implementation record

Written by the implementer outside the approval lines and outside the plan text.

- Branch `af2/pt-fc2-e`, cut from train head `37fd3e984` (contains the delegation record commit `881428fb2`); the signed ticket and plan are the first commit, unchanged apart from this field and section and the lifecycle state.
- Step 0: `CapacityBackendPosture`, `CapacityQualification` and the `backend_posture` keyword exist in the tree (`production_adapters.py`, `production_capacity_wiring.py`).
- E-1 (unedited script): exit 1, `ControlPlaneCompositionError` raised by `require_control_plane_mutation_boundary` (pre-existing failure, not caused by FC-2). Log `.tmp/session/pt-fc2-e/e1_unedited.log`.
- E-2 (edited script): exit 0 and the `OK` line. E-4 `test_audit_ideal_30_4_production_capacity`: 1 passed. ruff 0.15.20 check and format clean on the script. The plan has no S4 lint commit.
- Write set: the capacity script, this ticket and its plan (3 entries, 1 firm script, 3 negative cases as assertions in the script). No product path, no test file, no other `check_*` script.
- Not run here: E-3 (mutation check, audit only) and the full runner `check_audit_ideal_gates.py`.
- Residual: part 2 (`check_sandbox_policy_wiring.py`) is held; owner is the fixer ticket of the sandbox residual.

### AF-W3-PT-FC2-E-01 qualification settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC2-E | AF-W3-PT-FC2-E-01`. **Authorization:** read-only re-qualification of the existing production capacity maintenance gate on `development`; no gate-meaning change and no new gate-meaning approval. Historical `Approved` / standing delegation is not treated as authorizing a new meaning change. Operator capacity-gate content ruling remains in `OPERATOR_ANSWERS_CODE_WAVE_TRANSCRIPTION.md`. Base / execution SHA: `a9e759834779c27791de3a9bf052bb3a30db0274` (`HEAD` == `origin/development`). Plan digest unchanged: `5c1a3d11cf7da01b3b5ff27d2e444ee74ad1b61b2bda7a2e8eba06ec43258acd`.

**Preflight:** `SCOPE=CLOSED`; baseline ancestor check PASS; PT-WB / PT-FC2 predecessors present on train (`T-IGX-043-B` checkpoints `AF-W3-PT-FC2-01`, `AF-W3-PT-FC1-*`). Lifecycle remains `quality_gate`. Product delta: **NONE**. Gate script delta: **NONE**.

| Gate check | Contract (read-only) | Result |
|---|---|---|
| A — missing boundary | `ECP_BLOCKED_MISSING_BOUNDARY` via `ControlPlaneCompositionError` | PASS (asserted in `_check_missing_boundary`) |
| B — default posture, no cluster | `enabled`, `adapters is None`, no passed probe, `UNQUALIFIED_NO_CLUSTER` | PASS (`_check_default_posture_without_cluster`, `_cluster_url_removed`) |
| C — `CI_DETERMINISTIC` | `enabled`, adapters built, no passed probe, `CI_DETERMINISTIC_ONLY` | PASS (`_check_ci_deterministic_posture`) |

**E-1 historical evidence:** disposition superseded — was `E1_HISTORICAL_EVIDENCE_INCOMPLETE` (missing log on 2026-11-27 workstation); recovered under **AF-W3-FF-01** (see owner settlement below).

**E-2 current gate:** command `uv run python scripts/maintenance/check_production_capacity_adapters.py`; execution SHA `a9e759834779c27791de3a9bf052bb3a30db0274`; exit **0**; OK line emitted; all three checks executed. Evidence **LOCAL_ONLY:** `.tmp/session/pt-fc2-e/af-w3-pt-fc2-e-01/e2_current_gate.log` SHA-256 `b5bbd5dba2600d1716c8e2ccfe84fef3a71978a71f5ce34dd268716717505f22`.

**E-3 mutation check:** `AUDIT_ONLY_NOT_EXECUTED` (PT-Q02).

**E-4 regression:** node `tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py::test_audit_ideal_30_4_production_capacity`; command `uv run pytest … -q -o cache_dir=D:/Projekty/_wt/_scratch/af-w3-pt-fc2-e-01/cache` under `D:/Projekty/_wt/_locks/pytest.lock` (stale lock PID 37088 removed after dead-process check); execution SHA `a9e759834779c27791de3a9bf052bb3a30db0274`; **1 passed**, 0 failed, exit **0**. Evidence **LOCAL_ONLY:** `.tmp/session/pt-fc2-e/af-w3-pt-fc2-e-01/e4_regression.log` SHA-256 `86b26a93b5d572b2cdbec4e7c817877e05149bbabfa98866a18a504d399a9dff`.

**Environment isolation:** no live Kubernetes, Celery, Docker, or vendor qualification; `_cluster_url_removed` restores env in `finally`; no capacity mutations on external infra.

**Static / governance:** Ruff check + format PASS on gate script (unchanged). `verify_rw_plan_phase_check3.py` exit 0; `--pre-g2` exit 1 (11 OP-B `RED_FIRST_EVIDENCE` obligations, expected). `verify_arch_freeze_plan_traceability.py` PASS. `igx_gov ticket` PASS. Workspace `git diff --check` exit 2 (foreign trailing whitespace in EQO closure JSON, not in write-set); staged write-set diff check PASS at commit.

**Preserved program state:** `RED_AT_PREFIX=22`, `EVIDENCE_MISSING=11`, `RED_FIRST_OUT=5`, `RED_FIRST_LATER_WAVE=1`, `OP_B_PENDING=11`, `RED_FIRST_EVIDENCE=INCOMPLETE`, `FRZ_EXE_02=EVIDENCE_MISSING`, `FRZ_PLG_05=EVIDENCE_MISSING`, `STRICT_HOST_AUTHORITY=OPEN_RESIDUAL`, `SCOPE=CLOSED`, `PT_Q02=PENDING`, `G2=OPEN`, `RB2=NOT_PERFORMED`, `FRZ_PROMOTION=NONE`, `SANDBOX_PART=HELD`, `CAPACITY_GATE_MEANING_CHANGED=NO`, `IIAC=NOT_REACTIVATED`.

**Verdict:** `QUALIFICATION_SETTLEMENT` — existing gate contract verified and re-executed green on current `development`; not independent PASS or ticket DONE.

### AF-W3-FF-01 owner settlement — R17 DIRECT-01 (2026-11-30)

Session: `INTEGRAX | ARCH-FREEZE | W3 | FINISH-FIRST-01-PT-FC2-E`. Batch `AF-W3-FF-01`. **Baseline SHA:** `1ae4f0e5f6b00938791446db3c1a43ab3f35401f` (ancestor check PASS). **Approved plan digest:** `5c1a3d11cf7da01b3b5ff27d2e444ee74ad1b61b2bda7a2e8eba06ec43258acd` (recomputed PASS). **Publication mode:** `DIRECT_DEVELOPMENT`. Write set this pass: this ticket only; capacity script unchanged at implementation commit `85d12790f5387c322624005d0910daeb0c1c1b92`.

**Predecessors:** `T-IGX-043-B` FC-2 product landed on train (`8ce3a77eb` RW-bindings sync is ancestor of baseline). `T-IGX-043-H` PT-WB package on train (W-B delivery checkpoints). No new gate-meaning edit; no FRZ or roadmap mutation.

**Implementation disposition:** `IMPLEMENTATION_ALREADY_LANDED` — part 1 capacity gate edit is on `development`; owner evidence package completed (E-1 replay + settled E-2/E-4). Not `DONE`, not independent PASS, not FRZ promotion.

**E-1 (red-first, unedited script):** disposition `E1_REPLAY_COMPLETE`. Source blob `d72a45432a7dce17db49c3e25f24b1364be58d69` from parent `5c17b13d03435e0782012e3fe26c0b598a4202a8` (pre-correction tree); extracted to `.tmp/session/af-w3-ff-01/e1_original_check_production_capacity_adapters.py` (blob identity verified). Command `uv run --no-sync python .tmp/session/af-w3-ff-01/e1_original_check_production_capacity_adapters.py` against integration tree at execution SHA `1ae4f0e5f6b00938791446db3c1a43ab3f35401f`; exit **1**; `ControlPlaneCompositionError`: production capacity wiring requires `ControlPlaneMutationAuthorizationBoundary` (`require_control_plane_mutation_boundary`). Pre-existing failure, not FC-2 regression. Evidence **LOCAL_ONLY:** `.tmp/session/af-w3-ff-01/e1_unedited.log` SHA-256 `bef74e7b9e26565e72fcf29db92cc4b54ba266e1921e8b30e3a0bb9f44b863bb`. Supersedes `E1_HISTORICAL_EVIDENCE_INCOMPLETE` in AF-W3-PT-FC2-E-01.

**E-2 (edited gate):** disposition `WITNESS_REUSED_COMPATIBLE` — no changes under `scripts/maintenance/check_production_capacity_adapters.py` between witness SHA `a9e759834779c27791de3a9bf052bb3a30db0274` and baseline `1ae4f0e5f6b00938791446db3c1a43ab3f35401f`. Accept oracles: missing boundary refused; no cluster → `UNQUALIFIED_NO_CLUSTER`; `CI_DETERMINISTIC` never reports passed probe. Witness: `.tmp/session/pt-fc2-e/af-w3-pt-fc2-e-01/e2_current_gate.log` SHA-256 `b5bbd5dba2600d1716c8e2ccfe84fef3a71978a71f5ce34dd268716717505f22` (exit 0, DIRECT-07 / AF-W3-PT-FC2-E-01).

**E-3:** `AUDIT_ONLY_NOT_EXECUTED` (PT-Q02 independent audit).

**E-4 (regression):** disposition `WITNESS_REUSED_COMPATIBLE` — no changes under `tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py` between witness SHA and baseline. Witness: `.tmp/session/pt-fc2-e/af-w3-pt-fc2-e-01/e4_regression.log` SHA-256 `86b26a93b5d572b2cdbec4e7c817877e05149bbabfa98866a18a504d399a9dff` (1 passed, exit 0).

**RW train landing:** `NOT_SYNCHRONIZED` — plan §8 and this ticket write set exclude `RW_PLAN.md` / generated bindings; no separate published authority for a factual `PT-FC2-E` RW transaction (cf. `T-IGX-043-B` binding sync `8ce3a77eb`). Residual authority: Operator-authorized RW landing transaction outside this owner pass.

**Preserved program state:** `PT_Q02=PENDING`, `G2=OPEN`, `RB2=NOT_PERFORMED`, `FRZ_PROMOTION=NONE`, lifecycle `quality_gate`, sandbox part **HELD**.

**Owner verdict:** `R17_IMPLEMENTATION_PACKAGE_COMPLETE` — implementer evidence settled on `development`; independent wave audit and unauthorized RW sync remain outstanding.

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: capacity slice. Residuals: E-3 mutation check not run; sandbox part held; RW plan not synced.
