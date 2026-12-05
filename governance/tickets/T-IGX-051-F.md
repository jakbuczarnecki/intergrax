# T-IGX-051-F — T-AF2-RW-GATES (W3)

Train node **T-AF2-RW-GATES**, ticket **T-IGX-051-F** per `MEP-AF2_v2.1.md` W3 table (`SCOPE`, `PT-WA`; PROD + NONPRODUCT).

## Scope

Close the RW-GATES gaps recorded at HEAD `fc2ccb73dea161156d067019548f88e08f033fd9` in `gate_presence.md` while preserving what is already **PRESENT**: stage-plus-ticket promotion gating (`intergrax/runtime/architecture/agent_promotion.py`, `scripts/gates/check_mvp_promotion_gates.py`, `scripts/gates/check_agent_promotion_eval_gate.py`), `RuntimeEvent` schema (`intergrax/contracts/runtime_event.py`), and eval digest contracts (`intergrax/contracts/evaluation_contracts.py`, `intergrax/runtime/evidence/eval_evidence_contracts.py`).

**Deliver (MEP row T-AF2-RW-GATES acceptance):** gate bound to stage plus ticket; one canonical scenario `get_steps` signature; runtime event payload schema reconciled; digest enforcement where still advisory; NOT_COMPOSED reachability gates that **raise** when a gated capability is composed without its contract (today `intergrax/applications/_shared/deploy_activate_pipeline.py` is pass-through only).

**MEP remediation map (allocation quote):** EX-D5-03, EX-L-01/11/13, EX-D3-04 (`get_steps(context)`), D1-R015, D5-R002, D6-R015 → owner node T-AF2-RW-GATES.

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-F.md`.

## Plan digest

Plan digest: 858051f895860365f2627ebd0198fb0088772d3ee549d065fd0acd54092fb8e8

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-051-F, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-05T08:41:18+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_ddcf54c3-0c4e-4547-8126-cd958d716ebf

Superseded approval (historical; ticket `Plan digest:` line before this signature was `02b2a24145a17bd89d1627ec0fdfd73bb4dd0179895f61b385c2d5fc21384eaf`): operator-delegate @ 2026-12-04T19:27:29+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556 | Delegate session: local_2ab6fe88-c831-4fa5-a4fc-5fb2cd0d84b7

Superseded approval (historical; ticket `Plan digest:` line before this signature was `8c9936aaecb16009aed52a3e743393dd293755d897c9cd169baace54ace5b91b`): operator-delegate @ 2026-11-24T18:15:00+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/continuation/OPERATOR_DECISIONS_AUTONOMY.md@0889a64bf93003548b73e3e282b09e3bc0be20b8 | Delegate session: package-c-publication

## Implementer session

Implementer session: local_3271e255-3e28-4a68-bff2-fc03f72acb0e

## Test contract

After plan approval, one verification step at a time per `intergrax-core` test budget:

- Negative: unrelated governance ticket → promotion **DENIED** (`NT-RW-GATES-PROMO-DENY` or equivalent named in the approved plan).
- Negative: corrupted eval signature or digest → verification **DENIED** (`NT-RW-GATES-DIGEST-DENY`).
- Negative / reachability: composing a feature that is **NOT_COMPOSED** without satisfying the gate contract → **raises** (not pass-through) (`NT-RW-GATES-NC-RAISE`).
- Regression scope: existing promotion gate tests, eval digest tests, and runtime-event observability tests listed in the approved plan §7.
- Contract typing wave-packet check if any `intergrax/contracts/**` path is edited (OD-AF-11; otherwise N/A).

Exact pytest paths and gate script invocations are defined only in the approved plan.

## Out of scope

- Mass typing remediation on `intergrax/contracts/**` (owner **T-AF2-RW-TYP**, ticket **T-IGX-051-G**, OD-AF-11).
- Dependency batch / `uv.lock` port (`T-IGX-051-H`; see `deps_051h_disposition.md` in prep pack).
- Supply-chain, tenant, trust, recovery, and OBS train nodes outside the MEP T-AF2-RW-GATES write set.
- FRZ stage promotion, G6 PASS, merge to `development`, or IIAC re-pin.
- Copying an external roadmap or prior signed draft from outside this repository into tracked trees.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-051-F. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Lifecycle state

in_progress

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-DEBT-04 | NT-DEBT-04-1, NT-DEBT-04-2 |
| FRZ-REG-09 | NT-REG-09-1, NT-REG-09-2 |

Planned test files still outside the extracted write set: `tests/unit/architecture/test_rw_gates_gate_completeness.py`. **AF-W2-CLOSURE-03:** `tests/unit/architecture/test_rw_gates_partial_inventory.py` (NT-DEBT-04-1) is declared in `PLAN_T-IGX-051-F.md` §3c and the RW plan write set (distinct from eval-digest guard).

FIND-AF2 mapping that names this ticket: FIND-AF2-13.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.
