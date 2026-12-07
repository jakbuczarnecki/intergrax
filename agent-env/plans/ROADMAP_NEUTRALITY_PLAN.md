# Roadmap neutrality of the Execution Environment

No mandate applies (layer A paths are excluded from every mandate; none is invented). Authorization: Operator chat request 2026-12-07
"STRICT ROADMAP NEUTRALITY", one coherent change, Operator-merged PR. Ref trailer: `Ref: governance/tickets/T-IGX-012-A.md`.
Worktree: `D:/Projekty/_wt/intergrax/roadmap-neutrality`, branch `igx/roadmap-neutrality` from origin/development 2675decd5.
Do not touch: `scripts/hooks/igx_bash_guard.py` (PR #1011), MATERIAL_GOVERNANCE_PATHS (`iiac_activation_gate.py` L55-68),
any roadmap document, `governance/mandates/`, `.cursor/publication/*.json` (Operator authorization records = data).

## Principle

The Execution Environment (EE) says HOW; the Operator-assigned task and its canonical sources say WHAT. Adding,
removing, renaming, moving or rebuilding a roadmap never changes the EE. Universal intake: task (message, SPEC or
ticket) -> its mandate `requirements:` (path@version) -> documents the task cites, read at the pinned versions.
Historical obligations: a task that cites a historical decision, legacy approval, legacy profile or SDD enrollment
reads that cited record at `origin/development`; nothing historical is loaded by default.

## Audit inventory (base 2675decd5)

Agent instruction surfaces:
- A1 `agent-env/skills/igx-devos-package-delivery/SKILL.md` L70-121: domain table (4 roadmaps, 10 product paths),
  "Legacy roadmap profile" naming 4 roadmaps and OD-DEVOS-DELIVERY-RESUME-01 / -SIMPLIFICATION-01 / OD-SDD-CONTROLLED-FALLBACK-01 /
  OD-DEVOS-AUTONOMY-01, "Correction CI evidence (T-IGX-099-A only)".
- A2 `agent-env/rules/intergrax-env-vendor-qualification.md` (auto): PLATFORM_ENTERPRISE_COMPLETION_ROADMAP, freeze checklist,
  vendor neutrality evidence, PROD_Q inventory paths; `FRZ-*`, R7-Q/PROD-Q program statuses.
- A3 `agent-env/rules/intergrax-independent-audit.md` (auto): three qualification-tree paths (IIAC protocol, record, session B prompt).
- A4 `agent-env/rules/intergrax-iteration.md`: `docs/project/maintainers/plans/satellites/`, default hub PLATFORM_FOUNDATION.md.
- A5 `agent-env/rules/igx-cursor-direct-execution.md` (cursor-always, default Cursor context): "T-IGX-100-A D0-3 for W4".
- A6 `agent-env/rules/intergrax-english-only-commits.md` (always, L0): "EQO and autonomous agents".
- A7 `agent-env/rules/intergrax-scenario-factory.md` (auto) + 8 `sfx-*` skills + 6 `sfx-*` agents: product toolkit with
  roadmap gate ("after ARCH-FREEZE CLOSED and GATE-SFX-ENTRY"), plan path PLAN_T-IGX-037-E, SCENARIO-FACTORY-X, OD-SFX-07,
  T-IGX-037-C, product asset paths (schemas, capability inventory).
- A8 `.cursor/rules/od-af-int-a.mdc` (hand-written, ARCH-FREEZE integration exception OD-AF-INT A, rw-train).
- A9 `.cursor/agents/igx-integrator.md` (hand-written): OD-AF-INT A in description/body.
- A10 `coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md`: canonical starting points per domain; `coordination/README.md`
  section heading "ROADMAP PROGRESS" (generic, keep wording neutral).
- A11 `docs/project/technical/devos/`: DELIVERY-LAYER.md (M-002/ARCH-FREEZE rows, ARCH_FREEZE_ROADMAP example),
  CURSOR_OD_AF_INT_A.md (whole doc), AGENT-OPERATING-LAYER, CURSOR_SOFTWARE_FACTORY, EVIDENCE-AND-CERTIFICATION,
  INDEPENDENT-REVIEW-HANDOFF, TOKEN_ECONOMY, TOKEN_ECONOMY_CONTEXT_INVENTORY (1-2 concrete refs each).
Code (domain-selected behaviour):
- C1 `scripts/governance/file_exchange_contract.py` L28 `DOMAINS = (4 roadmap slugs)`.
- C2 `scripts/governance/check_file_exchange.py` L261-264 roadmap -> prefix map (AF/EC/II/AHE).
- C3 `.codex/hooks/igx_codex_guard.py` L38-46 `ROADMAPS` name/alias map for Coordinator assignment.
- C4 `scripts/cursor/igx_publish_candidate.py` L35/L137 and `scripts/cursor/igx_integrator.py` L22/L52-63: hard-coded
  `arch-freeze/rw-train` target and ARCH_FREEZE path/token denylist.
Kept, out of gate scope (reported): legacy-ticket compatibility in `agent_merge.py` / `ticket_approval.py` /
`verify_*` (pre-mandate tickets), IIAC scripts (ACT-N11), `igx_gov/sdd_evidence.py` T-IGX-099-A correction profile
(explicit `sdd ci-read` only), roadmap-owned qualification verifiers (`verify_rw_plan_phase_check3.py`, `build_rw_plan.py`,
`arch_freeze_*`, `verify_arch_freeze_plan_traceability.py`), `.cursor/publication/*.json` records, ticket-ID provenance in docstrings.

## Steps

- [x] S1 Gate + code neutrality (implementer 1): new `scripts/governance/roadmap_neutrality.py`, wired into
  `sync_agent_env.py --check`; C1-C4 made data/structure driven, fail-closed; tests incl. synthetic/renamed/moved roadmap,
  task without roadmap, negative tests.
- [x] S2 Text neutrality (implementer 2): A1-A11, universal intake + conditional historical read in package-delivery,
  SFX declared product toolkit (explicit-only), regenerate adapters, gate green, L0 not larger.
- [x] S3 Independent review (igx-reviewer) against acceptance criteria; fix round if needed.
- [x] S4 Push, open PR (Operator merge), verify headRefOid; report L0 before/after (before: 8084 bytes).
