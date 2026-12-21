# DECISION - OD-AF-44 (AFS-W7-05) INV-17 single-round tool-planner exception and erratum to OD-AF-40

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (harness scope rulings before the M3^5 pin) |
| **Basis** | Decision source: Operator chat 2026-12-21T12:44:42Z. Answer (verbatim, Polish): "Zatwierdzam wyjątek dla INV-17 i erratę do OD-AF-40". English translation (by the transcriber, not the Operator's words): "I approve the exception for INV-17 and the erratum to OD-AF-40." The question text put to the Operator is not part of this record. Precedent: [`OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md`](./OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md). |
| **Date** | 2026-12-21, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED: Operator chat decision 2026-12-21T12:44:42Z, answer verbatim: "Zatwierdzam wyjątek dla INV-17 i erratę do OD-AF-40". This is an acceptance, not evidence. Publication of this record certifies nothing.

## Rulings

1. **INV-17 exception (single-round tool-planner turn)**: the default single-round tool-planner turn (`max_tool_iterations = 1`, no pinned skill instructions) calls the model without Context Engineering (CE) assembly. It is accepted as an explicit exception to INV-17. Code facts read in the tree at the time of this record:
   - `intergrax/runtime/nexus/tools/tool_loop.py`, `run_bounded_tool_loop_async`: CE assembly runs when `max_iters > 1` (`run_ce_bounded_tool_loop`) or when `state.skill_prompt_instructions` is present (`assemble_iterative_tool_planner_messages`); otherwise `planner_input` goes straight to `run_bounded_tool_loop`.
   - `intergrax/runtime/nexus/context/iterative_bounded_tool_loop_policy.py`: `require_context_engine_for_iterative_bounded_tool_loop` returns at once on `if max_iterations <= 1: return`.
   - `intergrax/runtime/execution/host_runtime_config.py`: defaults `max_tool_iterations = 1` and `tools_context_scope = ToolsContextScope.CURRENT_MESSAGE_ONLY`.
   - `intergrax/runtime/nexus/tools/tool_planner_input.py`: with `CURRENT_MESSAGE_ONLY` only the current user message is passed (no history).
   - A grep of `agents/` and `applications/` found no host that sets `max_tool_iterations` or `tools_context_scope`; no host in the repository overrides either default.
   - ADR-TOOL-002 keeps the single pass as the backward-compatible default.

   Disclosed limit: with `ToolsContextScope.CONVERSATION` or `FULL` a host would send conversation history to the planner, which would also bypass CE. The gap stays in the product as a recorded limitation. Reopen trigger: a shipped host sets a `tools_context_scope` other than `CURRENT_MESSAGE_ONLY` with one round. G2 `a07699795568a1778e1e7a49528eaccc4d3ee721` (OD-AF-43) is kept. Rejected option: a product change before the pin (new G2, repeated RB-2 evidence, activation and CI).
2. **Erratum to OD-AF-40 (rows EDER-D-0364 and EDER-D-0393)**: the reasons and reopen triggers of the two rows were swapped in the OD-AF-40 record. Corrected:
   - **EDER-D-0364**: trusted history-evidence inventory is not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record). Reopen if a trusted history-evidence claim is made.
   - **EDER-D-0393**: stable CREATE identity is implemented (recorded run 23 passed at 1bf97ce8); an independent audit of it is missing. Reopen if the stable CREATE identity is claimed as independently audited.

   Both rows remain accepted limitations (`EXCEPTION_ACCEPTED`); disposition, lifecycle, severity and counters are unchanged. The OD-AF-40 record is not rewritten: its two rows carry a visible erratum pointing here.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row is marked PASS by it.
- Applied to the documents by the AFS-W7-05 change `afs-w7-05-od-af-44` (commit `c929cd04a5`); the repository holds these changes: this record, the OD register row, `HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md` and `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (INV-17 rows), the erratum notes in the OD-AF-40 record and in `arch_freeze_program/eder_triage/EDER_SETTLEMENT_RECORD_AFS_W7_10.md`, and the swapped reason and reopen fields of the two rows in `enterprise_debt_register/register.jsonl`. The change holds no dated notes in AFS-W7-17 or independent-verification records; an earlier version of this line named them and was wrong.

## Not decided here

RB-2 activation, a new G2, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status. This decision does not approve FCS, M3, ENTRY or CLOSED.
