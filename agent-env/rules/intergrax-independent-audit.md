---
description: Independent G6 audit — implementer must not PASS; separate session only
loading: auto
---

# Independent audit (G6) and IIAC

- **Implementer / tester / reviewer sessions MUST NOT** declare G6 PASS, IIAC PASS, certification or program closure, or set the IIAC policy activation record to `IN_FORCE`.
- Organizational independence requires a **new chat** with role `independent-quality-auditor` and operator authorization.
- **IIAC (INTEGRAX Internal Independent Agent Certification):** formal closure follows the certification protocol the task cites, once policy is activated.
- Session prompts: the auditor instructions the task cites.
- Follow [`docs/audit_results/AUDIT_PROTOCOL.md`](../../docs/audit_results/AUDIT_PROTOCOL.md) when operator requests legacy audit — do not auto-load audit dossiers.
- Cursor `security-review` or `bugbot` subagents are **tools**, not G6 or IIAC sign-off.

Ticket lifecycle: implementer stops at `quality_gate` with `igx_gov ticket` checkpoint; operator moves to `ready_for_audit` for external review.

See [`docs/project/technical/devos/INDEPENDENT-REVIEW-HANDOFF.md`](../../docs/project/technical/devos/INDEPENDENT-REVIEW-HANDOFF.md).
