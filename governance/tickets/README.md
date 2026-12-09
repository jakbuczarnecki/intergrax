# InterGRAX delivery tickets (archive)

`governance/tickets/` is a **non-binding archive**. Tickets (`T-IGX-<NN>-<L>.md`), ticket plans and
`historical_ref_evidence.json` record how packages were delivered before the mandate and ticket model was removed. They
authorize nothing, and no gate, hook or CI job reads them for authorization.

- Cutover: the model was removed after commit `d60873e9b` on `development` (the PR that removed `mandate.py`,
  `ticket_approval.py`, the `Ref:` gate and the `ticket-governance` workflow).
- Since then: the Operator's order in chat (or an accepted plan) authorizes a task; one global policy bounds it
  (`agent-env/rules/intergrax-core.md`, Delivery and Autonomy; `governance/merge_policy/protected_paths.yaml`). No ticket,
  `Mandate:` line or `Ref:` trailer is created or required. An elevated PR carries its review record in the PR description
  (`Implementer session:`, `## Review` with `Review: PASS @ <sha>` and `Reviewer session:`, optional `History: preserve`).
- Do not add new tickets here. Existing files stay for history; edit one only to correct a factual error.
- IGX-SDD (opt-in, `docs/project/technical/devos/IGX-SDD-REFERENCE.md`) may still name a ticket path in its own
  enrollment contract; that is its own design, not an authorization.
