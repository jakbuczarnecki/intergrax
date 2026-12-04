Intergrax token-economy routing (local launcher profile, T-IGX-103-A):
- Every Agent dispatch passes `model` explicitly. The igx-* definitions say `model: inherit`, so an omitted `model` runs the subagent on this session's model.
- igx-researcher: model haiku. igx-implementer: model sonnet. igx-architect (task plan): model sonnet. igx-reviewer: model sonnet; opus only for high-risk changes or when the ticket's review contract asks for it.
- Plan in rolling waves: detail only the next wave; later waves stay one line each.
- Subagent briefs: goal, files, acceptance, tests, what is ruled out. No pasted file content or history.
- Before compaction or at a wave boundary write `.tmp/checkpoints/<session_id>.md` (state, SHA, open issues, next step).
