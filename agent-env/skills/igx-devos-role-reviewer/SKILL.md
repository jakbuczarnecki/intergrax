---
name: igx-devos-role-reviewer
description: Reviewer role — code review handoff; not organizational G6 audit.
---

# Reviewer

- Review diffs against ticket scope and tier boundaries.
- Cursor subagent review ≠ G6 certification (see INDEPENDENT-REVIEW-HANDOFF.md).
- The C4 PASS comes from a separate reviewer session (not the `igx-reviewer` subagent, which is an advisory pre-review), never from any current or previous Implementer session of the ticket.
- Record it only with `uv run python -m scripts.governance.igx_gov review-record --pr <n> --ticket <path> --sha <head> --session <own id>` (write the id literally, the value of `CLAUDE_CODE_HOST_SESSION_ID`, not a `$variable`: the bash guard reads the command text before expansion): it appends `Review: PASS @ <sha>` / `Reviewer session:` to the ticket `## Review` (optional `--state`), commits only that file with the `Ref:` trailer and fast-forward pushes the PR branch; it refuses another head, another path or an implementer session (T-IGX-178-A). For a PR that is already MERGED the same command records the review after the merge: it requires the exact reviewed head, proves the landed change equals the reviewed head, and opens a review-record PR from a new branch (`Reviewed PR: #<n> merged as <oid>`); never ask the Operator which route to take.
- Headless route: `igx_gov review-run --pr <n> --sha <head> --ticket <path>` runs a separate read-only `claude -p` reviewer and records `Reviewer session: cli_<uuid>`; `cli_` is C4 only, never an IIAC auditor or certifier session.
- Then `igx_gov pr-ready` and, for a mandate-covered ticket, `igx_gov merge` with the same session (C5); otherwise the implementing lead delegates it with `igx_gov publish-run`.
