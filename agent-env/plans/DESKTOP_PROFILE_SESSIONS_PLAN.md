# Claude Desktop profile compatibility for session-record binding

Mandate: Operator chat request 2026-12-07 (Execution Environment: remove the dependency of session identification on
the default Claude Desktop profile; one coherent fix on Sonnet; PR for Operator approval). `scripts/hooks/` is an
operator-tier protected path: the PR is Operator-merged. ARCH-FREEZE roadmap, M-002 and publication authorization
rules are out of scope.

- [x] Investigate `_session_reason()` and analogous assumptions
- [x] Spec + implementer (Sonnet) in `D:/Projekty/_wt/intergrax/desktop-profile-sessions` (branch `igx/desktop-profile-sessions`)
- [x] Independent review of the diff
- [x] Verify on real records: default profile (this session) and the `intergrax` profile ARCH-FREEZE case
- [x] Push, open PR for Operator approval

- [x] Audit follow-up F01 (fail closed on undeterminable profile) and F02 (redirected directories), same PR

Result: PR #1011 (head a371dc81a, independent review PASS on that SHA), Operator merge.
