# IIAC certifier record - ARCH-FREEZE RB-2 at G7 round (AFS-W7-05-P136)

- Role: certification-governance-agent, certifier_session_id `a52480d181289aa81`.
- Stage: IIAC-GOV-1, policy IIAC-2026-11-05.1, audited G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53` (tree `b98703dd6ed735b4cfa1b2fb7a8e4a9f3db9c625`), prior audited G6 `ac333eac83a428f0db1f986fe63234cfb826320f`. G2 pinned by the delegate under OD-AF-51 (record OD-AF-58), not ratified by the Operator. This record does not ratify or pin it and activates nothing.
- Verdict certified: PASS, with the check 6 limitation below.

## Auditor artifacts taken over (sha256 of the copies, equal to the values given)

- Dossier `e83f7bc0a7d44d162fc7efa434c26e9c01643b74632fe33a9d346fe8fee6beb0`
- Findings `ba523703f02e8776154e0fff1c14c90a431f8d739e43e1c70a1ac8e22826f0f8`
- Handoff record `d872cf7e53000266afb004782a89e90f8c652762f8116141b17466ba9d00e453` as taken over. Exactly one edit followed: the two lines "to be bound by the certifier" now hold `a73ba1ce0048f5fc1` and `a52480d181289aa81` (`diff` against the auditor's file shows only these); sha256 after binding `9222a5794bc371247de24a3a8cbcb9e7bce2b9d0810cec1ae7192bc3508dec23`. The four digested files are byte-identical.
- audit_scope.json `796abdf16c2cfeb04dd9ec4fcd787ba985179ebcca805989e9a246bdea5ffb56`
- test_matrix.txt `2e55e1e952a3ffc4ec8cda54d74e24e324c85c7ed3ad49b865e3fc850a63dd09`

## Checks

1. Template conformance: OK with notes. Compared with `g6/` and with `git show --stat ef302ea8da ecae3ff92e` (seven evidence files published first; the activation commit then rebound the two publication SHAs and LIM-publication in the manifest). `audit_scope.json` field names equal g6. The findings JSON has the g6 field names except `superseded_binding`, which belonged to the g6 delta round. The dossier keeps the header table and the authority, scope, matrix, findings and limits parts, with a pin state row added and the body organised commit by commit. The matrix has runs (a) to (e); g6 also had (b2) and (f). The handoff record has the g6 headings.
2. Binding: OK. SHA, tree and prior SHA in `audit_scope.json` match; G6 is an ancestor of G2; G2 is contained in the fetched `development`.
3. Scope completeness: OK. Own recomputation over the held paths: 64 files; `audited_write_set`: 64 entries, 64 unique; no difference in either direction.
4. Test matrix: OK with notes. (a) exit 0, 117 passed, 1 skipped; (b) exit 0, 82 passed; both with command and HEAD `f8085e40`. (e) has command and exit 0; its SHA is the audited commit of the file header, not a per-run line. (c), (d), (d2) are git comparisons with SHAs or the alias G6 and counts, without recorded exit codes; own recomputation agrees on the 63 files of (c) and the one script of (d). The certifier ran no tests.
5. Consistency: OK. Dossier, findings and handoff record say PASS; 0 BLOCKER, CRITICAL, MAJOR, MINOR; 4 INFO (F-G7-01 to F-G7-04), each with severity and evidence.
6. Role separation: OK with limitation.
   - Own check: `aed9407bdd783b333` and `a52480d181289aa81` differ and are none of the 14 implementer sessions in the handoff record, the design session `aff8fbe4431fdab43`, the G2 pin delegate `af4cbc38c95855f1f`, the PT-Q02 auditor `a6a2e5eaa43e89142` or the activation delegate `a8224400705dd4ee5`.
   - NOT DETERMINABLE by the certifier: the auditor worktree HEAD and status. The HEAD read was refused: "This agent is isolated in the worktree D:\Projekty\intergrax\.claude\worktrees\agent-a52480d181289aa81, but this command runs git outside it, in the shared checkout or another worktree (D:\Projekty\intergrax\.claude\worktrees\agent-aed9407bdd783b333). Refusing to run it — a worktree-isolated agent's git commands must stay in its own worktree. Run the equivalent there, without that path." It was not retried, and the status command of the same form was not attempted.
   - Relayed evidence: the certifier order states that the orchestrating session ran both checks: HEAD of the auditor worktree equals G2, and status shows only the untracked `RB-2/g7/` directory. No raw output, time or exit codes were given.

## Manifest and verifiers (own runs, from the certifier worktree `<W>`)

`<M>` = `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g7/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G7.json`, sha256 `eb2f7d3904f6f97e288976996f4ca7b8e2b4b1852909f454c62641555544e4bb`.

- `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo <W>` : exit 0, `verify_iiac_audit_manifest: PASS`.
- `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo <W>` : exit 0, `verify_iiac_role_separation: PASS`.
- The four manifest digests are the sha256 of the files at the manifest paths (computed by the certifier).
- Not shown by the validators: audited and audit execution SHAs are equal, so the product write-surface diff was not exercised; neither validator binds the digests to file bytes.
- `verify_iiac_manifest_artifacts.py` is not the certifier's step; not run, not claimed.
- Publication SHAs hold the audited SHA as placeholders; the publisher must rebind them (the activation gate rejects a `certification_publication_sha` equal to the audited SHA).

## Note for the activation step

No Operator decision on the activation of this round exists at certification time. The activation gate compares the delegate with the single `implementation_session_id` only; separation of the activation delegate from the other implementer sessions is a process obligation, not enforced by the gate.

## Refusals and deviations in this round

- The refusal quoted under check 6.
- The first switch to G2 was refused by git because of the untracked g6 copies of the previous round. Six were byte-identical to the committed files; the g6 manifest copy differed only in the two publication SHAs and LIM-publication (it equals the version first published in `ef302ea8da`). All seven were moved to `.tmp/rb2g6_local_copy/`; nothing was deleted.

## Limits

- `process_enforced` assurance level; sets no ARCH-FREEZE ladder rung.
- Commits carry no session ids. The certifier did not re-audit the product and read no CI results.
