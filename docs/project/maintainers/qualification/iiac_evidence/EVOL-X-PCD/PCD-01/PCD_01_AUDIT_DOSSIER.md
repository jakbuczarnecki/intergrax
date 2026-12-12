# EVOL-X post-closure delta PCD-01 - independent audit dossier

- Ticket: `T-IGX-101-A` (plan `governance/tickets/plans/PLAN_T-IGX-101-A.md`, step 4; design
  `agent-env/plans/EVOLX_A11_POST_CLOSURE_REAUDIT.md`).
- Auditor: `subagent:independent-quality-auditor:PCD-01` (agent `independent-quality-auditor`), fresh session,
  read-only on code and tests. Not the implementer of T-IGX-101-A; not the author of 8d8276c99, 1de7e69ea, e419b4d5b,
  016763f1e or ae71b803f.
- Implementer session under audit: `subagent:igx-implementer:T-IGX-101-A`.
- Pre-designated certifier session: `subagent:certification-governance-agent:PCD-01`.
- Audited SHA X (`delta_audited_sha`): `ae71b803f41bec84353cf9e8a2b776b3cfdb7224` (`git rev-parse HEAD` in worktree
  `_wt/intergrax/evolx-frz-restore`, branch `sdd/evolx-frz-restore`, verified before any work).
- Base (`audited_implementation_sha` of the closed EVOL-X manifest): `3c4a641b3e48a13f437e830a0562e2a80b03aabb`.
- Verdict: **PASS_SCOPED** (scope: the three covered paths of S1 and the lane diff of S2; no blocking finding).

## S1 - path delta 3c4a641b..X

`git diff --name-only 3c4a641b X -- <all EVOL_X_AUDITED_SCOPE prefixes>` lists exactly:

- `testing_support/change_safety/discovery/closed_world.py`
- `testing_support/change_safety/discovery/closed_world_gates.py`
- `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json` (new)

Commits: 8d8276c99, 1de7e69ea, e419b4d5b. `git diff --ignore-cr-at-eol --stat` over the two Python files: 241
insertions, 1 deletion (the `functools` import line). The rest of the raw closed_world_gates.py diff is a CRLF to LF
normalisation.

(a) **CW-12 baseline = ACCEPTED ids at the base: holds.** Baseline `accepted_exclusion_ids` = X-01..X-05.
`tests/qualification/evol_x/data/exclusion_register.v1.json` at 3c4a641b: X-01..X-05 `ACCEPTED`, X-06/X-07
`IN_SCOPE_CLASSIFIED`. The live register is byte-unchanged 3c4a641b..X. No widening. The baseline's
`source_commit_sha` be0ce70d39b0 is not an ancestor of the base; it is provenance text only (not read by the gate) and
its register has the same ACCEPTED ids (PCD-F02).

(b) **Only stricter: holds relative to the audited base.** At 3c4a641b neither the tier report nor CW-11/CW-12
existed; every change is an addition after `build_closed_world_inventory` plus new gate functions. Within the
intermediate history, e419b4d5b removed the test-only `intergrax/unscoped/` UNCLASSIFIED prefix (a placebo per
PLAN_T-IGX-077-B) and added the UNKNOWN_IN_UNIVERSE_IMPORT failure (strictly more findings). 1de7e69ea replaced the
8d8276c99 rule that left top-level `intergrax/*.py` UNCLASSIFIED with a blanket `intergrax/ -> tier0` (AGENTS.md
Tier-0), trading a classification finding for forbidden-import enforcement (PCD-F03). The CW-12 loader now reads the
frozen baseline instead of the live register, which removes the self-referential baseline.

(c) **LIM-01..10 and FRZ-EVOL-01..10: hold.** Manifest limitations and certification-record `frz_evol_dispositions`
are unchanged (out of scope for edits and untouched). LIM-06 ("frozen-core registry covers 9 surfaces; remaining
intergrax code is fail-safe UNCLASSIFIED") is implemented by `ExtensionVerdict.UNCLASSIFIED` in
`testing_support/change_safety/assess/extension_safety.py`, which is unchanged 3c4a641b..X; the new tier-level
`UNCLASSIFIED_MODULE` is a separate concept and does not feed it. The new tier gate is called only by
`scripts/maintenance/check_closed_world_tier_gate.py` and `tests/unit/architecture/test_closed_world_tier_gate.py`,
not by `run_closed_world_gates` or any FRZ-EVOL metric.

(d) **Inventory construction touched: no.** `build_closed_world_inventory`, nodes, edges, digests and
`extractor_manifest` (digest over extractor rows, not source bytes) are unchanged. Therefore the full
`tests/qualification/evol_x` run was not required and was not run.

## S2 - adversarial audit of the lane (9629ba5b3..ae71b803f)

Lane: `_post_closure_delta_cleared`, `_pcd_entry_errors`, `_pcd_covered_paths`, the shared helpers
`_independent_manifest_document`, `_independent_manifest_identity_errors`, `_certifier_disposition_errors`,
`_indexed_audit_evidence_errors`, `_changed_paths(renames=...)` and `PCD_ROOT_REL` in `_BOUND_TREES`.

The 13 negatives each have a test and each yields A-11 with the changed path still reported
(`_assert_lane_rejects`): N01 no register; N02 different path; N03 directory, bare directory and glob
(3 parameters); N04 changed again after D; N05 manifest digest; N06 manifest edited after publication; N07 auditor =
implementer session; N08 FAIL and CONDITIONAL; N09 open HIGH finding; N10 D = base; N11 publication = HEAD; N12
disposition missing and findings-digest mismatch; N13 unknown entry key. The positive test clears exactly the covered
path and a second change still yields A-11.

Bypass attempts (code review; no probe code was written, the auditor is read-only):

- Prefix/glob: trailing `/`, `\`, `*?[]{}` rejected; the path must be exactly one blob at D (or a blob at the base
  deleted at D); a directory name lists several entries and fails. Git file pathspecs do not match `name.bak`.
- Normalisation and case: `./`, `//`, case variants, NFC/NFD variants either fail the in-scope prefix test or the
  `set(at_delta) == {path}` test; the A-11 filter is exact string membership against git output. Fail-safe.
- Pathspec magic: a covered path must start with a scope prefix, so a leading `:(...)` is impossible.
- NUL byte: crashes into A-99 INVALID (fail-closed, PCD-F04).
- Symlink: counted as a file (PCD-F05); same as pre-existing A-11 semantics.
- Ancestry: base strict ancestor of D, D ancestor of publication, publication strict ancestor of HEAD; clearance
  needs `git diff D HEAD -- path` empty, so history shape (merges, side branches) cannot smuggle bytes. Renames:
  with a register present the scope diff runs `--no-renames`, so a renamed-away covered path stays visible.
- Digest reuse: evidence dir is derived from `delta_id`; index, manifest, report, findings, handoff and
  audit_scope must sit in it; covered paths may not overlap between entries; duplicate ids rejected;
  `audit_scope.json` is bound by the manifest digest and must list exactly `covered_paths`.
- Post-publication edits: every indexed file must equal its blob at `audit_publication_sha`; unindexed files fail
  `_verify_index`; the certifier index is bound by `evidence_index_digest` and to HEAD.
- Register outside bound trees: the register path is fixed and `EVOL-X-PCD` joins `_BOUND_TREES`, so an untracked or
  modified register fails A-21/B-12. `EVOL-X-PCD` does not collide with the `EVOL-X/` evidence prefix (slash-bounded).
- Unknown keys: register, entry and certifier_disposition keys are allow-listed.
- Self-certification: three distinct sessions, distinct agents, fixed auditor/certifier agent ids, non-draft,
  PASS/PASS_SCOPED only. Identity remains process_enforced (PCD-F06).
- Any invalid entry: every lane problem is reported and nothing is cleared (fail closed).

Existing behaviour: with no register `cleared` is empty and A-11 runs the original `_changed_paths(base, HEAD,
prefix)` call unchanged. The B-4 re-audit refactor keeps check order and produces identical message strings
(label `re-audit`). The only side effect for repositories without `EVOL-X-PCD` is a no-op extra bound tree. In
016763f1e (B4 reconciliation, read for context) I found no removed or relaxed assertion: each changed expectation
tracks the current gate text and cites its gate line.

## Tests

One scoped pytest run (47 selected B4 functions by node id, including all lane tests, plus the tier-gate unit file
and the two EVOL-X closed-world gate files): 117 passed, 0 failed, exit 0. The full `tests/qualification/evol_x` run
was not required (S1(d) false). Exact commands in `test_matrix.txt`.

## Findings

`findings.json`: 0 blocking. LOW: PCD-F02 (CW-12 id-only), PCD-F04 (NUL to A-99), PCD-F07 (handoff signature and
certifier session id are pre-publication process steps). INFO: PCD-F01, F03, F05, F06, F08.

## Conditions for the publisher and certifier

1. The Operator (or a delegated signing session) completes the Operator section of
   `IIAC_SESSION_HANDOFF_RECORD_EVOL_X_PCD_01.md` before publication; all other auditor files are committed
   byte-unchanged.
2. The certifier uses session id `subagent:certification-governance-agent:PCD-01`.
3. If any covered path changes on `development` before merge, this audit is void (restart at plan step 4).
