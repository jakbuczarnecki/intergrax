# AFS-W4E-04 enforcement-activation audit (ENFA)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W4E-04; contract C-AUD; section 1.8; decision AF-SPEC-C3).

Auditor: independent of the audited records (did not author S01-S04, S06 or the probes). Audit date: 2026-12-16. Audited tree: branch `afs-w4e-03/s06` at `28496b756` (PR #2138, not yet merged), which is based on `development` at `0979823b5`.

## Verdict: PASS WITH FINDINGS

The enforcement that exists is correctly described by the records and is confirmed by live state and logs. No gate requires a ticket reference. FRZ-AUD-10 is **NOT LIVE** (F-01): the accepted positive trial on `main` is missing and cannot exist until `development` is promoted. No finding is blocking for the claims the records actually make.

## 1. Method and evidence read

- Records: `AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`, `AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md`, `AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md` (under `docs/project/maintainers/qualification/`), `AFS_W4E_01_ENFORCEMENT_RECORD.md`, `AFS_W4E_03_BOUNDARY_ENFORCEMENT_RECORD.md`.
- Policy and code: `governance/merge_policy/protected_paths.yaml` (`required_checks`), `.github/workflows/boundary-gates.yml`, the merge guard (`scripts/governance/agent_merge.py`, docstring and C3 logic as cited by the records).
- Live GitHub, read-only GET on 2026-12-16: `rulesets`, `rulesets/20844442`, `rulesets/26771061`, `rules/branches/main`, `rules/branches/development`, `contents/.github/workflows/boundary-gates.yml?ref=main`, `pr list --base main`.

## 2. Proof-log digests (sha256 recomputed from the main checkout)

| Log | Recorded in | Recomputed | Match |
|---|---|---|---|
| `w4e01/trial-pos-2130b.log` | W4E-01 section 5 | `b0d506a67ef8a3eb104ec8b554c663c907094809c8bc1ff3f43728ef9c24cea7` | yes |
| `w4e01/trial-neg-2133b.log` | W4E-01 section 5 | `6165e2cb048315fed2a73d6f7c5881f61278c69f63fa25405463099c26827240` | yes |
| `w4e03/trial-neg-2136.log` | W4E-03 section 2 | `33ffe34eca4a5cc1444ca89b75e6b5fd880cf92c2cbb190695a9d8d58367b6cc` | yes |
| `w4e03/trial-main-2137.log` | W4E-03 section 4 | `c1a4e764f230395627369980d27d9d6a9af1977d92db7c6ded9c8313959af318` | yes |

Log content agrees with the records: #2130 `[OK] ... passes C1-C8` (dry run); #2133 exit 2 with `ci-smoke` FAILURE (plus draft, UNSTABLE, `boundary-gates` PENDING); #2136 exit 2 with `boundary-gates` FAILURE; #2137 base `main`, `mergeStateStatus: BLOCKED`, `boundary-gates` fail, `ci-smoke` pass, `governance-policy-pin` pass, `governance-fast` pending, four contexts listed from `rules/branches/main`, failing step is the intergrax-no-applications import check naming the seed file.

## 3. Enforcement per branch and per required check

Live state (read 2026-12-16):

- `development`: ruleset 26771061 `Protect development`, active, no bypass actors, rules `deletion` and `non_fast_forward` only. No pull-request rule, no required status check. Classic protection: none (W2-10 snapshot; not re-read).
- `main`: ruleset 20844442 `Protect main`, active, no bypass actors, `updated_at` 2026-12-16T21:53:29+01:00; rules `deletion`, `non_fast_forward`, `pull_request` (0 approvals), `required_status_checks` with contexts `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`.
- Merge policy `required_checks`: `Regression gate / ci-smoke`, `boundary-gates / boundary-gates`. Informational (never gating, but any other non-green check blocks): `governance-fast`, `evol-x-b4-preflight`, `ent-audit-fast`, `arch-freeze-manifest-drift`, `enterprise-debt-register`, `ent-audit-pr-gate`.

| Branch | Check | Programmatic (guard) | GitHub (ruleset) | Layer |
|---|---|---|---|---|
| `development` | `ci-smoke` | required | no | programmatic only |
| `development` | `boundary-gates` | required | no | programmatic only |
| `development` | `governance-fast`, `governance-policy-pin` | informational (guard) | no | none gating |
| `main` | `ci-smoke` | not applied (the guard's C3 reads the policy for guarded publications; `main` is not published by it in these records) | required | GitHub only |
| `main` | `governance-fast` | not applied | required | GitHub only |
| `main` | `governance-policy-pin` | not applied | required | GitHub only |
| `main` | `boundary-gates` | not applied | required (since 2026-12-16 21:53 local) | GitHub only; see F-01 |

Programmatic enforcement binds only publications made through the guard, not a push made outside it (section 1.8); on `development` nothing at GitHub level stops such a push (F-05). It is not called LIVE and is not equated to GitHub enforcement.

Scope items:

- S01-S03 (AFS-W2-10): the snapshot was MET on 2026-12-11. Re-read today: `Protect development` unchanged (`updated_at` 2026-12-08); `Protect main` changed only by the intended `boundary-gates` addition. The W2-10 snapshot is therefore stale for `main` by design (F-04); its S01-S03 content still holds live.
- S04 (AFS-W4E-01): required checks and layers as in the table; negative (#2133) and positive (#2130) guard dry-runs verified by digest. PASS.
- S05: WITHDRAWN (spec block AFS-W4E-02). No `ticket-governance` workflow exists under `.github/workflows` and no required-check entry names it. Not audited further.
- S06 (AFS-W4E-03): ruleset change observed live; guard negative on `development` (#2136) and GitHub-blocked negative on `main` (#2137) verified. PASS for what it claims.
- S07: no evidence it is enabled (W2-10 says not evaluated; no further ruleset or workflow). Not in scope.
- ENF12 (W2-11): GitHub-blocked violation on `main`, already independently audited (PASS, 2026-12-11) against the three then-required contexts. Superseded for `boundary-gates` by #2137.

## 4. Ticket-reference gate search

Searched (case-insensitive `ticket`, `Ref:`, `T-IGX-`): `.github/workflows/`, `scripts/hooks/`, `.githooks/`, `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`.

- Workflows: occurrences are comments that cite the originating ticket id (`arch-freeze-manifest-drift.yml`, `boundary-gates.yml`, `enterprise-debt-register.yml`, `held-path-freeze.yml`) and `unit-tests.yml` path triggers on `governance/tickets/**` and two named ticket files. None checks that a PR or commit carries a ticket reference. No workflow named `ticket-governance` exists.
- Merge policy file: no occurrence of `ticket`. Neither `required_checks` nor `informational_checks` contains a ticket gate.
- Merge guard: the module docstring states there is no mandate, ticket, `Ref:` or other per-task artifact; no ticket requirement is evaluated in C1-C8 as reported by the dry-run logs.
- Hooks: `scripts/hooks/igx_bash_guard.py` mentions `ticket` only as an allowed `igx_gov` subcommand and in a docstring; `.githooks/` has no occurrence.
- Ruleset: no required context is ticket-related.

Result: **no gate requires a ticket reference.** (Static search; the merge guard was not executed by the auditor.)

## 5. FRZ-AUD-10 status

**NOT LIVE.** Section 1.8 requires after activation: (a) GitHub enforcement on `main` with no bypass actor requiring every required check including `boundary-gates`; (b) a blocked negative trial; (c) an accepted positive trial.

- (a) met: live ruleset lists all four contexts, `bypass_actors: []`, active.
- (b) met: #2137 BLOCKED with `boundary-gates` failing (log digest verified).
- (c) **not met**: no accepted positive trial on `main` exists. `.github/workflows/boundary-gates.yml` is absent on `main` (HTTP 404), so no PR into `main` can report the required `boundary-gates` context; every such PR stays BLOCKED. Recent PRs into `main` are all closed probes.

Precondition to change the status: promote `development` to `main` through a PR whose four required checks (`ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`) are all green, with the merge accepted by GitHub, and record that as the positive trial; then re-audit. Nothing in this report calls FRZ-AUD-10 LIVE.

## 6. Findings

| ID | Severity | Finding | Recommendation (not applied) |
|---|---|---|---|
| F-01 | major (for the LIVE claim; not for the records) | FRZ-AUD-10 lacks the positive trial on `main`; the required `boundary-gates` context cannot be reported on `main` until promotion, so all PRs into `main`, including any urgent one, are blocked meanwhile. | Promote `development`, record the accepted positive trial, re-run this audit item. |
| F-02 | minor | Negative trial #2137 head was `origin/main` plus the probe file plus a copy of the workflow; `governance-fast` was still pending, so the BLOCKED state is shown by a failing required check (valid), not by the context being absent. The "missing context blocks" path on `main` is only evidenced indirectly (all PRs now). | Optional: note both cases in the final trial record. |
| F-03 | minor | The `main` ruleset contexts carry no pinned integration (only `context`), as for the three older checks; any status with that name satisfies the rule. | Owner decision; do not change here. |
| F-04 | minor | W2-10 snapshot (2026-12-11) and the W4E-01 record section 1 list three required checks for `main`; live state has four since 2026-12-16. Records are dated, but a reader may take them as current. | Reference this audit or the W4E-03 record for the current `main` set. |
| F-05 | minor (by design, AF-SPEC-C3) | `development` has no GitHub-level pull-request or status-check rule; a push by an actor outside the guard is not stopped by checks. Programmatic enforcement only. | None; keep it unclaimed as LIVE. |
| F-06 | minor | Proof logs live under `.tmp/proof/` of the main checkout (not versioned); the W4E-03 record excerpt of #2136 is shortened (`...`) relative to the log. The guard trials are dry-runs (`--dry-run`), not real refused merges. Digests match. | Keep the logs; optionally archive them with the record. |
| F-07 | informational | The audited W4E-03 record is on PR #2138, not merged at audit time; the audit binds to `28496b756`. | Re-check the SHA if the PR is amended before merge. |

Counts: 0 blocking, 1 major (F-01), 5 minor, 1 informational.
