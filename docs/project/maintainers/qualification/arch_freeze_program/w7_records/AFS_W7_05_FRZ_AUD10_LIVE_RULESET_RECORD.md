# AFS-W7-05 FRZ-AUD-10 live ruleset read at M3 (2026-12-21)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05, scope "FRZ-11; AUD-01..AUD-10")

This record is evidence only. It states no verdict and changes no row status; an independent audit judges FRZ-AUD-10.

## Why this read exists

The FREEZE artifact at M3 cannot show branch protection: `frz_coverage.v1.json` lists FRZ-AUD-10 under `stage_gate_only` with the basis "Audit-runner criteria are evidenced by the ENT-AUDIT-X stage records; the mapped check asserts family attribution only" (artifact of run 50854187977, file sha256 `55782cbf1a3da79bd79090d067d5d524e00a2bcb4379562946f28dba7de32be0`, lines 837-908). The earlier live verdict is dated 2026-12-19 (`AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md`) and predates M3. This record reads the repository rulesets again at M3.

## Read

- Date of the read: 2026-12-21 (the three files were written at 19:23 local time, UTC+01:00, the offset used in the `created_at` / `updated_at` fields of the files).
- Source: the GitHub rulesets of repository `jakbuczarnecki/intergrax`, one JSON document per ruleset id (the `_links.self` field of each file gives the API URL). The files are copied unchanged into `AFS_W7_05_M3_evidence/`.
- Pin the read refers to: M3 = `026479a835588a281517cf302e390e6770b725bc` (Operator chat 2026-12-21T18:07:33Z, verbatim: "Ratyfikuję FCS = M3"; ENTRY and CLOSED not covered). A ruleset read has no commit; it describes the repository settings on the date above.

| File (in `AFS_W7_05_M3_evidence/`) | Ruleset id | Name | sha256 |
| --- | --- | --- | --- |
| `ruleset_20844442.json` | 20844442 | Protect main | `07e9a602bce0c56a675ecace125662523586cb8c387ef7569513e520b67c6298` |
| `ruleset_26765454.json` | 26765454 | Protect release tags | `86d3146d51fcdc51016f07dc1532549d4db1e3333d0abeb9e01ff2b3e0407659` |
| `ruleset_26771061.json` | 26771061 | Protect development | `72cafb109aa2406fc0a78935c89f79f3b0fc63f9f881ebadc896b9de230976e9` |

Comparison with the copy kept at the earlier verdict: `AFS_W7_02_evidence/ruleset_protect_main.json` parses to the same JSON object as `ruleset_20844442.json` (same `updated_at`, `2026-12-16T21:53:29.491+01:00`). The `Protect main` ruleset therefore did not change between the 2026-12-19 reading and this one.

## What is active

All three rulesets have `enforcement: active`, `source_type: Repository`, an empty `bypass_actors` list and `current_user_can_bypass: never`.

### Protect main (20844442), target branch `refs/heads/main`

| Rule | Parameters read |
| --- | --- |
| `deletion` | none |
| `non_fast_forward` | none |
| `pull_request` | `required_approving_review_count` 0; `dismiss_stale_reviews_on_push` false; `require_code_owner_review` false; `require_last_push_approval` false; `required_review_thread_resolution` false; `require_extra_approval_for_unattributed_changes` true; `required_reviewers` empty; allowed merge methods merge, squash, rebase |
| `required_status_checks` | contexts `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; `strict_required_status_checks_policy` false; `do_not_enforce_on_create` false |

### Protect release tags (26765454), target tag `refs/tags/v*`

Rules `deletion`, `non_fast_forward`, `update`. No status checks.

### Protect development (26771061), target branch `refs/heads/development`

Rules `deletion` and `non_fast_forward` only.

## What is not protected (stated as read)

- `development` has no pull-request rule and no required status check. A push to it is not blocked by a failing check; only deletion and non-fast-forward updates are refused.
- On `main`, the pull-request rule requires 0 approving reviews, no code-owner review, no last-push approval and no review-thread resolution. Required checks are not required to be up to date with the base branch (`strict_required_status_checks_policy` false).
- Among the three rulesets read, none targets a branch other than `main` and `development` or a tag pattern other than `v*`. This record does not show that the three files are the complete ruleset list of the repository.
- This read covers rulesets only. It does not read repository settings outside rulesets (for example classic branch protection, merge settings, Actions permissions); the earlier snapshot of such settings is `AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`.

## Checks at M3 named by the row audit

| Evidence | Reference | Result |
| --- | --- | --- |
| Regression gate (workflow `unit-tests.yml`), push, headSha = M3 | run 50853932454 | success (artifact `governance-fast-026479a835588a281517cf302e390e6770b725bc-50853932454-1`, named in the M3 checkpoint list) |
| boundary-gates, push, headSha = M3 | run 50853932421 | success |
| ENT-AUDIT FREEZE, headSha = M3 | run 50854187977 | success, certifying, 91/91/0, report SHA = M3 |
| Required check names on `main` | this record | `boundary-gates` is among the four contexts of `Protect main` |

Earlier evidence that the `main` checks reported on a real pull request (positive trial PR #866, blocked trial #2137, `boundary-gates.yml` present on `main`) is in `AFS_W7_02_evidence/` and is dated 2026-12-19; it is not repeated here.

## Not claimed

- This record does not call FRZ-AUD-10 LIVE or PASS. Whether a read of the rulesets plus the cited runs meets the row's PASS condition is for the independent audit.
- It does not say that `development` is protected by required checks; the read shows it is not.
- It does not claim a new positive or negative trial of the `main` ruleset at M3.
