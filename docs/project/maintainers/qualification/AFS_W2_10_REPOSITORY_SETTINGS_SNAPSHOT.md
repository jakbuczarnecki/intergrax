# AFS-W2-10 repository settings snapshot

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-10, as corrected by AF-SPEC-C3).

**Result:** at the snapshot time every Scope requirement, the item Requirement and the Acceptance criterion of AFS-W2-10 are **MET**. No repository-owner action is required by this item. No setting was changed.

## 1. Snapshot

- **Time:** 2026-12-11, 07:38:46Z to 07:38:53Z (the server `Date` header of the three ruleset responses in sections 2.1 to 2.3). The effective-rule reads (2.4) were made just before 07:38:21Z and the classic-protection reads (2.5) between 07:38:21Z and 07:38:46Z (07:38:21Z is a local `date -u` reading); they carry no server timestamp here.
- **Repository:** `jakbuczarnecki/intergrax`.
- **Method:** `gh api -X GET` only. No `POST`, `PUT`, `PATCH` or `DELETE`.
- **Repository baseline:** `development` at `c414a8041`.
- A snapshot shows the state at its time only. A later settings change is not reflected here.

## 2. Raw values

`_links` and `node_id` are omitted; all other fields are as returned.

### 2.1 `GET repos/jakbuczarnecki/intergrax/rulesets/26771061` (07:38:46Z)

```json
{"id":26771061,"name":"Protect development","target":"branch","source_type":"Repository","source":"jakbuczarnecki/intergrax","enforcement":"active","conditions":{"ref_name":{"exclude":[],"include":["refs/heads/development"]}},"rules":[{"type":"deletion"},{"type":"non_fast_forward"}],"created_at":"2026-11-07T20:59:07.468+01:00","updated_at":"2026-12-08T06:54:52.014+01:00","bypass_actors":[],"current_user_can_bypass":"never"}
```

### 2.2 `GET repos/jakbuczarnecki/intergrax/rulesets/20844442` (07:38:50Z)

```json
{"id":20844442,"name":"Protect main","target":"branch","source_type":"Repository","source":"jakbuczarnecki/intergrax","enforcement":"active","conditions":{"ref_name":{"exclude":[],"include":["refs/heads/main"]}},"rules":[{"type":"deletion"},{"type":"non_fast_forward"},{"type":"pull_request","parameters":{"required_approving_review_count":0,"dismiss_stale_reviews_on_push":false,"required_reviewers":[],"require_code_owner_review":false,"require_last_push_approval":false,"required_review_thread_resolution":false,"require_extra_approval_for_unattributed_changes":true,"allowed_merge_methods":["merge","squash","rebase"]}},{"type":"required_status_checks","parameters":{"strict_required_status_checks_policy":false,"do_not_enforce_on_create":false,"required_status_checks":[{"context":"ci-smoke"},{"context":"governance-fast"},{"context":"governance-policy-pin"}]}}],"created_at":"2026-08-14T14:02:35.476+02:00","updated_at":"2026-11-07T20:59:06.762+01:00","bypass_actors":[],"current_user_can_bypass":"never"}
```

### 2.3 `GET repos/jakbuczarnecki/intergrax/rulesets` (07:38:53Z)

Three rulesets exist:

| id | name | target | enforcement |
|---|---|---|---|
| 26771061 | Protect development | branch | active |
| 20844442 | Protect main | branch | active |
| 26765454 | Protect release tags | tag | active |

### 2.4 Effective rules per branch

| Request | Returned rule types (ruleset id) |
|---|---|
| `GET repos/jakbuczarnecki/intergrax/rules/branches/development` | `deletion`, `non_fast_forward` (26771061) |
| `GET repos/jakbuczarnecki/intergrax/rules/branches/main` | `deletion`, `non_fast_forward`, `pull_request`, `required_status_checks` (20844442); contexts `ci-smoke`, `governance-fast`, `governance-policy-pin` |

### 2.5 Classic branch protection

`GET repos/jakbuczarnecki/intergrax/branches/development/protection` and `.../branches/main/protection` both returned HTTP 404 `Branch not protected`. Classic protection adds no rule and no required check to either branch.

## 3. Evaluation

| Scope requirement (AFS-W2-10) | Observed | State |
|---|---|---|
| 'Protect development' is active | `enforcement: active`, `include: refs/heads/development`, `exclude: []` | MET |
| 'Protect development' has no bypass actor | `bypass_actors: []` | MET |
| 'Protect development' has deletion and non-fast-forward rules | `deletion`, `non_fast_forward` | MET |
| 'Protect development' has no required status check | no `required_status_checks` rule (2.1, 2.4); no classic protection (2.5) | MET |
| 'Protect main' is active | `enforcement: active`, `include: refs/heads/main`, `exclude: []` | MET |
| 'Protect main' has no bypass actor | `bypass_actors: []` | MET |
| 'Protect main' has deletion, non-fast-forward and pull-request rules | `deletion`, `non_fast_forward`, `pull_request` | MET |
| 'Protect main' requires `ci-smoke`, `governance-fast`, `governance-policy-pin` | all three contexts in `required_status_checks` | MET |
| No enforcement-trial ruleset and no staged required check on `development` | no other branch ruleset (2.3); no required check on `development` | MET |

| Item field | State |
|---|---|
| Requirement: each setting present and observable through the repository settings API | MET (section 2) |
| Result: settings snapshots | MET (this record) |
| Acceptance: snapshot shows each setting active | MET (table above) |
| Evidence: settings snapshot with timestamp | MET (section 1) |

## 4. Outside this item

- `boundary-gates` is not among the required checks of 'Protect main'. The Scope of AFS-W2-10 assigns that addition to AFS-W4E-03.
- PT-S07 is optional (X-5, never blocks); it was not evaluated.
- This record claims no LIVE enforcement (section 1.8): no negative or positive trial was run.
