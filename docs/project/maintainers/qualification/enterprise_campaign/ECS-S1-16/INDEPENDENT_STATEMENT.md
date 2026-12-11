# ECS-S1-16: independent qualification statement (V-AUD)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16; sections 1.6, 1.7, 1.9, 1.10)
- Subject: [EVIDENCE.md](EVIDENCE.md) of pull request #1581, head `f239f70ff55557f32499b292e6508e398c5aa52a`
- Qualified revision: `38e9470039f09c5166c9295fc9fa484c6537fe5a`, tree `1532203b6b48047bd82a259786bd015c30035992`
- Run revision: `f239f70ff55557f32499b292e6508e398c5aa52a`, tree `575343ab2b00b36558a9ab435728f0fd6692cb38`.
  `git diff --stat 38e947003 f239f70ff` shows one added file, EVIDENCE.md, so code and tests are those of the
  qualified revision.
- Platform: Windows, Python 3.12.11, `uv run pytest`, no xdist, no Docker, named files only

**Overall verdict: NOT ACCEPTED.** The producer's verdict is confirmed. One further red qualification file, not listed
in the producer's record, is added (F-3).

## Scope

In scope: the three acceptance clauses of ECS-S1-16 and the binding R19 elements of the
[requirement trace](../../ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md#ec04-requirements). Out of scope: acceptance of
ECS-S1-01, 02, 03, 04 and 13 as tasks (their results are used here only through the runs below), any qualification
status, and any product, test or register change.

## Independence

The author of this statement did not write EVIDENCE.md, pull request #1581 or any code or test under test, and changed
none of them. The tests were rerun, not read from the producer's output. Limits, stated so that the reader can weigh
them: the author is a separate sub-agent that reports the same host session id as the one in the pull request's
`Implementer session` line (`local_ebe2717d-4ffd-47a9-a222-598c7cd59954`), and was given the producer's claims in its
brief. This is separation of agent context, not of host session or of GitHub login. It is not a `review-record`.

## Reproduced runs

Commands and file lists are those of EVIDENCE.md section 2, run by the author. No JUnit digest was produced.

| Run | Content | Exit | Result | Matches the producer |
|---|---|---|---|---|
| A | OTLP, P2C, strict GCA lifecycle, fail-closed endpoint | 0 | 98 passed, 1 warning (collect-only: 70 / 13 / 6 / 9) | yes |
| B | authenticated strict GCA set (ECS-S1-13) | 0 | 149 passed, 1 warning | yes |
| C | four required gate files | 1 | 79 passed, 4 failed (same four tests) | yes |
| D | `uv run pytest -q -p no:randomly --tb=line tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | 1 | 19 passed, 6 failed | not in the producer's record |

Run D agrees with [ECS-S2-02 EVIDENCE.md](../ECS-S2-02/EVIDENCE.md), merged after the producer's revision was chosen.

## Verdict per item

### Acceptance 1: each of the five areas names exactly one accountable owner: FAIL

| Area | Value | Verdict |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | PASS |
| Compatibility / replay | `COMPAT-X` (`ROADMAP-REPLAY-X` supplies evidence, is not accountable) | PASS |
| W4 | `EC-09 / B2 owner` | **FAIL** |
| Evidence debt | `QUAL-X` | PASS |
| Strict GCA | `PROD-Q` | PASS |

The four passing values are ids of `owner_vocabulary.proposed.json` (`CONFIRMED`, DP-47 a).

Ruling on W4: `EC-09 / B2 owner` is not an owner. It says "the owner of" a roadmap row and a historical stage, and no
record read here says who that is. It cannot be held accountable, and "exactly one" cannot be checked against it. The
W4 disposition rows name different owners per finding (`ARCH-FREEZE`, `Operator`, `ENT-AUDIT-X`, `PDC-X` and others),
which does not give the area one owner either.

To close: one owner id for the W4 area from the confirmed vocabulary, recorded by the authority that may bind owners,
in a record this task can cite. This statement does not choose the id.

### Acceptance 2: OTLP, P2C and strict GCA lifecycle results hold on the product-final revision: PASS (conditional)

Runs A and B pass on the qualified revision. Condition: no record found in `enterprise_campaign/` pins the
product-final revision (section 1.7). `development` was at `e4f72c4ec` when checked, which differs from the qualified
revision only by the ECS-S2-02 evidence file. A later S3 or S5 product correction invalidates this result (Q6).

### Acceptance 3: every binding R19 element has evidence, including an independent statement: FAIL

| # | Binding element | Verdict | Check made here |
|---|---|---|---|
| 1 | Write set: no scope exclusion or unaccounted product change | **FAIL** | F-1, F-2, F-3 |
| 2 | Required quality and security gates pass | **FAIL** | Runs C and D exit 1: 10 failing tests |
| 3 | Identifiable revision | PASS | `git rev-parse` gives the stated revision and tree |
| 4 | Results traceable to their revision | PASS | Runs A, B and C reproduce |
| 5 | Code and evidence on the integration branch | Code PASS; record and statement pending merge | `38e947003` is an ancestor of `origin/development` (head `e4f72c4ec`, not `38e947003` any more) |
| 6 | Evidence bound to the published revision | PASS | Revision is on `origin/development` |
| 7 | Evidence revisions are ancestors, or rerun | PASS | `merge-base --is-ancestor`: ten exit 0; `4deb64a5c` and `b286cac6d` exit 1, rerun in B and A |
| 8 | Qualified history stays resolvable | PASS | Ancestors resolve; the `development` ruleset blocks deletion and non-fast-forward |
| 9 | No required gate bypassed | **FAIL (not established)** | F-4 |
| 10 | Independent qualification evidence | PASS for runs A to D | This statement, within the limits under Independence |

## Findings

| Id | Severity | Finding | Owner | What closes it |
|---|---|---|---|---|
| F-1 | HIGH | `test_replay_x_prod_delta_empty_since_dup_x` lists several hundred paths under `intergrax/` changed since the DUP-X pin `a7d83925b` without a disposition (the assertion stops at the first failing root); `closure_counters_computed` (3 != 0) and `b6_r2_reconciliation_zero` fail with it | `ROADMAP-REPLAY-X` | Every production path of the delta dispositioned in the replay inventory; all three tests exit 0 |
| F-2 | MEDIUM | `test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`: `document_store_problem_persistence.py` and `problem_lifecycle.py` map to no check | `PDC-X` | A domain check maps each module; the test exits 0 |
| F-3 | HIGH | Compat-X repin-delta: 6 tests fail (candidates 7566 against 7565, legacy projected 1984 against 1983, remainder fingerprint differs) | `COMPAT-X` | Repin of counters, fingerprint and exclusion ids with the added candidate attributed; the file exits 0 |
| F-4 | HIGH | No audit shows that no required gate was bypassed across the campaign. The ruleset of `development` holds only `deletion` and `non_fast_forward`, so GitHub enforces no required status check and cannot supply this proof. The failing tests alone do not prove a bypass | `QUAL-X` (EC-23) | An audit from the baseline revision to the qualified revision: for every merge, the checks the merge policy then required, their result on the head SHA, and each red or skipped one explained, including how the files of F-1 to F-3 became red on `development` |
| F-5 | LOW | The producer's record lists only the files red in the earlier receipt, so its element 2 blockers are incomplete (F-3) | Producer of the next record | The next record states the required gate set and runs it |
| F-6 | LOW | The product-final revision is not pinned in a record | Campaign orchestrator | A record naming it; rerun A and B if it differs from the qualified revision in product code |

**Write set and required gates (confirmed not met)** close when F-1, F-2 and F-3 are fixed in their owners' changes and
runs C and D, plus A and B, all exit 0 on one new revision, recorded in a new evidence record.

**No gate bypass (confirmed not established)** closes with the audit of F-4. Green gates at the new revision do not by
themselves close it. The specification gives ECS-S1-16 no deferral of this element to a later task.

CI on the identical tree (pull request #1578 head `ff56f50c5`, tree equal to the qualified tree): the checks the
producer lists succeeded. `ci-enterprise`, `gate-tests` and `gate-closeout` were skipped and are not counted. These
checks do not cover runs C and D.
