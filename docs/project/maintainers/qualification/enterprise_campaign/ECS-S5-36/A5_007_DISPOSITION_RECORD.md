# ECS-S5-36 - EQOA-A5-007 proposed disposition

Contract C-DSP. Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-36).

**Status: PROPOSED. Independent verdict: PENDING.** The producer does not accept or close the finding. The findings
register, the roadmap and the specification are not edited by this change; the proposals below are text only.

## Finding

EQOA-A5-007 (HIGH, CERTIFICATION_DRIFT; register row EDER-F-0163, owner ROADMAP-REPLAY-X): the ROADMAP-REPLAY-X own
invalidation counter was non-zero at the audit baseline (unscoped production delta since the DUP-X pin; the audit
also found `vendor_neutrality_replay_failures = 1`). Register closure condition: all six counters 0 at FCS from an
executed run; logs preserved; independent acceptance; roadmap text corrected.

## Proven now

| Closure part | State |
|---|---|
| Counters recomputed by the gate, not edited | Yes: `all_counters()` on `7b85af7ae`, six values 0 (`RUN_RECORD.md`, `evidence/counters.txt`) |
| Six replay test files green on that revision | Yes: 82 passed, exit 0 |
| Logs preserved | Yes: committed under `evidence/` with SHA-256 digests |
| The 962-path window is inventoried and mapped | Yes, as bookkeeping: `PATH_REQUALIFICATION.json` (11 covered by naming, 951 open, all UNKNOWN) |

## Stays open

| Closure part | Why | Item that closes it |
|---|---|---|
| Counters 0 at FCS | The run revision `7b85af7ae` is not FCS. Later `development` carries one unscoped production path (`sqlite_provider_invocation_store.py`, `b7cc95a8b`), so the unscoped-delta gate is expected red there (derived from `git diff`, not run) | ECS-S5-30 / ECS-S5-31 (current-revision replay and binding), ECS-S6-01 (joint run on one revision), and the ARCH-FREEZE FCS owner for the FCS rung |
| Counter 0 means replayed | It does not: 951 of 962 window paths have no evidence and none has a replay PASS | ECS-S5-30 (classification), ECS-S5-31 (targeted replays) |
| Independent acceptance | Not given | A separate agent: `INDEPENDENT_VERDICT.md` is PENDING |
| Roadmap text corrected | Not changed here (allowed writes exclude it). `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` line 574 still states "six replay counters **0**" and "CLOSED - INDEPENDENTLY ACCEPTED (SCOPED)" as of acceptance baseline `5a3a05347`; the register cites it as "roadmap-L493", which is the older line number of the same row | Roadmap owner in an Operator-tier or doc change |

## Proposed register change (text only, not applied)

For EDER-F-0163, on an accepted independent verdict only: keep `owner_stage_status` as is; record the evidence
`ECS-S5-36/RUN_RECORD.md` at run revision `7b85af7ae` as "counters 0 on an identified pre-FCS revision, scoped to that
revision"; keep the finding OPEN-WORK (not FIXED) until counters 0 are recomputed on the FCS or product-final
revision with independent acceptance, and the roadmap line is corrected. Proposed roadmap wording: replace "six replay
counters **0**" by "six replay counters 0 at `7b85af7ae` (recomputed, ECS-S5-36); the window `4dc76c0ea..4cc2afcb9` is
inventoried, not replayed".

## What the independent verifier decides

1. Whether the acceptance is met: counter recomputed by the gate on an identified revision with exit 0.
2. Whether the disposition "partially requalified at a pre-FCS revision; remainder bound to ECS-S5-30, ECS-S5-31,
   ECS-S6-01" is valid for A5-007.
3. Whether the window mapping rule (naming in an executed-run record plus equal bytes) is an acceptable coverage notion.
