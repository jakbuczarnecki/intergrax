# DECISION - OD-AF-71 (AFS-W7-05) delegate's provisional implementation-phase G2 pin

Made on the package branch afs-final-repair-package-2; not effective on development; superseded by the per-slice provisional pins (OD-AF-70)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-71-G2-PROVISIONAL-PIN-IMPLEMENTATION-PHASE-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification section 1.8a rule 3 and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin); section 1.8, "Pin evidence before final qualification", and [OD-AF-70](./OD-AF-70-PIN-EVIDENCE-BEFORE-FINAL-QUALIFICATION-2026-12-25.md). |
| **Date** | 2026-12-25 |
| **Written by** | the pin delegate, goal item AFS-W7-05-P222 |

## Status

G2 = `1ff543331f34402cf596a6374491bc7dd8adb8fc` (tree `fd23788281ddf0fb1de7e0324fec4b470e909620`), called S below. This is a **provisional implementation-phase pin**, made while review repair of roadmap tasks continues. **Pinned by the delegate under OD-AF-51**; not ratified by the Operator, and no Operator statement names this SHA. It takes effect only when the carrying pull request (PR 2317) is merged as a merge commit, and it is void if a held path changes before that.

AFS-G2-01 is **not accepted**. No PASS is claimed for G2, the checkpoint, any FRZ row or any qualification status. The full run was not executed; it is deferred to final qualification (OD-AF-70).

The only Operator act this record relies on for the form of the pin is OD-AF-70, ratified by the Operator's own merge of pull request 2327 (merge commit `f9100c509983f00da4fe3afe0bdb12fc488d43ec`). OD-AF-12 is **not** given for this SHA, and this record does not activate RB-2.

## Previous pin

The pin of `4b391807e539938e657ce26c9d7db6d03ec3a296` ([OD-AF-66](./OD-AF-66-G2-PIN-FINAL-REPAIR-PACKAGE-S5-2026-12-25.md)) did not take effect: held paths changed after it and before the merge of PR 2317, so it is void (section 1.8a rule 3). Its history entry stays, the history is append-only. The G2 on `development` before this pin is `f8085e40f474460bf00fa8cc0357d539f4cecd53`. The mapping of the held delta `f8085e40f4..4b391807e5` is in OD-AF-66; the delta after it is below.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, acting through the commissioned pin agent of goal item AFS-W7-05-P222. That agent implemented none of the held changes and is neither their auditor nor their certifier.
- Implementers of the held changes after `4b391807e5`: goal items AFS-W7-05-P215 and P216.
- Independent review of this pin change: owed after the pin commit; it is not run by the pin agent and no verdict is claimed here.

## AFS-G2-01 conditions kept, and how each is shown at S

| Condition | State | How it is shown |
| --- | --- | --- |
| SCOPE predecessors (AFS-W2-12 and the other AFS-W2 items) | shown | [candidate gates record](../../AFS_G2_01_CANDIDATE_GATES_RECORD.md), row 6b; `git merge-base --is-ancestor` of `32e2c6d11`, `43a2fe956`, `45e2b73cb`, `69d1b2495`, `73835a889` against S, each exit 0 |
| PT-V04, PT-B01, PT-B02 complete | shown by existing run records; no new run | [AFS-W2-08 diagnostic runs record](../../AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md) section 3k; candidate gates record row 7 |
| Pre-G2 phase check 12/12 | shown at S | `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2`, exit 0: `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; the validator states that it performs no independent plan audit |
| Every W3 task landed; every W3G deliverable merged | carried over | candidate gates record row 6a; the node ledger, `docs/**/AFS_W3*.md` and the known-red register are unchanged from `4b391807e5` to S; later reverts of landed work were not searched for |
| Closed-world `strict-certify` exit 0 | shown at S | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/p222/b1`, exit 0, `strict_pass=true`, `execution_sha` = S (session artifact, not committed) |
| PT-G01 gates green | shown at S | `boundary-gates` of the pull request at head S, run 51798809367, success; its step "PT-G01 gate set" runs the ten gate files. The base of PR 2317 is an ancestor of S |
| S1.6 dispositions recorded | carried over | candidate gates record row 5; the node ledger is unchanged from `4b391807e5` to S |
| Absorbed scope landed or dispositioned | carried over | candidate gates record row 9 |

## Deferred conditions

| Condition | State |
| --- | --- |
| "CI head run green except the exact expected-red set (ACT-N11 red until RB-2)", with its expected-red probe, the equality of that set to the union of the node sets of the register rows of class EXPECTED-RED-UNTIL and the failure on any other red node | NOT VERIFIED — deferred to final qualification (OD-AF-70) |
| Item (2) of the checkpoint verification contract (`ci full @ S`) | NOT VERIFIED — deferred to final qualification (OD-AF-70) |

Full run not executed; deferred to final qualification (OD-AF-70). No `ci full`, PT-* or L3 run was started and no pytest was run for this pin.

## Pull request checks at head S

Read with `gh pr checks 2317`; base `f9100c509983f00da4fe3afe0bdb12fc488d43ec`.

| Conclusion | Checks |
| --- | --- |
| success | `ci-smoke`, `boundary-gates`, `adas-tests`, `governance-changes`, `governance-policy-pin`, `arch-freeze-manifest-drift`, `conformance`, `enterprise-debt-register`, `ent-audit-pr-gate`, `rag-gate` |
| failure | `held-path-freeze` (10 held paths differ from the G2 named at S; this pin change is what addresses it) |
| skipped, not a success | `governance-fast`, `gate-tests`, `gate-tests-shard`, `gate-closeout`, `gate-governance-tier`, `gate-governance-wiring`, `ci-enterprise`, `ent-audit-fast`, the `pt-*`, L3, diagnostic, external-proof, preflight, `sdd-correction-qualification` and Windows end-to-end jobs |

`governance-fast` was skipped because the pull request changes no path under `scripts/governance/`, `scripts/hooks/` or `tests/unit/governance/`. Item (1) of the checkpoint verification is owed at the development stage after the merge. No checkpoint PASS is claimed.

## Held delta after `4b391807e5` (10 paths)

The findings are blocking findings of independent review runs of pull request 2317 that returned FAIL, at `99abdb404f` and at `07edacd261` (session files, not committed). The deferred findings register rates neither DF-221 nor DF-231. The delegate classifies the changes below as repairs of a BLOCKER (rule 3, classification of a finding); no row auditor has rated them.

| Held path | Commit | What it repairs |
| --- | --- | --- |
| `intergrax/websearch/integration/langgraph_nodes.py` | `8a2cf05771` | DF-221: `WebSearchNode.run` passed `serialize=True`, which `search_sync` does not take, so the call raised `TypeError`; blocking finding of the review at `07edacd261` |
| `intergrax/integrations/contracts/search_hit.py` | `26e6ba75b6` | DF-231, second defect on the same path: serializing a result called the missing `SearchHit.domain()`, so a search returning a document raised `AttributeError`. Found by the implementer while testing the DF-221 repair; it is not itself a review finding, and the mandatory criterion it violates is not determinable from the records |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | `69d2131a06` | removal of added lint exemptions (blocking finding of both review runs) |
| `intergrax/integrations/core/slug.py` | `69d2131a06` | the same |
| `intergrax/integrations/providers/relational_store/sqlite/plugin.py` | `69d2131a06` | the same |
| `intergrax/memory/provider_qualification/runner.py` | `69d2131a06` | the same |
| `intergrax/memory/user_profile_manager.py` | `69d2131a06` | the same |
| `intergrax/runtime/integrations/registry_v2.py` | `69d2131a06` | the same |
| `scripts/docs/generate_integration_usage_docs.py` | `69d2131a06` | the same |
| `scripts/docs/redistribute_architecture_canon.py` | `69d2131a06` | the same |

The test of DF-221 and DF-231 (`tests/unit/websearch/service/test_langgraph_web_search_node.py`) is not claimed as run at S.

## Checks of the pin change

The pin change sets `g2_sha` to S with one appended history entry naming this record, sets S in the G2 row of the SHA ladder, regenerates the final manifests with their `FINAL_INDEX.json` pins and corrects the two lines of `manifests/README.md` that name the source G2. No held path differs between S and the head of the pin change.

Run by the delegate on the committed pin change before this output was added to the record. The amendment changes this record only.

```text
$ uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD
FREEZE_HOLD: 0 held path(s) changed since 1ff543331f34402cf596a6374491bc7dd8adb8fc, 0 without a valid exception
exit 0

$ uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .
OK: the final manifests of G2 1ff543331f34402cf596a6374491bc7dd8adb8fc match the HEAD tree
exit 0
```

## Not shown by this record

- G2 row, "rule 1 list closed with no open blocker due before G2": the closed list of the candidate gates record (2026-12-23) has no open row, but the list was not compiled again at S, and the review runs named above raised further blocking findings (among them red qualification tests) that this record does not show closed. Implementation and review repair continue.
- The required checks of the pull request at the head of the pin change and a publication guard that refuses nothing: read only after the push and the independent review.
- The pinned SHA as an ancestor of `development`: only after the merge.

## Not decided here

OD-AF-12 (RB-2 activation), the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim, any RESIDUAL and any qualification status. The R, FCS and M3 values recorded for earlier G2 values are stale for this G2.
