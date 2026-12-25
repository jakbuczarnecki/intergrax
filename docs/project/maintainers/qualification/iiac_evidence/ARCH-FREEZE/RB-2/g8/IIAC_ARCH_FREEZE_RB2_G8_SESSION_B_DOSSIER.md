# IIAC Session B audit - ARCH-FREEZE RB-2 round g8

| Field | Value |
|---|---|
| Role | independent-quality-auditor (Session B) |
| auditor_session_id | `aed9407bdd783b333` |
| Mandate | AFS-W7-05-P249: audit of the delta G7..G2 |
| Audited commit | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Audited tree | `895bfb5020d92a8e2c7980a1fb78819ed95e0a55` |
| Previous audited G7 | `f8085e40f474460bf00fa8cc0357d539f4cecd53` |
| Pin state | G2 pinned by the delegate under OD-AF-51 (record OD-AF-74), ratified by the Operator (record OD-AF-75) |
| Policy | IIAC-2026-11-05.1 (IIAC-GOV-1) |
| Verdict | **PASS** |

## 1. Authority and independence

The auditor authored none of the audited changes, repaired nothing, modified no tracked file, committed nothing and pushed nothing. It is the same auditor session as round g7. It was launched as a sub-agent by the campaign orchestrator session, which is also the G2 pin delegate of OD-AF-74; that is a limit of the `process_enforced` level, stated here for the certifier to weigh. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8a, 1.8b phase C, AFS-W4-02).

## 2. Scope and method

Write set: every held-path file changed G7..G2, listed in `audit_scope.json`: 331 files, +3457/-4172 (intergrax 275, applications 46, scripts 10, agents 0; 4 added, 34 deleted, 1 renamed). 28 non-merge commits touch held paths and their union covers all files.

Reading method, stated exactly. The diff was not read line by line in full. Files were classified by comparing syntax trees: 126 Python files differ only in imports, `__all__` and docstrings (checked by static import resolution and ruff undefined-name rules, not read); 157 differ in code and were read as a compacted diff from which import lines, comment lines, rename-only and typing-only hunks had been removed mechanically. Specific points were then verified against the files themselves (redrive binding check, scope parser, web search and document parser resolution, log search, added lines for suppressions, broad excepts, plugin loading and tier imports). Deleted files were checked for remaining references. A defect expressed only in a filtered line class is possible and was not excluded by reading.

## 3. Commit by commit

| # | Commit | Product change (held paths, file count) | Holds / weakens anything |
|---|---|---|---|
| 1 | 257fecd19e (P144) | formatting (3) | no behaviour change |
| 2 | e9e59974f2 (P145) | sanctioned redrive effect declarations and bindings moved out of contracts into runtime/external_operations (6) | binding check body identical to G7; callers follow |
| 3 | 5853f6ed18 (P151) | KV durability mechanisms named by property (2) | old values refused (F-G8-05) |
| 4 | 8906dd31c8 (P150) | document loaders stop importing the Docling provider; neutral settings contract and registry resolution (12) | same environment variables and defaults |
| 5 | 23787478bc (P152) | scaling policy backend-neutral (4) | renamed values (F-G8-05) |
| 6 | 0e423ed1ea (P157) | capacity and metrics port arguments backend-neutral (43) | governance resource types, mutation types and tenant resolution renamed consistently; unknown scope fails closed |
| 7 | 82a4bf5b95 (P156) | deployment / worker pool names (9) | no authority change |
| 8 | 3d8ce94987 (P158) | metrics tool wording (4) | descriptions and tags only |
| 9 | ce822ddff7 (P159) | symbol index generator (1) | documentation generator |
| 10 | b38523c687 (P167) | log search tool consumes a typed log search contract (12) | backend without the contract is refused; nested fields are now flattened in the output |
| 11 | c279941dd2 (P175) | web search providers selected explicitly (4) | stricter: no implicit providers, provider failures propagate |
| 12 | 7cd6985b69 (P187) | manifest drift generator reads later facts (1) | tightens claims |
| 13 | bce47cbab5 (P190) | NOT_COMPOSED only where a gate is declared (1) | tightens claims |
| 14 | 0f0d7a1ce7 (P192) | shipped hosts and scaffolds get a durable human decision store (13) | stricter; no host newly disables persistence |
| 15 | 088c969ddf (DEBT-03) | uninventoried compatibility surfaces removed (187) | 34 shim files deleted over the delta; no product import of a removed module |
| 16 | 7354562f46 (DEBT-03) | discovery document wording (1) | none |
| 17 | 8d5b8a6c83 (DEBT-03) | unused and wrapper aliases removed (34) | provenance arguments of the reranker registry preserved |
| 18 | e0239fb82d (DEBT-03) | federation completeness re-export removed (7) | none |
| 19 | 9d0e184a1d (DEBT-03) | marketplace tenant isolation facade removed (3) | the underlying scope isolation function stays |
| 20 | 86fa92ccf7 (DEBT-03) | defects hidden by lint suppressions (3) | no weakening |
| 21 | 9c4870f6d4 (DEBT-03) | delivery receipt duplicate kept visible to the census (1) | none |
| 22 | 52e9ce5ed3 (P202) | restored surfaces for pinned sources (21) | included in the net diff read |
| 23 | 8a2cf05771 (P215) | WebSearchNode.run calls search_sync with its signature (1) | defect repair |
| 24 | 69d2131a06 (P215) | removes added lint exemptions (8) | tightens |
| 25 | 26e6ba75b6 (P216) | SearchHit domain method (1) | none |
| 26 | 8d58ed04c7 | durable decision store for strict hosts, import repair (4) | stricter |
| 27 | 6d2d9a0893 | issue tracker port takes a query (8) | parameter rename |
| 28 | 7587937793 (P240) | issue tool DTOs derived from the port contracts (2) | same fields inherited from the port records |

## 4. Security, boundaries, gates

- FRZ-SEC-06: `intergrax/core/plugins` is unchanged and no added line introduces an entry-point load or relaxes a provenance argument. The g7 answer is carried forward on that basis; the full caller trace of g7 was not repeated.
- No added line imports top-level `agents` or `applications` from `intergrax/`; no `agents/` file changed.
- No added `noqa`, `type: ignore`, broad except, `verify=False` or `shell=True` was found in the held delta.
- No change to tenant isolation or secret handling was found; the ECP tenant evaluator keeps its fail-closed behaviour under the new names.
- Tests (outside the write set): no test file with fewer test functions or new skip/xfail marks; one test has two fewer assertions because it now asserts that a removed re-export module is absent.

## 5. Evidence consumed

- PT-Q02 report for this G2 (`PT_Q02_W4_01_AUDIT_a73d15ab3_758793779.md` on `origin/afs-phase-c-records`, sha256 as read here `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778`): used as an index; its held-path equivalence statement was re-run by the auditor, and its N-1 red was re-run (F-G8-01).
- CI runs 51830315458 (ci full), 51830330728 (pt_b02), 51832108288 (pt_v03) for candidate `2faaf6edf6` and 51835542491 (pt_b01) for `96e72d1696`: `gh run view` shows all four completed with success. Held paths of both candidates equal G2. The candidate is taken from the run title; job logs and the checked-out commit were not inspected. These runs do not replace the replay below and are not G2 itself.

## 6. Test matrix

(a) exit 0: 117 passed, 1 skipped in 394.36s (0:06:34). (b) exit 0: 82 passed in 153.71s (0:02:33). (c) exit 1: 1 failed, 95 passed in 14.06s. All at G2, sequential, no xdist. Activation verifier exit 0: IIAC policy activation: IN_FORCE @ IIAC-2026-11-05.1 from ecae3ff92e969a63870ce9e362105e6d0fa900a4; IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_NOT_CERTIFIED (375 product paths since ac333eac83a428f0db1f986fe63234cfb826320f). Full commands in `test_matrix.txt`.

## 7. Findings

| ID | Severity | Title |
|---|---|---|
| F-G8-01 | MINOR | Goal specification reader test is red at G2 (post-merge governance-fast), outside the held delta |
| F-G8-02 | INFO | Retrieval-poisoning filter quarantines nothing on the default ingest path (accepted limitation OD-AF-49, carried from g6/g7) |
| F-G8-03 | INFO | Merge guard debt-ruling novelty is decided on the citation text; the independent review remains the substantive check (carried from g6/g7) |
| F-G8-04 | INFO | Public plugin helpers load_entry_point_plugins, load_plugin_types and register_plugins take no provenance parameter (carried from g7) |
| F-G8-05 | INFO | Scaling identifiers and KV durability attestation values were renamed without a compatibility path (fail closed) |
| F-G8-06 | INFO | Two test functions import names that the named modules do not define (pre-existing at f8085e40, outside the held delta) |

Evidence and the mandatory condition of each are in the findings JSON. BLOCKER 0, CRITICAL 0, MAJOR 0, MINOR 1, INFO 5. F-G7-04 (three misleading commit subjects of the g7 delta) is history and is not carried.

## 8. Not verified

The product tests of the delta were not run by the auditor (they are broad); CI is the only execution evidence for them. CI job logs, real-vendor paths and F-G8-03 beyond the unchanged file set were not verified. This is not a FRZ row audit, including for the held delta that OD-AF-74 lists as unread by a row auditor.

## 9. Limits

- `process_enforced` assurance level; commits carry no session ids, so which session produced which commit cannot be verified from the repository. The implementer session list of this delta was not given to the auditor.
- This round sets no ARCH-FREEZE ladder rung (R/FCS/M3), activates nothing and writes no Operator decision.
- G2 pinned by the delegate under OD-AF-51 (record OD-AF-74), ratified by the Operator (record OD-AF-75); OD-AF-75 declares no PASS of G2 or of any qualification status.
